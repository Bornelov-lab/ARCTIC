"""Predict mRNA stability, translation efficiency and transcript abundance of coding sequences (CDS)
with finetuned ARCTIC-344M models. Run from the repo root:

  python inference/predict.py --input my_cds.csv --seq-column cds --output predictions.csv

Input: a CSV/TSV (--seq-column) or FASTA file of CDSs (DNA, in frame, start to stop codon). Splice sites can be
marked with SSS between codons; if any sequence has one, the models finetuned with splice sites are used.
Each task has one model per cross-validation fold; the output is their mean and standard deviation, on the
scale of the training label. --model-dir uses your own model instead, or all fold models of a
finetuning/finetune.py --output-dir.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from huggingface_hub import snapshot_download
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast
from transformers.utils import logging as hf_logging

from arctic.modeling_modernbert import ModernBertForSequenceClassification
from arctic.utils import attn_implementation, collate_fn, convert_to_codons, process_and_tokenize

# Finetuned ARCTIC-344M models (to be uploaded): <PREDICTORS>/<task>/fold_<k>/, one model per test fold.
# <task>_ss/ has the models finetuned on CDSs with splice sites (SSS).
PREDICTORS = "Bornelov-lab/ARCTIC-344M-predictors"
TASKS = {  # task: what is predicted (training data: label column)
    "stability_human": "mRNA stability, human (Saluki: y)",
    "stability_mouse": "mRNA stability, mouse (Saluki: y)",
    "te_human": "translation efficiency, human (mean_te)",
    "te_mouse": "translation efficiency, mouse (mean_te)",
    "abundance_human": "transcript abundance, human (logtpm)",
}

parser = argparse.ArgumentParser(description="Predict CDS properties with finetuned ARCTIC models.")
parser.add_argument("--input", required=True, help=".csv, .tsv or FASTA (.fa, .fasta, .fna)")
parser.add_argument("--output", required=True, help="output .csv")
parser.add_argument("--seq-column", default="sequence", help="CSV column with the sequences")
parser.add_argument("--id-column", help="CSV column with ids (default: row number)")
parser.add_argument("--task", nargs="+", choices=list(TASKS), default=list(TASKS), help="default: all")
parser.add_argument("--predictors", default=PREDICTORS, help="HF ID or local folder with the task folders")
parser.add_argument("--model-dir", help="your own model, or a folder of fold_* models (finetune.py --output-dir), "
                                        "instead of --task")
parser.add_argument("--base-model", help="base model of LoRA adapters (default: as saved with the adapter)")
parser.add_argument("--per-fold", action="store_true", help="also write the prediction of each fold model")
parser.add_argument("--max-length", type=int, default=2048, help="tokens incl. [CLS]/[SEP]")
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()


def fold_dirs(folder):
    """The models of one predictor: the folder itself if it is one model, otherwise its fold_* models.
    finetune.py keeps each model in adapter/."""
    folder = Path(folder)
    for model in (folder, folder / "adapter"):
        if (model / "config.json").exists() or (model / "adapter_config.json").exists():
            return {"model": model}
    dirs = sorted(folder.glob("fold_*"), key=lambda d: int(d.name.split("_")[-1]))
    if not dirs:
        raise SystemExit(f"No model or fold_* models in {folder}")
    return {d.name: d / "adapter" if (d / "adapter").is_dir() else d for d in dirs}


def load_folds(dirs):
    """Yield (fold, model). LoRA adapters share one base model; full (merged) models are loaded one by one."""
    first = next(iter(dirs.values()))
    if (first / "adapter_config.json").exists():
        # The base model has no output layer ("classifier"): each adapter must bring its own
        for path in dirs.values():
            if "classifier" not in (json.loads((path / "adapter_config.json").read_text()).get("modules_to_save") or []):
                raise SystemExit(f"{path} has no trained output layer (classifier not in modules_to_save)")
        base = args.base_model or json.loads((first / "adapter_config.json").read_text())["base_model_name_or_path"]
        hf_logging.set_verbosity_error()  # hide "Some weights ... newly initialized": the adapters replace them
        model = ModernBertForSequenceClassification.from_pretrained(
            base, num_labels=1, reference_compile=False, device_map=args.device,
            attn_implementation=attn_implementation(args.device),
        )
        hf_logging.set_verbosity_warning()
        model = PeftModel.from_pretrained(model, first, adapter_name=next(iter(dirs)))
        for fold, path in list(dirs.items())[1:]:
            model.load_adapter(path, adapter_name=fold)
        model.to(args.device)
        for fold in dirs:
            model.set_adapter(fold)
            yield fold, model
    else:
        for fold, path in dirs.items():
            yield fold, ModernBertForSequenceClassification.from_pretrained(
                path, reference_compile=False, device_map=args.device,
                attn_implementation=attn_implementation(args.device),
            )


@torch.no_grad()
def predict(model, tokenized):
    """Predictions of one model in input order (bf16 on GPU, as in training)."""
    model.eval()
    device = torch.device(args.device).type
    preds = []
    for batch in DataLoader(tokenized, batch_size=args.batch_size, collate_fn=collate_fn):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(
                input_ids=batch["input_ids"].to(args.device), attention_mask=batch["attention_mask"].to(args.device)
            ).logits
        preds.append(logits.float().reshape(-1).cpu().numpy())
    return np.concatenate(preds)


# Read sequences
path = Path(args.input)
if path.suffix.lower() in {".csv", ".tsv"}:
    df = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
    ids = df[args.id_column] if args.id_column else pd.Series(range(len(df)))
    seqs = df[args.seq_column]
else:
    records = list(SeqIO.parse(str(path), "fasta"))
    ids = pd.Series([r.id for r in records])
    seqs = pd.Series([str(r.seq) for r in records])
data = pd.DataFrame({"id": ids.astype(str).values, "sequence": seqs.str.upper().str.replace(" ", "").values})
print(f"{len(data):,} sequences from {path}")

# Warn about incomplete codons and sequences that will be truncated
not_in_frame = data["sequence"].str.len() % 3 != 0
if not_in_frame.any():
    print(f"WARNING: {not_in_frame.sum()} sequences are not a multiple of 3 (padded with N)")
n_codons = data["sequence"].map(lambda s: len(convert_to_codons(s).split()))
too_long = n_codons > args.max_length - 2
if too_long.any():
    print(f"WARNING: {too_long.sum()} sequences are longer than {args.max_length - 2} codons and are truncated")

# Models: your own (--model-dir), or the released ones, with or without splice sites.
# Each is (folder, name to print); the name is as given, not the path of the download cache.
if args.model_dir:
    predictors = {"prediction": (Path(args.model_dir), args.model_dir)}
else:
    has_ss = data["sequence"].str.contains("SSS").any()
    print("Splice sites (SSS) found: using the models finetuned with splice sites" if has_ss
          else "No splice sites (SSS) marked: using the models finetuned on plain CDSs")
    names = {task: task + ("_ss" if has_ss else "") for task in args.task}
    if Path(args.predictors).is_dir():
        root = Path(args.predictors)
    else:
        root = Path(snapshot_download(args.predictors, allow_patterns=[f"{name}/*" for name in names.values()]))
    predictors = {task: (root / name, f"{args.predictors}/{name}") for task, name in names.items()}

# Predict with every fold model; report mean and spread
output = data[["id"]].copy()
for task, (folder, shown) in predictors.items():
    dirs = fold_dirs(folder)
    print(f"\n{TASKS.get(task, task)}: {len(dirs)} model{'s' * (len(dirs) > 1)} in {shown}")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(next(iter(dirs.values())))
    tokenized = process_and_tokenize(data, seq_column="sequence", tokenizer=tokenizer, max_length=args.max_length)
    fold_preds = {}
    for i, (fold, model) in enumerate(load_folds(dirs)):
        fold_preds[fold] = predict(model, tokenized)
        print(("  done: " if i == 0 else " ") + fold.removeprefix("fold_"), end="", flush=True)  # one line
    print()
    del model
    torch.cuda.empty_cache()

    preds = np.stack(list(fold_preds.values()))
    output[task] = preds.mean(axis=0)
    if len(preds) > 1:  # spread between the fold models
        output[f"{task}_sd"] = preds.std(axis=0)
    if args.per_fold:
        for fold, pred in fold_preds.items():
            output[f"{task}_{fold}"] = pred

out = Path(args.output)
out.parent.mkdir(parents=True, exist_ok=True)
output.to_csv(out, index=False)
print(f"\nSaved predictions for {len(output):,} sequences to {out}")
