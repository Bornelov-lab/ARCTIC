"""Finetune an ARCTIC model with LoRA to predict any per-sequence label (regression). Run from the repo root:

  python finetuning/finetune.py --model Bornelov-lab/ARCTIC-344M \
      --input my_data.csv --seq-column cds --target-column y --output-dir results/my_finetune

For each test fold, trains on the other folds except the next one, which picks the best checkpoint
(early stopping).
"""

import argparse
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold
from transformers import EarlyStoppingCallback, PreTrainedTokenizerFast, Trainer, TrainingArguments, set_seed

from arctic.modeling_modernbert import ModernBertConfig, ModernBertForSequenceClassification
from arctic.utils import process_and_tokenize

parser = argparse.ArgumentParser(description="Finetune an ARCTIC model with LoRA.")
parser.add_argument("--model", required=True, help="HF ID (e.g. Bornelov-lab/ARCTIC-344M) or local path")
parser.add_argument("--input", required=True, help=".csv or .tsv with sequences and labels")
parser.add_argument("--output-dir", required=True)
parser.add_argument("--seq-column", default="sequence")
parser.add_argument("--target-column", required=True)
parser.add_argument("--id-column", help="column with ids (default: row number)")
parser.add_argument("--fold-column", help="integer test fold per row, -1 = always train (default: random folds)")
parser.add_argument("--n-folds", type=int, default=10, help="random folds if no --fold-column")
parser.add_argument("--fold", type=int, help="run only this test fold (default: all)")
# Training settings (defaults = the settings we used)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--epochs", type=int, default=15, help="maximum; early stopping usually ends sooner")
parser.add_argument("--patience", type=int, default=3, help="evaluations without improvement before stopping")
parser.add_argument("--weight-decay", type=float, default=1e-3)
parser.add_argument("--lora-r", type=int, default=8)
parser.add_argument("--lora-alpha", type=int, default=16)
parser.add_argument("--dropout", type=float, default=0.3, help="LoRA and classifier dropout")
parser.add_argument("--max-length", type=int, help="tokens incl. [CLS]/[SEP] (default: model limit, 2048)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases (key from WANDB_API_KEY)")
parser.add_argument("--debug", action="store_true", help="50 sequences per split, for a quick test")
args = parser.parse_args()


def compute_metrics(eval_pred):
    """Validation correlations, logged during training."""
    preds, labels = (np.asarray(x).reshape(-1) for x in eval_pred)
    return {"pearson": pearsonr(preds, labels)[0], "spearman": spearmanr(preds, labels)[0]}


# Read sequences and labels
path = Path(args.input)
data = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
columns = [args.seq_column, args.target_column] + ([args.fold_column] if args.fold_column else [])
missing = data[columns].isna().any(axis=1)
if missing.any():
    raise SystemExit(f"{missing.sum()} rows have missing values in {columns}: remove them first")
ids = data[args.id_column] if args.id_column else pd.Series(range(len(data)))
targets = data[args.target_column].to_numpy(dtype=np.float64)
print(f"{len(data):,} sequences from {path}")

# Test folds: predefined (--fold-column) or random
if args.fold_column:
    folds = data[args.fold_column].to_numpy(dtype=np.int64)
else:
    folds = np.empty(len(data), dtype=np.int64)
    kfold = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    for fold, (_, test) in enumerate(kfold.split(data)):
        folds[test] = fold
fold_ids = np.unique(folds[folds >= 0])
if len(fold_ids) < 3:
    raise SystemExit(f"Need at least 3 folds (test, validation, train), found {len(fold_ids)}")
if args.fold is not None and args.fold not in fold_ids:
    raise SystemExit(f"--fold {args.fold} is not one of the folds {fold_ids.tolist()}")

# Tokenize
tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model)
config = ModernBertConfig.from_pretrained(args.model)
max_length = args.max_length or config.max_position_embeddings
tokenized = process_and_tokenize(
    data, seq_column=args.seq_column, target_column=args.target_column, tokenizer=tokenizer, max_length=max_length
)
tokenized = tokenized.rename_column(args.target_column, "labels")

# Regression head on [CLS]; no torch.compile, as in our runs
config.problem_type = "regression"
config.num_labels = 1
config.classifier_dropout = args.dropout
config.reference_compile = False

# LoRA on the base model ("Wo" matches the attention and the MLP output layers); classifier trained fully
peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=args.lora_r,
    lora_alpha=args.lora_alpha,
    lora_dropout=args.dropout,
    target_modules=["Wqkv", "Wo"],
    modules_to_save=["classifier"],
    use_rslora=True,
)

out_dir = Path(args.output_dir)
for i, test_fold in enumerate(fold_ids):
    if args.fold is not None and test_fold != args.fold:
        continue

    # The next fold is the validation set, the rest is training
    val_fold = fold_ids[(i + 1) % len(fold_ids)]
    train_idx = np.flatnonzero(~np.isin(folds, [test_fold, val_fold]))
    val_idx = np.flatnonzero(folds == val_fold)
    test_idx = np.flatnonzero(folds == test_fold)
    if args.debug:
        train_idx, val_idx, test_idx = train_idx[:50], val_idx[:50], test_idx[:50]
    print(f"\nTest fold {test_fold}, validation fold {val_fold}: "
          f"{len(train_idx):,} train / {len(val_idx):,} validation / {len(test_idx):,} test")

    fold_dir = out_dir / f"fold_{test_fold}"
    set_seed(args.seed)
    model = ModernBertForSequenceClassification.from_pretrained(args.model, config=config)
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    eval_every = max(1, math.ceil(len(train_idx) / args.batch_size) // 2)  # twice per epoch
    training_args = TrainingArguments(
        output_dir=str(fold_dir / "checkpoints"),
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=eval_every,
        save_steps=eval_every,
        save_total_limit=2,
        load_best_model_at_end=True,  # lowest validation loss
        label_names=["labels"],
        learning_rate=args.lr,
        warmup_ratio=0,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        optim="adamw_torch",
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        logging_steps=100,
        seed=args.seed,
        report_to=["wandb"] if args.wandb else [],
        run_name=f"{out_dir.name}_fold_{test_fold}",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized.select(train_idx),
        eval_dataset=tokenized.select(val_idx),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience, early_stopping_threshold=1e-4)],
    )
    trainer.train()

    # Test with the best checkpoint
    preds = trainer.predict(tokenized.select(test_idx)).predictions.reshape(-1)
    r, _ = pearsonr(targets[test_idx], preds)
    rho, _ = spearmanr(targets[test_idx], preds)
    mse = np.mean((targets[test_idx] - preds) ** 2)
    print(f"Fold {test_fold}: Pearson r={r:.4f}, Spearman rho={rho:.4f}")

    model.save_pretrained(fold_dir / "adapter")  # LoRA weights + classifier
    tokenizer.save_pretrained(fold_dir / "adapter")
    pd.DataFrame([{"fold": test_fold, "validation_fold": val_fold, "n_train": len(train_idx),
                   "n_test": len(test_idx), "pearson_r": r, "r2": r**2, "spearman_r": rho, "mse": mse}]).to_csv(
        fold_dir / "metrics.csv", index=False
    )
    pd.DataFrame({"id": ids.values[test_idx], "fold": test_fold, "target": targets[test_idx], "prediction": preds}).to_csv(
        fold_dir / "predictions.csv", index=False
    )
    shutil.rmtree(fold_dir / "checkpoints")  # the best one is kept as the adapter

    if args.wandb:
        import wandb
        wandb.finish()
    del trainer, model
    torch.cuda.empty_cache()

# Summary of all finished folds in --output-dir (also from separate --fold runs)
done = sorted(out_dir.glob("fold_*/metrics.csv"))
summary = pd.concat([pd.read_csv(f) for f in done]).sort_values("fold")
summary.to_csv(out_dir / "metrics.csv", index=False)
pd.concat([pd.read_csv(f.with_name("predictions.csv")) for f in done]).to_csv(out_dir / "predictions.csv", index=False)
print(f"\n{len(summary)} of {len(fold_ids)} folds done")
print(f"Spearman rho: {summary['spearman_r'].mean():.4f} (+/- {summary['spearman_r'].std():.4f})")
print(f"Pearson R2:   {summary['r2'].mean():.4f} (+/- {summary['r2'].std():.4f})")
