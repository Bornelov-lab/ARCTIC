# Finetuning

`finetune.py` finetunes an ARCTIC model with LoRA to predict a numeric label for each sequence.
It takes the same input as `probing/probe.py`. Run all commands from the repository root.

```bash
python finetuning/finetune.py --model Bornelov-lab/ARCTIC-344M \
    --input my_data.csv --seq-column cds --target-column y --output-dir results/my_finetune
```

Finetuning uses one GPU, as in our runs. On a machine with several GPUs, choose one first
(`export CUDA_VISIBLE_DEVICES=0`); otherwise the Trainer splits each batch over all of them,
which changes the batch size.

## Input

A CSV (or `.tsv`) with one row per sequence: `--seq-column` (CDS, in frame), `--target-column`
(a number), and optionally `--id-column` and `--fold-column`. Remove rows with missing values first.

## Folds

Each fold is the test set once. The next fold (in order, wrapping around) is the validation set,
which picks the best checkpoint and stops training early. The remaining folds are for training;
rows with `-1` are always in training. With 10 folds, this is 80% train, 10% validation, 10% test.

- **Without `--fold-column`:** 10 random folds (`--n-folds`, shuffled with `--seed`, default 42).
- **`--fold <t>`** runs only test fold t. Each fold uses one GPU, so folds can run in parallel as
  separate jobs, e.g. `CUDA_VISIBLE_DEVICES=1 python finetuning/finetune.py ... --fold 3`.

## Training

The defaults are the settings we used:
- **Head:** regression on the [CLS] token. A dense layer (taken from the pretrained MLM head, frozen),
  dropout 0.3, and a linear output layer (trained).
- **LoRA:** r 8, alpha 16, dropout 0.3, rsLoRA, on `Wqkv` and `Wo` (`Wo` matches both the attention
  and the MLP output layers). 2.2M trainable parameters for ARCTIC-344M.
- **Optimisation:** AdamW, lr 5e-5, no warmup, weight decay 1e-3, batch 8 on one GPU, bf16, seed 42.
- **Stopping:** up to 15 epochs, validation loss twice per epoch; stops after 3 evaluations without
  improvement and keeps the checkpoint with the lowest validation loss.

## Outputs

In `--output-dir`:
```
fold_<t>/
├── adapter/          LoRA weights + output layer (~9 MB for ARCTIC-344M), tokenizer
├── metrics.csv       test metrics for this fold
└── predictions.csv   id, fold, target, prediction for the test fold
metrics.csv           all finished folds: pearson_r, r2 (Pearson r²), spearman_r, mse
predictions.csv       all finished test predictions
```
The two summary files are rebuilt from every `fold_*` in `--output-dir`, so use a new output
directory for each run.

## Using a finetuned fold

```python
from peft import PeftModel
from arctic.modeling_modernbert import ModernBertForSequenceClassification

base = ModernBertForSequenceClassification.from_pretrained("Bornelov-lab/ARCTIC-344M", num_labels=1)
model = PeftModel.from_pretrained(base, "results/my_finetune/fold_0/adapter")
model = model.merge_and_unload()  # optional: a plain model, e.g. to save with save_pretrained
```

## Benchmark datasets

Files are in `data/finetuning/`; `SSS` marks splice sites.

| Task | Without SSS (file: column) | With SSS (file: column) | Target | Folds |
|---|---|---|---|---|
| mRNA stability (human, mouse) | `saluki/<sp>_sss_reprocessed.csv`: `CDS` | same file: `SplicedCDS` | `y` | `--fold-column split` (10) |
| Translation efficiency (human, mouse) | `translation_efficiency/te_<sp>.csv`: `cds` | `te_<sp>_sss.csv`: `SplicedCDS` | `mean_te` | `--fold-column split` (10) |
| Transcript abundance (5 species) | `transcript_abundance/<sp>.csv`: `sequence` | `<sp>_sss.csv`: `SplicedCDS` | `logtpm` | `--n-folds 5` (random) |

For transcript abundance, `<sp>.csv` is the CaLM file. In `<sp>_sss.csv`, `CDS` is `SplicedCDS`
without `SSS`, while `sequence` is the CaLM CDS, which for some genes comes from another
transcript. To compare with and without SSS on the same sequences, use `CDS` and `SplicedCDS` of
`<sp>_sss.csv`.

For example, human mRNA stability with splice sites:
```bash
python finetuning/finetune.py --model Bornelov-lab/ARCTIC-344M \
    --input data/finetuning/saluki/human_sss_reprocessed.csv \
    --seq-column SplicedCDS --target-column y --fold-column split --id-column Transcript \
    --output-dir results/finetuning/stability/human_sss/ARCTIC-344M
```
