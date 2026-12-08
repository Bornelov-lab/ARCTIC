# Inference

Run all commands from the repository root. Both scripts use a GPU if there is one.

- `embed.py`: one embedding per sequence, from any ARCTIC model.
- `predict.py`: predictions from an ARCTIC model you finetuned, averaged over its fold models.

## Input

A CSV/TSV or FASTA file of coding sequences (DNA, in frame, start to stop codon):

| Format | Sequences | IDs |
|---|---|---|
| `.csv`, `.tsv` | `--seq-column` (default `sequence`) | `--id-column` (default: row number) |
| `.fa`, `.fasta`, `.fna` | each record | record ID |

Both scripts warn about sequences that are not a multiple of 3, and about sequences longer than
2,046 codons, which are truncated.

## Embeddings: `embed.py`

```bash
python inference/embed.py --model Bornelov-lab/ARCTIC-344M \
    --input my_cds.csv --seq-column cds --output embs/my_cds.npy
```

Writes `embs/my_cds.npy` (sequences × embedding size) and `embs/my_cds.ids.csv` (the id of each row).
`--pooling` is `mean` over tokens (default) or `cls`; `--layer` picks a hidden layer (default -1, the last).

| `--model` | Embedding size |
|---|---|
| `Bornelov-lab/ARCTIC-344M` | 1024 |
| `Bornelov-lab/ARCTIC-344M-noSS` | 1024 |
| `Bornelov-lab/ARCTIC-515M` | 1280 |
| `Bornelov-lab/ARCTIC-735M` | 1280 |
| `Bornelov-lab/ARCTIC-940M` | 1536 |

## Predictions: `predict.py`

To predict a property of new sequences, first finetune ARCTIC on data with that property, e.g. one
of our benchmark datasets, then predict with the finetuned models.

**1. Finetune.** For example, human mRNA stability on CDSs with splice sites, all 10 folds:

```bash
python finetuning/finetune.py --model Bornelov-lab/ARCTIC-344M \
    --input data/finetuning/saluki/human_sss_reprocessed.csv \
    --seq-column SplicedCDS --target-column y --fold-column split --id-column Transcript \
    --output-dir results/stability_human_sss
```

This trains one model per fold. The [finetuning README](../finetuning/README.md) has the files and
columns of the other benchmark datasets, and shows how to run the folds in parallel.

**2. Predict** with all fold models:

```bash
python inference/predict.py --model-dir results/stability_human_sss \
    --input my_cds.csv --seq-column cds --output predictions.csv
```

The output has one row per sequence: `id`, `prediction` (the mean over the fold models, on the scale
of the training label) and `prediction_sd` (their standard deviation). The standard deviation shows
how much the models disagree; it is not a confidence interval. `--per-fold` adds the prediction of
each model, and `--model-dir` also takes a single model, e.g. `results/stability_human_sss/fold_3`.
