# Probing

`probe.py` tests how well a label can be predicted from ARCTIC embeddings. It embeds each
sequence, reduces the embeddings to 320 PCA components and fits an ElasticNet in
cross-validation. 

```bash
python probing/probe.py --model Bornelov-lab/ARCTIC-344M \
    --input my_data.csv --seq-column cds --target-column y --output-dir results/my_probe
```

## Input

A CSV (or `.tsv`) with one row per sequence:

| Column | Option | Notes |
|---|---|---|
| sequence | `--seq-column` (default `sequence`) | CDS, in frame, start to stop codon |
| label | `--target-column` | a number |
| id | `--id-column` (optional) | copied to `predictions.csv` (default: row number) |
| fold | `--fold-column` (optional) | see Folds |

Remove rows with missing values first.

## Folds

- **Without `--fold-column`:** 5 random folds (`--n-folds`, shuffled with `--seed`, default 42).
  The folds depend on the row order of the file.
- **With `--fold-column`:** the column gives each row's test fold as an integer. Each fold is
  tested once, with the probe trained on all other rows. Rows with `-1` are always in training.

## Outputs

In `--output-dir`:
- `metrics.csv`: one row per fold (`fold`, `n_train`, `n_test`, `pearson_r`, `r2` = Pearson r²,
  `spearman_r`, `mse`). We report the mean over folds.
- `predictions.csv`: the held-out prediction for every row (`id`, `fold`, `target`, `prediction`).
- `embeddings.npy`: pass it back with `--embeddings` (instead of `--model`) to rerun the probe
  without a GPU.

