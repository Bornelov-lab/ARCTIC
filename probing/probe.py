"""Probe ARCTIC embeddings for any per-sequence label (regression). Run from the repo root:

  python probing/probe.py --model Bornelov-lab/ARCTIC-344M \
      --input my_data.csv --seq-column cds --target-column y --output-dir results/my_probe

Embeds each sequence (as inference/embed.py), reduces the embeddings to 320 PCA components and
fits an ElasticNet in cross-validation.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold, PredefinedSplit

from arctic.utils import get_sequence_embeddings, load_model_and_tokenizer, process_and_tokenize

parser = argparse.ArgumentParser(description="Probe ARCTIC embeddings with PCA + ElasticNet.")
parser.add_argument("--model", help="HF ID (e.g. Bornelov-lab/ARCTIC-344M) or local path")
parser.add_argument("--embeddings", help="precomputed .npy (one row per input row), instead of --model")
parser.add_argument("--input", required=True, help=".csv or .tsv with sequences and labels")
parser.add_argument("--output-dir", required=True)
parser.add_argument("--seq-column", default="sequence")
parser.add_argument("--target-column", required=True)
parser.add_argument("--id-column", help="column with ids (default: row number)")
parser.add_argument("--fold-column", help="integer test fold per row, -1 = always train (default: random folds)")
parser.add_argument("--n-folds", type=int, default=5, help="random folds if no --fold-column")
parser.add_argument("--pca-components", type=int, default=320)
parser.add_argument("--alpha", type=float, default=0.001, help="ElasticNet regularisation")
parser.add_argument("--max-iter", type=int, default=10_000, help="ElasticNet iterations")
parser.add_argument("--seed", type=int, default=42)
# Embedding options, as in inference/embed.py
parser.add_argument("--pooling", choices=["mean", "cls"], default="mean")
parser.add_argument("--layer", type=int, default=-1, help="hidden-state layer (-1: last)")
parser.add_argument("--max-length", type=int, help="tokens incl. [CLS]/[SEP] (default: model limit, 2048)")
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()
if (args.model is None) == (args.embeddings is None):
    parser.error("give either --model or --embeddings")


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

out_dir = Path(args.output_dir)
out_dir.mkdir(parents=True, exist_ok=True)

# Embed (or load embeddings from a previous run)
if args.embeddings:
    embeddings = np.load(args.embeddings)
    if len(embeddings) != len(data):
        raise SystemExit(f"--embeddings has {len(embeddings):,} rows but --input has {len(data):,}")
else:
    model, tokenizer = load_model_and_tokenizer(args.model, device=args.device)
    max_length = args.max_length or model.config.max_position_embeddings
    tokenized = process_and_tokenize(data, seq_column=args.seq_column, tokenizer=tokenizer, max_length=max_length)
    embeddings = get_sequence_embeddings(
        tokenized, model, option=args.pooling, emb_layer=args.layer, batch_size=args.batch_size
    )
    np.save(out_dir / "embeddings.npy", embeddings)
    del model

# PCA is fit once on all sequences (no labels used), as in our runs
features = PCA(n_components=args.pca_components, random_state=args.seed).fit_transform(
    embeddings.astype(np.float64)
)

# Cross-validation folds: predefined (--fold-column) or random
if args.fold_column:
    folds = data[args.fold_column].to_numpy(dtype=np.int64)
    splits = [(folds[test][0], train, test) for train, test in PredefinedSplit(folds).split()]
else:
    kfold = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    splits = [(fold, train, test) for fold, (train, test) in enumerate(kfold.split(features))]

predictions = np.full(len(data), np.nan)
pred_folds = np.full(len(data), -1)
rows = []
for fold, train, test in splits:
    enet = ElasticNet(alpha=args.alpha, max_iter=args.max_iter, random_state=args.seed)
    enet.fit(features[train], targets[train])
    predictions[test] = enet.predict(features[test])
    pred_folds[test] = fold
    r, _ = pearsonr(targets[test], predictions[test])
    rho, _ = spearmanr(targets[test], predictions[test])
    mse = np.mean((targets[test] - predictions[test]) ** 2)
    rows.append({"fold": fold, "n_train": len(train), "n_test": len(test),
                 "pearson_r": r, "r2": r**2, "spearman_r": rho, "mse": mse})
    print(f"Fold {fold}: Pearson r={r:.4f}, Spearman rho={rho:.4f}")

metrics = pd.DataFrame(rows)
metrics.to_csv(out_dir / "metrics.csv", index=False)
pd.DataFrame({"id": ids.values, "fold": pred_folds, "target": targets, "prediction": predictions}).to_csv(
    out_dir / "predictions.csv", index=False
)
print(f"\nSpearman rho: {metrics['spearman_r'].mean():.4f} (+/- {metrics['spearman_r'].std():.4f})")
print(f"Pearson R2:   {metrics['r2'].mean():.4f} (+/- {metrics['r2'].std():.4f})")
print(f"Saved metrics.csv and predictions.csv to {out_dir}")
