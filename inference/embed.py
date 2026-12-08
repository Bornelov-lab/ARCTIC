"""Embed coding sequences (CDS) with an ARCTIC model. Run from the repo root:

  python inference/embed.py --model Bornelov-lab/ARCTIC-344M \
      --input my_cds.csv --seq-column cds --output embs/my_cds.npy

Input: a CSV/TSV (--seq-column) or FASTA file of CDSs (DNA, in frame, start to stop codon).
Output: <output>.npy (sequences x hidden size) and <output>.ids.csv (one id per row).

"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO

from arctic.utils import (
    convert_to_codons,
    get_sequence_embeddings,
    load_model_and_tokenizer,
    process_and_tokenize,
)

parser = argparse.ArgumentParser(description="Embed CDSs with an ARCTIC model.")
parser.add_argument("--model", required=True, help="HF ID (e.g. Bornelov-lab/ARCTIC-344M) or local path")
parser.add_argument("--input", required=True, help=".csv, .tsv or FASTA (.fa, .fasta, .fna)")
parser.add_argument("--output", required=True, help="output .npy file")
parser.add_argument("--seq-column", default="sequence", help="CSV column with the sequences")
parser.add_argument("--id-column", help="CSV column with ids (default: row number)")
parser.add_argument("--pooling", choices=["mean", "cls"], default="mean")
parser.add_argument("--layer", type=int, default=-1, help="hidden-state layer (-1: last)")
parser.add_argument("--max-length", type=int, help="tokens incl. [CLS]/[SEP] (default: model limit, 2048)")
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()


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

model, tokenizer = load_model_and_tokenizer(args.model, device=args.device)
max_length = args.max_length or model.config.max_position_embeddings
print(f"Attention: {model.config._attn_implementation} | device: {args.device} | max length: {max_length}")

# Warn about incomplete codons and sequences that will be truncated
not_in_frame = data["sequence"].str.len() % 3 != 0
if not_in_frame.any():
    print(f"WARNING: {not_in_frame.sum()} sequences are not a multiple of 3 (padded with N)")
n_codons = data["sequence"].map(lambda s: len(convert_to_codons(s).split()))
too_long = n_codons > max_length - 2
if too_long.any():
    print(f"WARNING: {too_long.sum()} sequences are longer than {max_length - 2} codons and are truncated")

# Embed
tokenized = process_and_tokenize(data, seq_column="sequence", tokenizer=tokenizer, max_length=max_length)
embeddings = get_sequence_embeddings(
    tokenized, model, option=args.pooling, emb_layer=args.layer, batch_size=args.batch_size
)

out = Path(args.output)
out.parent.mkdir(parents=True, exist_ok=True)
np.save(out, embeddings)
data[["id"]].to_csv(out.with_suffix(".ids.csv"), index=False)
print(f"Saved {embeddings.shape[0]:,} x {embeddings.shape[1]:,} embeddings to {out}")
