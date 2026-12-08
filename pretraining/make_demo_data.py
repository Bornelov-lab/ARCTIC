"""Build a tiny pretraining dataset for smoke tests. Run from the repo root:

  python pretraining/make_demo_data.py

Writes data/demo/{spliced,no_splice}/tokenized_{train,eval}.dataset (256 + 32 human CDSs,
taken from data/finetuning/saluki/human_sss_reprocessed.csv), tokenized as in
data_processing/2_prep_data.py.
"""

import pandas as pd
from datasets import Dataset
from transformers import PreTrainedTokenizerFast

from arctic.utils import convert_to_codons

SOURCE = "data/finetuning/saluki/human_sss_reprocessed.csv"
N_TRAIN, N_EVAL = 256, 32

df = pd.read_csv(SOURCE, usecols=["CDS", "SplicedCDS"]).sample(N_TRAIN + N_EVAL, random_state=42)

# spliced: "SSS" at exon-exon junctions; no_splice: plain CDS
for subdir, column, tok_path in [
    ("spliced", "SplicedCDS", "tokenizer/codon_tokenizer_sss"),
    ("no_splice", "CDS", "tokenizer/codon_tokenizer"),
]:
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tok_path)
    codons = [convert_to_codons(seq) for seq in df[column]]
    tokenized = Dataset.from_dict(
        dict(tokenizer(codons, truncation=True, padding="max_length", max_length=2048))
    )
    tokenized.select(range(N_TRAIN)).save_to_disk(f"data/demo/{subdir}/tokenized_train.dataset")
    tokenized.select(range(N_TRAIN, N_TRAIN + N_EVAL)).save_to_disk(f"data/demo/{subdir}/tokenized_eval.dataset")
    print(f"data/demo/{subdir}: {N_TRAIN} train + {N_EVAL} eval sequences ({column})")
