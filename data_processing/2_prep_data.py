# Process the eukaryotic species dataset.

import argparse
import numpy as np
from functools import partial
from typing import Any
from datasets import load_from_disk, Dataset
from transformers import PreTrainedTokenizerFast

from arctic.utils import convert_to_codons
from sklearn.model_selection import StratifiedGroupKFold


STOP_CODONS = ["TAA", "TAG", "TGA"]


def is_unique(elem: Any, column: str, memory: set) -> bool:
    if elem[column] in memory:
        return False
    else:
        memory.add(elem[column])
        return True


def nested_stratified_split(
    data: Dataset, stratify_column: str, group_column: str, seed: int = 42
):
    labels = data[stratify_column]
    groups = data[group_column]

    # First 90:10 split
    sgkf1 = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    train1_idx, temp_idx = next(
        sgkf1.split(X=np.zeros(len(data)), y=labels, groups=groups)
    )

    # Second 90:10 split on temp set
    temp_data = data.select(temp_idx)
    labels_temp = temp_data[stratify_column]
    groups_temp = temp_data[group_column]

    sgkf2 = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed + 1)
    train2_idx, test_idx = next(
        sgkf2.split(X=np.zeros(len(temp_data)), y=labels_temp, groups=groups_temp)
    )

    # Merge A (train1) and B1 (train2)
    train_idxs = list(train1_idx) + [temp_idx[i] for i in train2_idx]
    test_idxs = [temp_idx[i] for i in test_idx]

    return data.select(train_idxs), data.select(test_idxs)


def codon_convert_batch(batch):
    sequences = batch["sequence"]
    codon_sequences = [convert_to_codons(seq) for seq in sequences]
    return {"codon_sequence": codon_sequences}


def tokenize_function(examples):
    return tokenizer(
        examples["codon_sequence"],
        truncation=True,
        padding="max_length",
        max_length=2048,  # Captures 96.5% of sequences.
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-sss", action="store_true",
                        help="data/eukaryotes/no_splice with the 69-token tokenizer")
    args = parser.parse_args()

    if args.no_sss:
        data_dir, dataset_name = "./data/eukaryotes/no_splice", "eukaryote_cds.dataset"
        tokenizer_path = "./tokenizer/codon_tokenizer"
    else:
        data_dir, dataset_name = "./data/eukaryotes/spliced", "eukaryote_cds_sss.dataset"
        tokenizer_path = "./tokenizer/codon_tokenizer_sss"
    nproc = 32
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path)

    dataset = load_from_disk(f"{data_dir}/{dataset_name}")

    # Remove exact duplicate sequences (keeps the first)
    print("\nFiltering dataset...")
    memory = set()
    dataset = dataset.filter(partial(is_unique, column="sequence", memory=memory))
    print(len(dataset))
    del memory

    print("\nTokenizing dataset...")

    dataset = dataset.map(codon_convert_batch, batched=True, num_proc=nproc)

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["codon_sequence", "sequence", "length"],
        num_proc=nproc,
    )

    print("\nSplitting dataset...")
    train_dataset, eval_dataset = nested_stratified_split(
        tokenized_dataset, "species", "orth_id"
    )
    train_dataset.save_to_disk(f"{data_dir}/tokenized_train.dataset")
    eval_dataset.save_to_disk(f"{data_dir}/tokenized_eval.dataset")
