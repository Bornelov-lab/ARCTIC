from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import PreTrainedTokenizerFast

from .modeling_modernbert import ModernBertForMaskedLM


def convert_to_codons(sequence: str) -> str:
    """
    Splits a nucleotide sequence into codons (3-mers) with a stride of 3.
    Pads the sequence with "N" if its length is not a multiple of 3.
    """
    sequence = sequence.upper().replace(" ", "")  # Ensure uppercase and remove spaces
    remainder = len(sequence) % 3
    if remainder != 0:
        sequence += "N" * (3 - remainder)  # Pad with "N"s
    codons = [sequence[i : i + 3] for i in range(0, len(sequence), 3)]
    return " ".join(codons)


def attn_implementation(device: Optional[str]) -> Optional[str]:
    """PyTorch attention ("sdpa") on the CPU, where flash-attention cannot run; otherwise None, the
    model's default (flash-attention 2 if installed, else sdpa)."""
    return "sdpa" if str(device).startswith("cpu") else None


def load_model_and_tokenizer(
    model_path: str,
    device: Optional[str] = None,
) -> (
    ModernBertForMaskedLM,
    PreTrainedTokenizerFast,
):
    """Load a model and its tokenizer. device (e.g. "cuda"): load the model straight onto it, which
    flash-attention expects; None loads it on the CPU."""
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)

    model = ModernBertForMaskedLM.from_pretrained(
        model_path, device_map=device, attn_implementation=attn_implementation(device)
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{model_path}")
    print(f"Total parameters: {total_params / 1e6}M")
    print(f"Trainable parameters: {trainable_params / 1e6}M")
    return model, tokenizer


def tokenize_function(examples, tokenizer, max_length=1280):
    return tokenizer(
        examples["codon_sequence"],
        truncation=True,
        padding="max_length",
        max_length=max_length,
    )


def process_and_tokenize_v0(
    df: pd.DataFrame,
    seq_column: str,
    target_column: str,
    tokenizer: PreTrainedTokenizerFast,
    max_length: int = 1280,
    nproc: int = 16,
) -> Dataset:
    """
    Takes a dataframe with DNA sequences and a target variable and processes them using the tokenizer.
    Returns a huggingface dataset with columns ['codon_sequence', target]
    """
    df["codon_sequence"] = df[seq_column].apply(convert_to_codons)
    codon_dataset = Dataset.from_pandas(
        df[["codon_sequence", target_column]].reset_index(drop=True)
    )
    tokenized_data = codon_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["codon_sequence"],
        num_proc=nproc,
        fn_kwargs={"tokenizer": tokenizer, "max_length": max_length},
    )

    return tokenized_data


def process_and_tokenize(
    df: pd.DataFrame,
    seq_column: str,
    target_column: str = None,
    tokenizer: PreTrainedTokenizerFast = None,
    max_length: int = 2048,
    nproc: int = 16,
) -> Dataset:
    """
    Takes a dataframe with DNA sequences and a target variable and processes them using the tokenizer.
    Returns a huggingface dataset with columns ['codon_sequence', target]

    04/06/2025 (TD): Fixed handling None as target column
    """
    df["codon_sequence"] = df[seq_column].apply(convert_to_codons)

    if target_column is not None:
        columns = ["codon_sequence", target_column]
    else:
        columns = ["codon_sequence"]

    codon_dataset = Dataset.from_pandas(df[columns].reset_index(drop=True))

    tokenized_data = codon_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["codon_sequence"],
        num_proc=max(1, min(nproc, len(df))),  # no more processes than sequences
        fn_kwargs={"tokenizer": tokenizer, "max_length": max_length},
    )

    return tokenized_data


def collate_fn(batch):
    # Converts a list of tokenized dictionaries into batch tensors.
    input_ids = torch.stack(
        [torch.tensor(item["input_ids"], dtype=torch.long) for item in batch]
    )
    attention_masks = torch.stack(
        [torch.tensor(item["attention_mask"], dtype=torch.long) for item in batch]
    )

    return {"input_ids": input_ids, "attention_mask": attention_masks}


def get_sequence_embeddings(
    dataset,
    model,
    option="mean",
    emb_layer=-1,
    batch_size=32,
    collate_fn=collate_fn,
    fp32_matmul_precision: Optional[str] = "high",
) -> np.array:
    """
    Obtain sequence embeddings using batching for efficiency.
    fp32_matmul_precision can be set to 'highest' (default in torch), 'high' or 'medium' depending on desired speed/performance tradeoff
    """

    if fp32_matmul_precision in ["highest", "high", "medium"]:
        torch.set_float32_matmul_precision(fp32_matmul_precision)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    model.eval()

    sequence_embeddings = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Embedding batches"):
            input_ids = batch["input_ids"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)
            outputs = model(
                input_ids, attention_mask=attention_mask, output_hidden_states=True
            )
            hidden_states = outputs.hidden_states[emb_layer]

            if option == "mean":
                mask_expanded = (
                    attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                )
                sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
                sum_mask = mask_expanded.sum(dim=1)
                sequence_embedding = sum_embeddings / sum_mask

            else:  # CLS token embedding
                sequence_embedding = hidden_states[:, 0, :]

            sequence_embeddings.append(sequence_embedding.cpu().numpy())

    return np.concatenate(sequence_embeddings, axis=0)


def predict(
    model,
    tokenized_seqs: Dataset,
    batch_size: int = 32,
    collate_fn=collate_fn,
    fp32_matmul_precision: Optional[str] = "high",
) -> List[float]:
    """
    Get predictions from a fine-tuned sequence classification/regression model.
    fp32_matmul_precision can be set to 'highest' (default in torch), 'high' or 'medium' depending on desired speed/performance tradeoff
    """
    if fp32_matmul_precision in ["highest", "high", "medium"]:
        torch.set_float32_matmul_precision(fp32_matmul_precision)

    model.eval()

    # Create DataLoader for batching
    dataloader = DataLoader(
        tokenized_seqs,
        shuffle=False,
        batch_size=batch_size,
        collate_fn=collate_fn,
    )

    predictions = []

    with torch.no_grad():
        for batch in tqdm(dataloader):
            # Move entire batch to device
            input_ids = batch["input_ids"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)

            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.squeeze(-1).detach().view(-1)
            predictions.append(logits.cpu().numpy())

    return np.concatenate(predictions)
