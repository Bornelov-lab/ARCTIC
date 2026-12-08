### Building a custom tokenizer from a hand-crafted dictionary ###
# Builds codon_tokenizer (69 tokens) and codon_tokenizer_sss (70 tokens, + "SSS" splice-site marker)

# Libraries
import os
import itertools
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

# Define special tokens
special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

# Generate all 3-mers (codons) from A, C, G, T, N
# nucleotides = ["A", "C", "G", "T", "N"] # Including an unknown nt
nucleotides = ["A", "C", "G", "T"]
# Just set codons = nucleotides for single nucleotide tokenization and rest of script will run.
codons = [
    "".join(p) for p in itertools.product(nucleotides, repeat=3)
]  # 4^3=64 or 5^3 = 125 codons
print(codons)

# Splice-site marker, added last so codon ids are the same in both tokenizers
splice_token = "SSS"

for vocab, tok_file_path in [
    (special_tokens + codons, "tokenizer/codon_tokenizer.json"),
    (special_tokens + codons + [splice_token], "tokenizer/codon_tokenizer_sss.json"),
]:
    # Final vocabulary and dictionary
    vocab_dict = {token: idx for idx, token in enumerate(vocab)}

    # Use the dictionary for the tokenizer
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab_dict, unk_token="[UNK]"))

    # Use whitespace as the pre-tokenizer (expects space-separated codons)
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    # Define post-processing to add [CLS] and [SEP] tokens
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[
            ("[CLS]", vocab_dict["[CLS]"]),  # Index of [CLS]
            ("[SEP]", vocab_dict["[SEP]"]),  # Index of [SEP]
        ],
    )

    # Save the tokenizer to a JSON file
    tok_dir = tok_file_path.split(".")[0]
    os.makedirs(tok_dir, exist_ok=True)
    tokenizer.save(tok_file_path)

    # Load the tokenizer using Hugging Face's PreTrainedTokenizerFast
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=tok_file_path,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )

    # Save the tokenizer for future use
    tok_dir = tok_file_path.split(".")[0]
    print(tok_dir)
    os.makedirs(tok_dir, exist_ok=True)
    hf_tokenizer.save_pretrained(tok_dir)
    print(f"Custom tokenizer created and saved to {tok_dir}.")
