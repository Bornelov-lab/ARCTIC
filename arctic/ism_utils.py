# Common functions for ISM

import random

import pandas as pd

from .splice_parsing import insert_splice_markers
from .utils import convert_to_codons


def mutate_sequence(sequence: str, mode: str = "nucleotide", skip_splice: bool=False) -> pd.DataFrame:
    """
    Performs saturation ISM for either nucleotides or synonymous codons.

    Returns a DataFrame with columns position, original_base/codon, mutated_base/codon and sequence.
    """
    aa_codon_dict = {
        "D": ["GAC", "GAT"],
        "E": ["GAA", "GAG"],
        "A": ["GCG", "GCT", "GCA", "GCC"],
        "S": ["TCC", "TCT", "TCG", "TCA", "AGT", "AGC"],
        "T": ["ACA", "ACG", "ACT", "ACC"],
        "N": ["AAT", "AAC"],
        "W": ["TGG"],
        "Y": ["TAT", "TAC"],
        "F": ["TTT", "TTC"],
        "C": ["TGT", "TGC"],
        "L": ["CTC", "CTT", "CTA", "TTA", "TTG", "CTG"],
        "I": ["ATA", "ATT", "ATC"],
        "M": ["ATG"],
        "V": ["GTC", "GTT", "GTG", "GTA"],
        "Q": ["CAG", "CAA"],
        "K": ["AAA", "AAG"],
        "R": ["AGA", "AGG", "CGG", "CGT", "CGC", "CGA"],
        "H": ["CAT", "CAC"],
        "P": ["CCG", "CCT", "CCC", "CCA"],
        " ": ["TAA", "TGA", "TAG"],
        "G": ["GGA", "GGC", "GGG", "GGT"],
    }
    genetic_code = {
        "GAC": "D",
        "GAT": "D",
        "GAA": "E",
        "GAG": "E",
        "GCG": "A",
        "GCT": "A",
        "GCA": "A",
        "GCC": "A",
        "TCC": "S",
        "TCT": "S",
        "TCG": "S",
        "TCA": "S",
        "AGT": "S",
        "AGC": "S",
        "ACA": "T",
        "ACG": "T",
        "ACT": "T",
        "ACC": "T",
        "AAT": "N",
        "AAC": "N",
        "TGG": "W",
        "TAT": "Y",
        "TAC": "Y",
        "TTT": "F",
        "TTC": "F",
        "TGT": "C",
        "TGC": "C",
        "CTC": "L",
        "CTT": "L",
        "CTA": "L",
        "TTA": "L",
        "TTG": "L",
        "CTG": "L",
        "ATA": "I",
        "ATT": "I",
        "ATC": "I",
        "ATG": "M",
        "GTC": "V",
        "GTT": "V",
        "GTG": "V",
        "GTA": "V",
        "CAG": "Q",
        "CAA": "Q",
        "AAA": "K",
        "AAG": "K",
        "AGA": "R",
        "AGG": "R",
        "CGG": "R",
        "CGT": "R",
        "CGC": "R",
        "CGA": "R",
        "CAT": "H",
        "CAC": "H",
        "CCG": "P",
        "CCT": "P",
        "CCC": "P",
        "CCA": "P",
        "TGA": " ",
        "TAA": " ",
        "TAG": " ",
        "GGA": "G",
        "GGC": "G",
        "GGG": "G",
        "GGT": "G",
    }
    nucleotides = ["A", "C", "G", "T"]

    mutations = []

    if mode == "nucleotide":
        for i, original_base in enumerate(sequence):
            if original_base == 'S' and skip_splice:
                continue
            for mut_base in nucleotides:
                if original_base == mut_base:
                    continue
                mutated_sequence = sequence[:i] + mut_base + sequence[i + 1 :]

                mutations.append(
                    {
                        "position": i,
                        "original_base": original_base,
                        "mutated_base": mut_base,
                        "sequence": mutated_sequence,
                    }
                )
    else:  # codon ISM
        codon_sequence = convert_to_codons(sequence).split(" ")
        for i, codon in enumerate(codon_sequence):
            try:
                aa = genetic_code[codon]
            except KeyError:
                continue
            for mut_codon in aa_codon_dict[aa]:
                if mut_codon == codon:
                    continue
                mutated_sequence = codon_sequence.copy()
                mutated_sequence[i] = mut_codon

                mutations.append(
                    {
                        "position": i,
                        "original_codon": codon,
                        "mutated_codon": mut_codon,
                        "sequence": "".join(mutated_sequence),
                    }
                )

    mutation_df = pd.DataFrame(mutations)

    return mutation_df


def optimize_csc(
    sequence: str,
    csc_df: pd.DataFrame,
    experiment: str = "mean_endo_csc",
    mode: str = "optimize",
    change_prob: float = 1.0,
    seed: int = 42,
):
    """
    Optimizes or deoptimizes a codon sequence to the most/least stable by codon stabilisation coefficient
    """
    random.seed(seed)

    if mode == "optimize":
        # Get highest CSC codon for each amino acid
        opt_df = csc_df.groupby("Name").idxmax()
    elif mode == "deoptimize":
        # Get the lowest CSC codon for each amino acid
        opt_df = csc_df.groupby("Name").idxmin()
    else:
        print(
            'Mode should be one of "optimize" or "deoptimize", returning the original sequence'
        )
        return sequence

    codon_sequence = convert_to_codons(sequence).split(" ")

    aa_sequence = [csc_df["Name"].get(codon, codon) for codon in codon_sequence]

    n_to_change = int(len(codon_sequence) * change_prob)
    mutate_idxs = random.sample(range(len(codon_sequence)), n_to_change)
    opt_codon_sequence = []
    for idx, (codon, aa) in enumerate(zip(codon_sequence, aa_sequence)):
        if idx in mutate_idxs and aa in opt_df[experiment]:
            opt_codon = opt_df[experiment][aa]
            opt_codon_sequence.append(opt_codon)
        else:
            opt_codon_sequence.append(codon)  # keep original

    return " ".join(opt_codon_sequence)


def randomize_splice_sites(
    sequence: str,
    seed: int = 42,
):
    """
    Inserts the same number of splice sites in a random position in the sequence
    """
    random.seed(seed)

    split_seq = sequence.split("SSS")
    n_sites = len(split_seq) - 1
    unspliced_sequence = "".join(split_seq)

    splice_locations = random.sample(range(len(unspliced_sequence)), n_sites)

    random_splice_seq = insert_splice_markers(unspliced_sequence, splice_locations)

    return "".join(random_splice_seq)


def insert_n_splice_sites(
    sequence: str,
    n_sites: int,
    seed: int = 42,
):
    """
    Inserts the same number of splice sites in a random position in the sequence
    """
    random.seed(seed)

    splice_locations = random.sample(range(len(sequence)), n_sites)

    random_splice_seq = insert_splice_markers(sequence, splice_locations)

    return "".join(random_splice_seq)
