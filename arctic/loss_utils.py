from typing import Dict, List, Union

import numpy as np
import torch
from Bio.Align import substitution_matrices
from nltk.tree import Tree


def build_codon_tree(aa_token_dict: Dict[str, List[str]]) -> Tree:
    """
    Creates nltk tree to represent codon hierarchy

    Args:
    - aa_token_dict (Dict[str: List[str]]): amino acid: token mapping

    Returns:
    - Tree: a tree representing the codon hierarchy.
    """
    root = Tree("Tokens", [])

    # Create subtrees for "Coding" and "Non-coding"
    coding_branch = Tree("Coding", [])
    non_coding_branch = Tree("Non-coding", [])

    # Loop through the amino acid dictionary and add the corresponding subtrees
    for amino_acid, tokens in aa_token_dict.items():
        # Create an amino acid subtree where the codons are the actual leaf nodes
        if "Stop" in amino_acid:  # Change back if it doesn't improve.
            amino_acid_branch = Tree(amino_acid, tokens)
            non_coding_branch.append(amino_acid_branch)
        elif "Special" in amino_acid:
            special_branch = Tree(amino_acid, tokens)
        else:
            amino_acid_branch = Tree(amino_acid, tokens)
            coding_branch.append(amino_acid_branch)

    # Append the "Coding" and "Non-coding" branches to the root
    root.append(coding_branch)
    root.append(non_coding_branch)
    root.append(special_branch)

    return root


def build_blosum_codon_tree(aa_token_dict: Dict[str, List[str]]) -> Tree:
    """
    Creates nltk tree to represent codon hierarchy with grouped amino acids in the coding branch.

    Args:
    - aa_token_dict (Dict[str: List[str]]): amino acid: token mapping

    Returns:
    - Tree: a tree representing the codon hierarchy.
    """
    root = Tree("Tokens", [])

    # Create subtrees for "Coding" and "Non-coding"
    coding_branch = Tree("Coding", [])
    non_coding_branch = Tree("Non-coding", [])

    # Define amino acid groups
    aa_groups = {
        "Cys": ["C"],
        "Pro": ["P"],
        "Polar": ["S", "T", "A", "G"],
        "DEQN": ["D", "E", "Q", "N"],
        "Positive": ["H", "R", "K"],
        "Hydrophobic": ["M", "I", "L", "V"],
        "Aromatic": ["W", "Y", "F"],
    }

    # Handle non-coding and special first
    special_branch = None
    for amino_acid, tokens in aa_token_dict.items():
        if "Stop" in amino_acid:
            non_coding_branch.append(Tree(amino_acid, tokens))
        elif "Special" in amino_acid:
            special_branch = Tree(amino_acid, tokens)

    # Build grouped coding branch
    for group_name, group in aa_groups.items():
        group_branch = Tree(group_name, [])
        for aa in group:
            if aa in aa_token_dict:
                aa_branch = Tree(aa, aa_token_dict[aa])
                group_branch.append(aa_branch)
        coding_branch.append(group_branch)

    # Assemble the full tree
    root.append(coding_branch)
    root.append(non_coding_branch)
    if special_branch:
        root.append(special_branch)

    return root


def compute_weights_tree(tree: Tree, alpha: float = 0.3, depth: int = 1) -> Tree:
    """
    Constructs a weights tree where each node's value is proportional to its depth.

    Args:
    - tree (Tree): Input tree.
    - depth (int): Current depth (root is depth=1).

    Returns:
    - Tree: A new tree where each node is the weight (depth) value.
    """
    # Base case: If it's a leaf, return weight.
    if not isinstance(tree, Tree) or len(tree) == 0:
        return np.exp(-alpha * (depth - 1))

    weighted_subtrees = [
        compute_weights_tree(child, alpha, depth + 1) for child in tree
    ]

    # Set weight to exp(-alpha * (h-1)).
    return Tree(np.exp(-alpha * (depth - 1)), weighted_subtrees)


def get_label(node: Union[str, Tree]) -> str:
    if isinstance(node, Tree):
        return node.label()
    else:
        return node


def compute_blosum_weights(
    aa_token_dict: Dict[str, List[str]], alpha: float = 0.3, vocab_size: int = 69
) -> torch.Tensor:
    """
    Computes hierarchical weights incorporating BLOSUM62 similarity between
    amino acids. Amino acids are given weights scaled by their BLOSUM distance.

    Args:
    - aa_token_dict (Dict[str: List[str]]): amino acid: token mapping.
    - alpha (float): hierarchical scaling factor.
    - vocab_size (int): number of tokens in the tokenizer vocab.

    Returns:
     - weights (torch.Tensor): weights tensor of shape (vocab_size, vocab_size)
    """

    # Precompute exponential weights
    exp_weights = {
        1: np.exp(-alpha * 0),
        2: np.exp(-alpha * 1),
        3: np.exp(-alpha * 2),
        4: np.exp(-alpha * 3),
    }

    # Load and process BLOSUM62 matrix
    blosum62 = substitution_matrices.load("BLOSUM62")
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    blosum62_w = blosum62.select(amino_acids).copy()

    # Avoid self-substitutions skewing probabilities
    np.fill_diagonal(blosum62_w, -np.inf)

    # Apply softmax to get probabilities
    blosum62_max = np.max(blosum62_w, axis=1, keepdims=True)
    exp_blosum = np.exp(blosum62_w - blosum62_max)
    blosum62_w = exp_blosum / np.sum(exp_blosum, axis=1, keepdims=True)

    # Min-max scale values between a threshold dependent on alpha.
    thres = (exp_weights[2] - exp_weights[3]) / 2
    blosum_min = np.min(blosum62_w, axis=1, keepdims=True)
    blosum_max = np.max(blosum62_w, axis=1, keepdims=True)
    blosum62_w = -thres + (blosum62_w - blosum_min) * (2 * thres) / (
        blosum_max - blosum_min
    )

    # Create aa index mapping for faster lookup
    aa_to_idx = {aa: i for i, aa in enumerate(amino_acids)}

    weights = np.ones((vocab_size, vocab_size), dtype=np.float32)

    # Initialise self weights
    # np.fill_diagonal(weights, exp_weights[4])
    np.fill_diagonal(weights, 0)

    # Create token to index mapping
    token_to_idxs = {}
    for aa, tokens in aa_token_dict.items():
        if not isinstance(tokens, list):
            tokens = [tokens]
        for token in tokens:
            if aa not in token_to_idxs:
                token_to_idxs[aa] = []
            token_to_idxs[aa].append(token)

    # Process amino acids in batches
    for aa in aa_token_dict:
        if aa not in ["Stop", "Special"]:
            aa_idx = aa_to_idx[aa]
            blosum_aa_row = blosum62_w[aa_idx]

            for token in token_to_idxs.get(aa, []):
                # Same amino acid codons
                for sub_token in token_to_idxs.get(aa, []):
                    if token != sub_token:
                        weights[token, sub_token] = exp_weights[3]

                # Different amino acids
                for sub_aa, sub_tokens in aa_token_dict.items():
                    if sub_aa not in ["Stop", "Special"] and sub_aa != aa:
                        sub_aa_idx = aa_to_idx[sub_aa]
                        weight_value = exp_weights[2] - blosum_aa_row[sub_aa_idx]
                        if not isinstance(sub_tokens, list):
                            sub_tokens = [sub_tokens]
                        weights[token, sub_tokens] = weight_value
                    elif sub_aa in ["Stop", "Special"]:
                        if not isinstance(sub_tokens, list):
                            sub_tokens = [sub_tokens]
                        weights[token, sub_tokens] = exp_weights[1]

        elif aa == "Stop":
            for token in token_to_idxs.get(aa, []):
                # Stop codons to other Stop codons
                for sub_token in token_to_idxs.get(aa, []):
                    if token != sub_token:
                        weights[token, sub_token] = exp_weights[3]

    return torch.tensor(weights, dtype=torch.float32)


def compute_blosum_weights_hybrid(
    aa_token_dict: Dict[str, List[str]], alpha: float = 0.3, vocab_size: int = 69
) -> torch.Tensor:
    """
    Computes hierarchical weights incorporating BLOSUM62 similarity between
    amino acids. Amino acids are given weights scaled by their BLOSUM distance.

    Args:
    - aa_token_dict (Dict[str: List[str]]): amino acid: token mapping.
    - alpha (float): hierarchical scaling factor.
    - vocab_size (int): number of tokens in the tokenizer vocab.

    Returns:
     - weights (torch.Tensor): weights tensor of shape (vocab_size, vocab_size)
    """

    # Load and process BLOSUM62 matrix
    blosum62 = substitution_matrices.load("BLOSUM62")
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    blosum62_w = blosum62.select(amino_acids).copy()

    # Avoid self-substitutions skewing distribution
    np.fill_diagonal(blosum62_w, 0)

    # Min-max scale values between a threshold dependent on alpha.
    blosum_min = np.min(blosum62_w, axis=1, keepdims=True)
    blosum_max = np.max(blosum62_w, axis=1, keepdims=True)
    blosum62_w = (blosum62_w - blosum_min) / (blosum_max - blosum_min)
    blosum62_w = 1 - blosum62_w

    # Create aa index mapping for faster lookup
    aa_to_idx = {aa: i for i, aa in enumerate(amino_acids)}

    weights = np.ones((vocab_size, vocab_size), dtype=np.float32)
    weights = weights + 0.1

    # Initialise self weights
    np.fill_diagonal(weights, 0)

    # Create token to index mapping
    token_to_idxs = {}
    for aa, tokens in aa_token_dict.items():
        if not isinstance(tokens, list):
            tokens = [tokens]
        for token in tokens:
            if aa not in token_to_idxs:
                token_to_idxs[aa] = []
            token_to_idxs[aa].append(token)

    # Process amino acids in batches
    for aa in aa_token_dict:
        if aa not in ["Stop", "Special"]:
            aa_idx = aa_to_idx[aa]
            blosum_aa_row = blosum62_w[aa_idx]

            for token in token_to_idxs.get(aa, []):
                # Same amino acid codons
                for sub_token in token_to_idxs.get(aa, []):
                    if token != sub_token:
                        weights[token, sub_token] = 0

                # Different amino acids
                for sub_aa, sub_tokens in aa_token_dict.items():
                    if sub_aa not in ["Stop", "Special"] and sub_aa != aa:
                        sub_aa_idx = aa_to_idx[sub_aa]
                        weight_value = blosum_aa_row[sub_aa_idx]
                        if not isinstance(sub_tokens, list):
                            sub_tokens = [sub_tokens]
                        weights[token, sub_tokens] = weight_value
                    elif sub_aa in ["Stop", "Special"]:
                        if not isinstance(sub_tokens, list):
                            sub_tokens = [sub_tokens]
                        weights[token, sub_tokens] = 1.5

        elif aa == "Stop":
            for token in token_to_idxs.get(aa, []):
                # Stop codons to other Stop codons
                for sub_token in token_to_idxs.get(aa, []):
                    if token != sub_token:
                        weights[token, sub_token] = 0

    return torch.tensor(weights, dtype=torch.float32)
