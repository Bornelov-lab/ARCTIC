# Functions for defining Hierarchical Cross Entropy Loss for Codons

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from nltk.tree import Tree

from .defaults import AA_CODON_DICT, BASE_VOCAB
from .loss_utils import (
    build_blosum_codon_tree,
    build_codon_tree,
    compute_blosum_weights,  # noqa
    compute_blosum_weights_hybrid,
    compute_weights_tree,
    get_label,
)


class HierarchicalLLLoss(nn.Module):
    """
    Hierachical log likelihood loss.

    The weights must be implemented as a nltk.tree object and each node must
    be a float which corresponds to the weight associated with the edge going
    from that node to its parent. The value at the origin is not used and the
    shapre of the weight tree must be the same as the associated hierarchy.

    The input is a flat probability vector in which each entry corresponds to
    a leaf node of the tree. We use alphabetical ordering on the leaf nodes
    labels, which corresponds to the 'normal' imagenet ordering.

    Args:
        hierarchy: The hierarchy used to define the loss.
        classes: A list of classes defining the order of the leaf nodes.
        weights: The weights as a tree of similar shape as hierarchy.
    """

    def __init__(self, hierarchy: Tree, classes: List[str], weights: Tree):
        super().__init__()

        assert hierarchy.treepositions() == weights.treepositions()

        # the tree positions of all the leaves
        positions_leaves = {
            get_label(hierarchy[p]): p for p in hierarchy.treepositions("leaves")
        }
        num_classes = len(positions_leaves)

        # we use classes in the given order
        positions_leaves = [positions_leaves[c] for c in classes]

        # the tree positions of all the edges (we use the bottom node position)
        positions_edges = hierarchy.treepositions()[1:]  # the first one is the origin

        # map from position tuples to leaf/edge indices
        index_map_leaves = {
            positions_leaves[i]: i for i in range(len(positions_leaves))
        }
        index_map_edges = {positions_edges[i]: i for i in range(len(positions_edges))}

        # edge indices corresponding to the path from each index to the root
        edges_from_leaf = [
            [index_map_edges[position[:i]] for i in range(len(position), 0, -1)]
            for position in positions_leaves
        ]

        # get max size for the number of edges to the root
        num_edges = max([len(p) for p in edges_from_leaf])

        # helper that returns all leaf positions from another position wrt to the original position
        def get_leaf_positions(position):
            node = hierarchy[position]
            if isinstance(node, Tree):
                return node.treepositions("leaves")
            else:
                return [()]

        # indices of all leaf nodes for each edge index
        leaf_indices = [
            [index_map_leaves[position + leaf] for leaf in get_leaf_positions(position)]
            for position in positions_edges
        ]

        # save all relevant information as pytorch tensors for computing the loss on the gpu
        self.register_buffer(
            "onehot_den",
            torch.zeros([num_classes, num_classes, num_edges], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "onehot_num",
            torch.zeros([num_classes, num_classes, num_edges], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "weights",
            torch.zeros([num_classes, num_edges], dtype=torch.float32),
            persistent=False,
        )
        # one hot encoding of the numerators and denominators and store weights
        for i in range(num_classes):
            for j, k in enumerate(edges_from_leaf[i]):
                self.onehot_num[i, leaf_indices[k], j] = 1.0
                self.weights[i, j] = get_label(weights[positions_edges[k]])
            for j, k in enumerate(edges_from_leaf[i][1:]):
                self.onehot_den[i, leaf_indices[k], j] = 1.0
            self.onehot_den[i, :, j + 1] = (
                1.0  # the last denominator is the sum of all leaves
            )

    def forward(self, inputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Foward pass, computing the loss.

        Args:
            inputs: Class _probabilities_ ordered as the input hierarchy.
            target: The index of the ground truth class.
        """
        inputs = inputs.float()
        # add a dimension to inputs
        inputs = torch.unsqueeze(inputs, 1)
        # sum of probabilities for numerators
        num = torch.squeeze(torch.bmm(inputs, self.onehot_num[target])).float()
        # sum of probabilities for denominators
        den = torch.squeeze(torch.bmm(inputs, self.onehot_den[target])).float()
        # compute the neg logs for non zero numerators and store in there
        idx = num != 0
        num[idx] = -torch.log(num[idx] / den[idx])
        # weighted sum of all logs for each path (we flip because it is numerically more stable)
        num = torch.sum(torch.flip(self.weights[target] * num, dims=[1]), dim=1)
        # return sum of losses / batch size
        return torch.mean(num)


class HierarchicalCrossEntropyLoss(HierarchicalLLLoss):
    """
    Combines softmax with HierarchicalNLLLoss. Note that the softmax is flat.
    """

    def __init__(
        self,
        hierarchy: Tree,
        classes: List[str],
        weights: Tree,
        ignore_index: int = -100,
    ):
        super().__init__(hierarchy, classes, weights)
        self.ignore_index = ignore_index

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        inputs: Tensor of shape (batch_size, num_classes) - raw logits.
        targets: Tensor of shape (batch_size,) - target class indices.
        """

        # Create a mask for valid indices (where index != ignore_index)
        mask = targets != self.ignore_index

        valid_inputs = inputs[mask]
        valid_targets = targets[mask]

        # If there are no valid tokens, return zero loss
        if valid_inputs.shape[0] == 0:
            return torch.tensor(0.0, device=inputs.device, dtype=inputs.dtype)

        probs = F.softmax(valid_inputs, dim=1)

        return super().forward(probs, valid_targets)


class CodonHierarchicalCrossEntropyLoss(HierarchicalCrossEntropyLoss):
    """
    Hierarchical cross entropy loss for codon language modelling.
    Pre-comuptes the hierarchy and weights tress for faster computation.
    """

    def __init__(
        self,
        vocab: Dict[str, int] = BASE_VOCAB,
        aa_codon_dict: Dict[str, List[str]] = AA_CODON_DICT,
        alpha: float = 0.3,
    ):
        self.alpha = alpha

        aa_token_dict = {
            aa: [vocab[codon] for codon in codons]
            for aa, codons in aa_codon_dict.items()
        }
        aa_token_dict["Special"] = [vocab[k] for k, v in vocab.items() if len(k) != 3]
        classes = [
            *range(len(vocab))
        ]  # Enforce class order to match token probabilities
        codon_tree = build_codon_tree(aa_token_dict)
        weights_tree = compute_weights_tree(codon_tree, alpha=alpha)

        super().__init__(codon_tree, classes, weights_tree)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return super().forward(inputs, targets)


class BlosumHierarchicalCrossEntropyLoss(HierarchicalCrossEntropyLoss):
    """
    Hierarchical cross entropy loss for codon language modelling,
    including domain knowledge of substitution matrices.
    """

    def __init__(
        self,
        vocab: Dict[str, int] = BASE_VOCAB,
        aa_codon_dict: Dict[str, List[str]] = AA_CODON_DICT,
        alpha: float = 0.3,
    ):
        self.alpha = alpha

        aa_token_dict = {
            aa: [vocab[codon] for codon in codons]
            for aa, codons in aa_codon_dict.items()
        }
        aa_token_dict["Special"] = [vocab[k] for k, v in vocab.items() if len(k) != 3]
        classes = [
            *range(len(vocab))
        ]  # Enforce class order to match token probabilities
        codon_tree = build_blosum_codon_tree(aa_token_dict)
        weights_tree = compute_weights_tree(codon_tree, alpha=alpha)

        super().__init__(codon_tree, classes, weights_tree)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return super().forward(inputs, targets)


class TargetWeightedCrossEntropyLoss(nn.Module):
    """
    Weighted cross entropy loss where weights differ depending on the target.
    """

    def __init__(self, weights: torch.Tensor, ignore_index: int = -100):
        super().__init__()
        self.ignore_index = ignore_index
        self.register_buffer("weights", weights, persistent=False)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        inputs: Tensor of shape (batch_size, num_classes) - raw logits.
        targets: Tensor of shape (batch_size,) - target class indices.
        """

        inputs = inputs.float()
        weights = self.weights.to(inputs.device).to(inputs.dtype)
        # Create a mask for valid indices (where index != ignore_index)
        mask = targets != self.ignore_index

        valid_inputs = inputs[mask]
        valid_targets = targets[mask]

        # If there are no valid tokens, return zero loss
        if valid_inputs.shape[0] == 0:
            return torch.tensor(0.0, device=inputs.device, dtype=inputs.dtype)

        probs = F.softmax(valid_inputs, dim=1)

        weighted_loss = torch.sum(
            torch.flip(weights[valid_targets] * probs, dims=[1]), dim=1
        )

        # Return mean loss
        return torch.mean(weighted_loss)


class BlosumWeightedLoss(TargetWeightedCrossEntropyLoss):
    """
    Hierarchical weighted cross entropy loss for codon language modelling.
    """

    def __init__(
        self,
        vocab: Dict[str, int] = BASE_VOCAB,
        aa_codon_dict: Dict[str, List[str]] = AA_CODON_DICT,
        alpha: float = 0.3,
    ):
        self.alpha = alpha

        aa_token_dict = {
            aa: [vocab[codon] for codon in codons]
            for aa, codons in aa_codon_dict.items()
        }
        aa_token_dict["Special"] = [vocab[k] for k, v in vocab.items() if len(k) != 3]

        weights = compute_blosum_weights_hybrid(
            aa_token_dict, alpha, vocab_size=len(vocab)
        )  # Combine this with normal CE for a pseudo-hierarchical system.

        super().__init__(weights)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return super().forward(inputs, targets)
