"""This module contains nn models for clustering."""

import math
import random

import torch
from torch import manual_seed as torch_manual_seed
from torch import nn, no_grad
from torch import sparse as torch_sparse


def _set_rand_seeds(seed: int = 100) -> None:
    """Helper method to set appropriate rand seeds."""
    r_seed = t_seed = seed
    random.seed(r_seed)
    torch_manual_seed(t_seed)


class GraphConvolution1L(nn.Module):
    """Simple GCN layer, similar to https://arxiv.org/abs/1609.02907."""

    def __init__(self, in_features: int, out_features: int, *, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.parameter.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.parameter.Parameter(torch.empty(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Reset the parameters of the layer.

        Initializes the weights and biases of the layer.
        Does this based on the size of the input features.
        """
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        with no_grad():
            self.weight.uniform_(-stdv, stdv)
            if self.bias is not None:
                self.bias.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor) -> torch.Tensor:
        """Forward pass for the graph convolution layer.

        Args:
            x: Input feature matrix.
            a_hat: Adjacency matrix.

        Returns:
            torch.Tensor: Output feature matrix.
        """
        support = x @ self.weight  # (N, Fout)
        z = torch_sparse.mm(a_hat, support) if a_hat.is_sparse else a_hat.mm(support)
        if self.bias is not None:
            z = z + self.bias
        return z


def _row_l2(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute the row-wise L2 normalization of a tensor."""
    return x / (x.norm(p=2, dim=1, keepdim=True) + eps)


class GCDEC1L(nn.Module):
    """1-layer GCN encoder + DEC.

    This class wraps a GraphConvolution layer and provides methods for DEC-style clustering
    including target distribution computation and training utilities. It is modeled after
    SpaGCN's architecture.

    Args:
        n_features: Number of input features.
        hidden_dim: Number of hidden units.
        n_clusters: Number of clusters.
        alpha: Parameter for the Student's t-distribution.
        use_residual: Whether to add a linear skip connection to the encoding.
        row_l2: Whether embeddings and centers are compared after row-wise L2 normalization.
        update_mu: Whether the cluster centers are trained along with the encoder.
    """

    def __init__(
        self,
        n_features: int,
        n_hidden: int,
        alpha: float = 0.2,
        *,
        use_residual: bool = False,
        row_l2: bool = False,
        update_mu: bool = False,
    ) -> None:
        super().__init__()
        self.gc = GraphConvolution1L(n_features, n_hidden)
        self.skip = nn.Linear(n_features, n_hidden, bias=False) if use_residual else None
        self.row_l2 = row_l2
        self.mu = nn.Parameter(
            torch.empty(1, n_hidden), requires_grad=update_mu
        )  # cluster centers
        self.alpha = float(alpha)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Reset the parameters of the model.

        Initializes the weights of the graph convolution layer and the cluster centers.
        """
        nn.init.xavier_uniform_(self.mu)

    def encode(self, x: torch.Tensor, a_hat: torch.Tensor) -> torch.Tensor:
        """Encode input features using GCN layer."""
        z = self.gc(x, a_hat)
        if self.skip is not None:
            z = z + self.skip(x)
        return z

    def soft_assign(self, z: torch.Tensor) -> torch.Tensor:
        """Compute soft assignments using Student-t distribution."""
        if self.row_l2:
            z = _row_l2(z)
            mu = _row_l2(self.mu)
        else:
            mu = self.mu
        # fast squared distances
        z2 = (z * z).sum(1, keepdim=True)
        mu2 = (mu * mu).sum(1).unsqueeze(0)
        #
        dist2 = (z2 + mu2 - 2.0 * (z @ mu.T)).clamp_min(0.0)
        base = 1.0 + dist2 / self.alpha
        #
        q = base.pow(-(self.alpha + 1.0) / 2.0)
        return q / (q.sum(1, keepdim=True) + 1e-12)

    def forward(
        self, x: torch.Tensor, a_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the model."""
        z = self.encode(x, a_hat)
        q = self.soft_assign(z)
        return z, q
