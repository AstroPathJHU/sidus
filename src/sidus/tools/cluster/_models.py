"""This module contains nn models for clustering."""

import math
import random
from dataclasses import dataclass

import anndata
import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import manual_seed as torch_manual_seed
from torch import nn, no_grad, optim
from torch import sparse as torch_sparse

from sidus.externals.cluster_expression import apply_leiden
from sidus.utils._math import cluster_means


def _set_rand_seeds(seed: int = 100) -> None:
    """Helper method to set appropriate rand seeds."""
    r_seed = t_seed = seed
    random.seed(r_seed)
    torch_manual_seed(t_seed)
    _ = np.random.default_rng(seed)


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
        z = (
            torch_sparse.mm(a_hat, support)  # pylint: disable=not-callable
            if a_hat.is_sparse
            else a_hat.mm(support)
        )
        if self.bias is not None:
            z = z + self.bias
        return z


def _row_l2(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute the row-wise L2 normalization of a tensor."""
    return x / (x.norm(p=2, dim=1, keepdim=True) + eps)


class GCDEC1L(nn.Module):
    """1-layer GCN encoder + DEC.

    This class wraps a GraphConvolution layer and provides methods for
    DEC-style clustering including target distribution computation and
    training utilities. It is modeled after SpaGCN's architecture.

    Args:
        n_features: Number of input features.
        hidden_dim: Number of hidden units.
        n_clusters: Number of clusters.
        alpha: Parameter for the Student's t-distribution.
        use_residual: Whether to use a residual connection.
        row_l2: Whether to apply row-wise L2 normalization.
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

        Initializes the weights of the graph convolution layer and the
        cluster centers.

        maybe need self.gc.reset_parameters()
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


@dataclass
class TrainConfig:
    """Configuration for training DECTrainer."""

    optimizer_name: str = "adam"  # "sgd" or "adam"
    row_l2: bool = True
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 2000
    update_interval: int = 10
    tol: float = 1e-3
    init_mode: str = "leiden"  # "kmeans", "leiden", "predefined"
    init_labels = None  # used if init_mode == "predefined"
    n_clusters: int = 7
    n_neighbors: int = 15  # for leiden init
    resolution: float = 1.0  # for leiden init
    update_mu: bool = False
    ema_mu: float = 0.95  # EMA centers
    ema_p: float = 0.9  # EMA targets
    grad_clip: float = 5.0
    verbose: bool = True


class DECTrainer:
    """Trainer for Deep Embedded Clustering (DEC) using GCN encoder.

    Modeled after SpaGCN's architecture and training procedure with
    bug fixes and improvements. See SpaGCN class for default parameters
    and architecture from that implementation.

    Args:
        model: GCDEC1L model to be trained.
        cfg: Training configuration.
    """

    def __init__(self, model: GCDEC1L, cfg: TrainConfig) -> None:
        self.model = model
        self.cfg = cfg
        self.mu_ema = None
        self.p_ema = None
        self._y_prev = None
        self._p = None

    @staticmethod
    def target_distribution(q: torch.Tensor) -> torch.Tensor:
        """Compute target distribution p from soft assignments q."""
        w = (q**2) / (q.sum(0, keepdim=True) + 1e-12)
        return w / (w.sum(1, keepdim=True) + 1e-12)

    @staticmethod
    def kld(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Kullback-Leibler divergence D_KL(P||Q)."""
        return torch.mean(torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12)), dim=1))

    def _update_p(self, q: torch.Tensor, epoch: int) -> None:
        """Update target distribution p using EMA."""
        if (epoch - 1) % self.cfg.update_interval == 0:
            p_new = self.target_distribution(q).detach()
            if self._p is None:
                self._p = p_new
            else:
                self._p.mul_(self.cfg.ema_p).add_(p_new * (1 - self.cfg.ema_p))

    @no_grad()
    def init_centers(self, x: torch.Tensor, a_hat: torch.Tensor) -> None:
        """Initialize cluster centers using KMeans on the encoded features."""
        z = self.model.encode(x, a_hat)
        if self.cfg.row_l2:
            z = _row_l2(z)
        z_np = z.cpu().numpy()
        #
        if self.cfg.init_mode == "predefined":
            if self.cfg.init_labels is None:
                msg = "init_labels required for predefined mode."
                raise ValueError(msg)
            y_pred = np.array(self.cfg.init_labels)
        elif self.cfg.init_mode == "kmeans":
            y_pred = KMeans(self.cfg.n_clusters, n_init=20, random_state=0).fit_predict(z_np)
        elif self.cfg.init_mode == "leiden":
            adata = anndata.AnnData(z_np)
            apply_leiden(
                adata,
                leiden={
                    "resolution": self.cfg.resolution,
                    "key_added": "leiden",
                },
                neighbors={"n_neighbors": self.cfg.n_neighbors, "use_rep": "X"},
            )
            y_pred = adata.obs["leiden"].astype("category").cat.codes.to_numpy()
        else:
            msg = (
                f"Unknown init_mode: {self.cfg.init_mode}. Must be one of "
                "predefined, kmeans, or leiden."
            )
            raise ValueError(msg)

        cluster_centers = cluster_means(z_np, y_pred)
        self.model.mu.resize_(len(cluster_centers), self.model.mu.size(1))
        self.model.mu.data.copy_(torch.tensor(cluster_centers))
        self.mu_ema = torch.tensor(cluster_centers).clone()
        self.p_ema = None

    def _select_optimizer(self) -> optim.Optimizer:
        """Select optimizer based on configuration."""
        if self.cfg.optimizer_name == "sgd":
            return optim.SGD(self.model.parameters(), lr=self.cfg.lr, momentum=0.9)
        if self.cfg.optimizer_name == "adam":
            return optim.Adam(
                self.model.parameters(),
                lr=self.cfg.lr,
                weight_decay=self.cfg.weight_decay,
            )
        msg = (
            f"Unsupported optimizer: {self.cfg.optimizer_name}. "
            "Supported optimizers are 'sgd' and 'adam'."
        )
        raise ValueError(msg)

    def _early_stop(self, q: torch.Tensor, epoch: int) -> bool:
        """Check for early stopping criteria."""
        if epoch % self.cfg.update_interval != 0:
            return False
        y = torch.argmax(q, dim=1)
        if self._y_prev is None:
            self._y_prev = y.detach().clone()
            return False
        delta = (y != self._y_prev).float().mean().item()
        self._y_prev = y.detach().clone()
        if self.cfg.verbose:
            pass
        if delta < self.cfg.tol:
            if self.cfg.verbose:
                pass
            return True
        return False

    def fit(self, x: torch.Tensor, a_hat: torch.Tensor) -> None:
        """Train the model using DEC.

        Args:
            x: Input feature matrix.
            a_hat: Adjacency matrix.
        """
        # dev = x.device noqa: ERA001
        self.init_centers(x, a_hat)
        optimizer = self._select_optimizer()
        # sch = torch.optim.lr_scheduler.CosineAnnealingLR( noqa: ERA001
        #   optimizer, T_max=self.cfg.max_epochs)
        #
        for epoch in range(1, self.cfg.max_epochs + 1):
            #
            if self.cfg.verbose:
                pass
            self.model.train()
            _, q = self.model(x, a_hat)
            # compute loss and update
            optimizer.zero_grad()
            self._update_p(q, epoch)
            loss = self.kld(self._p, q)
            loss.backward()
            if self.cfg.grad_clip:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            optimizer.step()
            # sch.step() noqa: ERA001
            # EMA centers
            with no_grad():
                self.mu_ema.mul_(self.cfg.ema_mu).add_(self.model.mu * (1 - self.cfg.ema_mu))
                self.model.mu.copy_(self.mu_ema)
            # early stop by assignment stability
            if self._early_stop(q, epoch):
                break

        self.model.eval()

    def predict(
        self, x: torch.Tensor, a_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Make predictions with the trained model.

        Args:
            x: Input feature matrix.
            a_hat: Adjacency matrix.

        Returns:
            tuple of Latent representations, Soft assignments,
            and Hard cluster assignments.
        """
        with no_grad():
            z, q = self.model(x, a_hat)
            y = torch.argmax(q, 1)
        return z.cpu().numpy(), q.cpu().numpy(), y.cpu().numpy()

    def fit_predict(
        self, x: torch.Tensor, a_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fit the model and make predictions.

        Args:
            x: Input feature matrix.
            a_hat: Adjacency matrix.

        Returns:
            tuple of Latent representations, Soft assignments,
            and Hard cluster assignments.
        """
        self.fit(x, a_hat)
        return self.predict(x, a_hat)
