"""Training utilities for deep embedded clustering models."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from anndata import AnnData
from sklearn.cluster import KMeans
from torch import nn, no_grad, optim

from sidus.externals.cluster_expression import apply_leiden
from sidus.tools.cluster._models import GCDEC1L, _row_l2
from sidus.utils._math import cluster_means


@dataclass
class TrainConfig:
    """Configuration for training DECTrainer."""

    optimizer_name: str = "adam"  # "sgd" or "adam"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 2000
    update_interval: int = 10
    tol: float = 1e-3
    init_mode: str = "leiden"  # "kmeans", "leiden", "predefined"
    init_labels: Sequence[int] | np.ndarray | None = None  # used if init_mode == "predefined"
    n_clusters: int = 7
    n_neighbors: int = 15  # for leiden init
    resolution: float = 1.0  # for leiden init
    ema_mu: float = 0.95  # EMA centers
    ema_p: float = 0.9  # EMA targets
    grad_clip: float = 5.0


class DECTrainer:
    """Trainer for Deep Embedded Clustering (DEC) using GCN encoder.

    Modeled after SpaGCN's training procedure. Every ``update_interval`` epochs the DEC target
    is refreshed, and the fit stops once fewer than ``tol`` of the hard assignments changed
    since the previous check. :class:`~.SpaGCNModel` holds the defaults used for spatial domains.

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
            if self.p_ema is None:
                self.p_ema = p_new
            else:
                self.p_ema.mul_(self.cfg.ema_p).add_(p_new * (1 - self.cfg.ema_p))

    @no_grad()
    def init_centers(self, x: torch.Tensor, a_hat: torch.Tensor) -> None:
        """Initialize the centers as the means of an initial clustering of the embeddings."""
        z = self.model.encode(x, a_hat)
        if self.model.row_l2:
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
            adata = AnnData(z_np)
            apply_leiden(
                adata,
                leiden={"resolution": self.cfg.resolution, "key_added": "leiden"},
                neighbors={"n_neighbors": self.cfg.n_neighbors, "use_rep": "X"},
            )
            y_pred = adata.obs["leiden"].astype("category").cat.codes.to_numpy()
        else:
            msg = (
                f"Unknown init_mode: {self.cfg.init_mode}. Must be one of "
                "predefined, kmeans, or leiden."
            )
            raise ValueError(msg)

        centers = torch.as_tensor(cluster_means(z_np, y_pred), dtype=z.dtype)
        self.model.mu = nn.Parameter(centers, requires_grad=self.model.mu.requires_grad)
        self.mu_ema = centers.clone()
        self.p_ema = None
        self._y_prev = None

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
        return delta < self.cfg.tol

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
            self.model.train()
            _, q = self.model(x, a_hat)
            # compute loss and update
            optimizer.zero_grad()
            self._update_p(q, epoch)
            loss = self.kld(self.p_ema, q)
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
            tuple of Latent representations, Soft assignments, and Hard cluster assignments.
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
            tuple of Latent representations, Soft assignments, and Hard cluster assignments.
        """
        self.fit(x, a_hat)
        return self.predict(x, a_hat)
