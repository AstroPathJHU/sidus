"""tests for the sidus.tools.cluster._models module."""

import numpy as np
import pytest
import torch
from sklearn.metrics import adjusted_rand_score

from sidus.tools.cluster._models import GCDEC1L
from sidus.tools.cluster._train import DECTrainer, TrainConfig


class TestDECTrainer:
    """A DEC trainer fits a graph-convolution encoder and its cluster centers."""

    @pytest.fixture
    def blobs(self) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """Two separated blobs of 20 points in four features, on a graph with no edges.

        Returns the features, the adjacency, and the planted blob labels.
        """
        rng = np.random.default_rng(0)
        labels = np.repeat([0, 1], 20)
        x = np.where(labels[:, None] == 0, 5.0, -5.0) + rng.normal(scale=0.3, size=(40, 4))
        return torch.tensor(x, dtype=torch.float32), torch.eye(40), labels

    def test_target_distribution_sharpens_q_when_cluster_frequencies_differ(self):
        """Squared assignments over cluster frequency, row-normalized, give the DEC target."""
        q = torch.tensor([[0.5, 0.5], [0.8, 0.2]], dtype=torch.float64)
        p = DECTrainer.target_distribution(q)
        np.testing.assert_allclose(p, [[0.35, 0.65], [0.896, 0.104]], rtol=1e-9)

    def test_kld_averages_row_divergences_when_q_is_uniform(self):
        """A one-hot row against a uniform one diverges by ln 2; matching rows by zero."""
        p = torch.tensor([[1.0, 0.0], [0.5, 0.5]], dtype=torch.float64)
        q = torch.full((2, 2), 0.5, dtype=torch.float64)
        assert DECTrainer.kld(p, q).item() == pytest.approx(np.log(2) / 2, rel=1e-9)

    def test_init_centers_lie_in_assignment_space_when_row_l2_varies(self):
        """Centers are the label means of the embeddings, unit rows under ``row_l2``."""
        x = torch.tensor([[1.0, 1, 0, 0], [3, 3, 0, 0], [0, 0, 2, 2], [0, 0, 4, 4]])
        raw, unit = GCDEC1L(4, 4), GCDEC1L(4, 4, row_l2=True)
        cfg = TrainConfig(init_mode="predefined", init_labels=[0, 0, 1, 1])
        for model in (raw, unit):
            with torch.no_grad():
                model.gc.weight.copy_(torch.eye(4))
                model.gc.bias.zero_()
            DECTrainer(model, cfg).init_centers(x, torch.eye(4))

        s = 0.5**0.5
        np.testing.assert_allclose(raw.mu.detach(), [[2, 2, 0, 0], [0, 0, 3, 3]], rtol=1e-6)
        np.testing.assert_allclose(unit.mu.detach(), [[s, s, 0, 0], [0, 0, s, s]], rtol=1e-6)

    @pytest.mark.parametrize(
        ("build", "match"),
        [
            ({"init_mode": "predefined"}, "init_labels required"),
            ({"init_mode": "spectral"}, "Unknown init_mode"),
            ({"init_mode": "kmeans", "optimizer_name": "rmsprop"}, "Unsupported optimizer"),
        ],
        ids=["missing-labels", "init-mode", "optimizer"],
    )
    def test_fit_raises_when_config_is_invalid(self, blobs, build, match):
        """Predefined mode without labels, or an unknown mode or optimizer, is rejected."""
        x, a_hat, _ = blobs
        trainer = DECTrainer(GCDEC1L(4, 4), TrainConfig(n_clusters=2, **build))

        with pytest.raises(ValueError, match=match):
            trainer.fit(x, a_hat)

    @pytest.mark.parametrize("update_mu", [True, False], ids=["trainable", "fixed"])
    def test_centers_move_when_trainable_and_stay_otherwise(self, blobs, update_mu):
        """Centers leave their initial means during a fit only when the model trains them."""
        torch.manual_seed(0)
        x, a_hat, _ = blobs
        model = GCDEC1L(4, 4, update_mu=update_mu)
        trainer = DECTrainer(model, TrainConfig(init_mode="kmeans", n_clusters=2, tol=0.0))
        trainer.init_centers(x, a_hat)
        initial = model.mu.detach().clone()

        trainer.fit(x, a_hat)

        # fixed centers keep float32 rounding of the smoothing step, far below 1e-4
        assert ((model.mu.detach() - initial).abs().max().item() > 1e-4) is update_mu

    @pytest.mark.parametrize(
        "build",
        [
            {"init_mode": "kmeans"},
            {"init_mode": "leiden", "resolution": 0.1},
            {"init_mode": "predefined"},
            {"init_mode": "kmeans", "optimizer_name": "sgd"},
        ],
        ids=["kmeans", "leiden", "predefined", "sgd"],
    )
    def test_fit_predict_recovers_blobs_when_init_or_optimizer_varies(self, blobs, build):
        """Each initialization and optimizer recovers the blobs; ``q`` rows sum to 1."""
        torch.manual_seed(0)
        x, a_hat, labels = blobs
        cfg = TrainConfig(max_epochs=50, n_clusters=2, init_labels=labels, **build)

        z, q, y = DECTrainer(GCDEC1L(4, 3), cfg).fit_predict(x, a_hat)

        assert all(isinstance(out, np.ndarray) for out in (z, q, y))
        assert (z.shape, q.shape) == ((40, 3), (40, 2))
        np.testing.assert_allclose(q.sum(axis=1), 1.0, rtol=1e-5)
        np.testing.assert_array_equal(y, q.argmax(axis=1))
        assert adjusted_rand_score(labels, y) == 1.0

    def test_fit_predict_recovers_blobs_when_refit_on_fewer_points(self, blobs):
        """A fitted trainer fits a second dataset of another size from scratch."""
        torch.manual_seed(0)
        x, a_hat, labels = blobs
        trainer = DECTrainer(GCDEC1L(4, 4), TrainConfig(init_mode="kmeans", n_clusters=2))
        trainer.fit(x, a_hat)
        _, q, y = trainer.fit_predict(x[10:30], a_hat[10:30, 10:30])
        assert q.shape == (20, 2)
        assert adjusted_rand_score(labels[10:30], y) == 1.0
