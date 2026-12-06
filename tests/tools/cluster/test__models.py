"""tests for the sidus.tools.cluster._models module."""

import numpy as np
import pytest
import torch
from torch.nn.functional import normalize

from sidus.tools.cluster._models import GCDEC1L, DECTrainer, TrainConfig

PLANTED = np.repeat([0, 1], 20)


class TestDECTrainer:
    """A DEC trainer fits a graph-convolution encoder and its cluster centres."""

    @pytest.fixture
    def blobs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Two separated blobs of 20 points in four features, on a graph with no edges."""
        rng = np.random.default_rng(0)
        centres = np.where(PLANTED[:, None] == 0, 5.0, -5.0)
        x = centres + rng.normal(scale=0.3, size=(40, 4))
        return torch.tensor(x, dtype=torch.float32), torch.eye(40)

    def test_target_distribution_sharpens_q_when_given_worked_example(self):
        """Squared assignments over cluster frequency, row-normalised, give the DEC target."""
        q = torch.tensor([[0.5, 0.5], [0.8, 0.2]], dtype=torch.float64)

        p = DECTrainer.target_distribution(q)

        np.testing.assert_allclose(p, [[0.35, 0.65], [0.896, 0.104]], rtol=1e-9)

    def test_kld_averages_row_divergences_when_given_worked_example(self):
        """A one-hot row against a uniform one diverges by ln 2; matching rows by zero."""
        p = torch.tensor([[1.0, 0.0], [0.5, 0.5]], dtype=torch.float64)
        q = torch.full((2, 2), 0.5, dtype=torch.float64)

        assert DECTrainer.kld(p, q).item() == pytest.approx(np.log(2) / 2, rel=1e-9)

    @pytest.mark.parametrize(
        "build",
        [
            {"init_mode": "kmeans", "n_clusters": 2},
            {"init_mode": "leiden", "resolution": 0.1},
            {"init_mode": "predefined", "init_labels": PLANTED},
        ],
        ids=["kmeans", "leiden", "predefined"],
    )
    def test_fit_predict_recovers_planted_blobs_when_init_mode_varies(self, blobs, build):
        """Every initialisation recovers two planted blobs."""
        torch.manual_seed(0)
        trainer = DECTrainer(GCDEC1L(4, 4), TrainConfig(max_epochs=50, **build))

        _, _, y = trainer.fit_predict(*blobs)

        np.testing.assert_array_equal(y, PLANTED if y[0] == 0 else 1 - PLANTED)

    @pytest.mark.parametrize("optimizer_name", ["sgd", "adam"], ids=["sgd", "adam"])
    def test_fit_predict_returns_arrays_when_optimizer_varies(self, blobs, optimizer_name):
        """Either optimizer fits, giving embeddings, row-stochastic ``q`` and its argmax."""
        torch.manual_seed(0)
        cfg = TrainConfig(optimizer_name=optimizer_name, init_mode="kmeans", n_clusters=2)
        trainer = DECTrainer(GCDEC1L(4, 3), cfg)

        z, q, y = trainer.fit_predict(*blobs)

        assert all(isinstance(out, np.ndarray) for out in (z, q, y))
        assert (z.shape, q.shape) == ((40, 3), (40, 2))
        np.testing.assert_allclose(q.sum(axis=1), 1.0, rtol=1e-5)
        np.testing.assert_array_equal(y, q.argmax(axis=1))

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
        trainer = DECTrainer(GCDEC1L(4, 4), TrainConfig(n_clusters=2, **build))

        with pytest.raises(ValueError, match=match):
            trainer.fit(*blobs)

    def test_fit_predict_recovers_blobs_when_refit_on_fewer_points(self, blobs):
        """A fitted trainer fits a second dataset of another size from scratch."""
        torch.manual_seed(0)
        x, a_hat = blobs
        trainer = DECTrainer(GCDEC1L(4, 4), TrainConfig(init_mode="kmeans", n_clusters=2))
        trainer.fit(x, a_hat)

        _, q, y = trainer.fit_predict(x[10:30], a_hat[10:30, 10:30])

        expected = PLANTED[10:30]
        assert q.shape == (20, 2)
        np.testing.assert_array_equal(y, expected if y[0] == 0 else 1 - expected)

    def test_init_centers_lie_in_assignment_space_when_row_l2_varies(self, blobs):
        """Centres are the planted means of the embeddings the model assigns from."""
        x, a_hat = blobs
        raw, unit = GCDEC1L(4, 3), GCDEC1L(4, 3, row_l2=True)
        cfg = TrainConfig(init_mode="predefined", init_labels=PLANTED)
        DECTrainer(raw, cfg).init_centers(x, a_hat)
        DECTrainer(unit, cfg).init_centers(x, a_hat)

        with torch.no_grad():
            z_raw, z_unit = raw.encode(x, a_hat), normalize(unit.encode(x, a_hat))

        expected_raw = torch.stack([z_raw[:20].mean(0), z_raw[20:].mean(0)])
        expected_unit = torch.stack([z_unit[:20].mean(0), z_unit[20:].mean(0)])
        np.testing.assert_allclose(raw.mu.detach(), expected_raw, rtol=1e-5)
        np.testing.assert_allclose(unit.mu.detach(), expected_unit, rtol=1e-5)

    @pytest.mark.parametrize(
        ("update_mu", "moved"), [(True, True), (False, False)], ids=["trainable", "fixed"]
    )
    def test_fit_moves_centres_when_trainable_and_fixes_them_otherwise(
        self, blobs, update_mu, moved
    ):
        """Centres leave their initial means during a fit only when the model trains them."""
        torch.manual_seed(0)
        model = GCDEC1L(4, 4, update_mu=update_mu)
        trainer = DECTrainer(model, TrainConfig(init_mode="kmeans", n_clusters=2, tol=0.0))
        trainer.init_centers(*blobs)
        initial = model.mu.detach().clone()

        trainer.fit(*blobs)

        # fixed centres keep float32 rounding of the smoothing step, far below 1e-4
        assert ((model.mu.detach() - initial).abs().max().item() > 1e-4) is moved
