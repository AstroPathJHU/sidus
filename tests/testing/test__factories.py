"""Test the synthetic data builders."""

import numpy as np

from sidus.testing import AnnDataConfig, create_anndata


class TestCreateAnndata:
    """Tests for `create_anndata`."""

    def test_tables_own_arrays_when_config_supplies_them(self):
        """Tables built from one config own `X` and layers, leaving the caller's untouched."""
        x, alt = np.ones((4, 3)), np.zeros((4, 3))
        config = AnnDataConfig(x=x, layers={"alt": alt})
        first, second = create_anndata(config), create_anndata(config)

        first.X += 1
        first.layers["alt"] += 1

        for owned in (x, second.X):
            np.testing.assert_array_equal(owned, np.ones((4, 3)))
        for owned in (alt, second.layers["alt"]):
            np.testing.assert_array_equal(owned, np.zeros((4, 3)))
        assert list(config.layers) == ["alt"]
