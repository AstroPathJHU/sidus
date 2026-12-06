"""Test the synthetic data builders."""

import numpy as np
import pytest

from sidus.testing import AnnDataConfig, SpatialDataConfig, create_anndata, create_sdata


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


class TestCreateSdata:
    """Tests for `create_sdata`."""

    def test_dummy_table_and_shapes_built_when_no_other_samples(self):
        """Unset, `other_samples` leaves the `dummy` table and a copy of the shapes."""
        sdata = create_sdata(SpatialDataConfig())

        dummy = sdata["dummy"]
        assert list(sdata.tables) == ["test_rna", "dummy"]
        assert list(sdata.shapes) == ["test_shapes", "dummy_shapes"]
        assert list(dummy.obs["total_counts"]) == [5, 10, 15, 20]
        assert list(dummy.obs["regions"]) == ["dummy_shapes"] * 4
        assert list(dummy.obs["another_column"]) == [0.0, 1.0, 2.0, 3.0]
        assert list(dummy.obs["sampleid"]) == ["dummy"] * 4
        assert sdata["dummy_shapes"].geom_equals(sdata["test_shapes"]).all()

    @pytest.mark.parametrize(
        ("sampleids", "single"),
        [(["pt02"], True), (["pt02"], False), (["pt02", "pt03"], False)],
        ids=["one-config", "list-of-one", "list-of-two"],
    )
    def test_other_samples_replace_dummy_when_given(self, sampleids, single):
        """Each further sample adds its own table, shapes and points and no dummy elements."""
        configs = [SpatialDataConfig(sampleid=sampleid) for sampleid in sampleids]
        other_samples = configs[0] if single else configs
        sdata = create_sdata(SpatialDataConfig(other_samples=other_samples))

        sampleids = ["test", *sampleids]
        assert list(sdata.tables) == [f"{sampleid}_rna" for sampleid in sampleids]
        assert list(sdata.shapes) == [f"{sampleid}_shapes" for sampleid in sampleids]
        assert list(sdata.points) == [f"{sampleid}_points" for sampleid in sampleids]
        for sampleid in sampleids:
            assert set(sdata[f"{sampleid}_rna"].obs["sampleid"]) == {sampleid}
            assert set(sdata[f"{sampleid}_shapes"]["sampleid"]) == {sampleid}
