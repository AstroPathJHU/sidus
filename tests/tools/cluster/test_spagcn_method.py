"""Tests for `sidus.tools.spagcn`."""

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import adjusted_rand_score
from spatialdata.transformations import Translation, get_transformation

from sidus import tools as tl
from sidus.logging.exceptions import SpaGCNInputError, TableAnalysisSelectionError
from sidus.testing import ImageConfig, create_image


class TestDomains:
    """`spagcn` writes each selected sample's planted domains to its table."""

    @pytest.mark.parametrize(
        "two_sample_sdata", [("pt01", "pt02")], indirect=True, ids=["project-table"]
    )
    def test_each_sample_recovers_domains_when_project_table_present(self, domain_sdata):
        """Each sample table gains categorical domains; the project table is left as it is."""
        tables = [domain_sdata["pt01_rna"], domain_sdata["pt02_rna"]]

        tl.spagcn(domain_sdata, n_clusters=2)

        for obs in (table.obs for table in tables):
            for key in ("pred", "refined_pred"):
                assert isinstance(obs[key].dtype, pd.CategoricalDtype)
                assert adjusted_rand_score(obs["domain"], obs[key]) == 1
        assert not {"pred", "refined_pred"} & set(domain_sdata["merged_rna"].obs)

    @pytest.mark.parametrize("domain_sdata", [3], indirect=True, ids=["three-domains"])
    def test_only_sample_clustered_when_sampleid_given(self, domain_sdata):
        """With ``sampleid`` only that sample is clustered, into ``n_clusters`` domains.

        Each planted domain holds most of one domain; a spot on the edge of the two-row middle
        domain may take its neighbors' domain.
        """
        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=3)

        obs = domain_sdata["pt01_rna"].obs
        majority = pd.crosstab(obs["domain"], obs["pred"].to_numpy()).idxmax(axis=1)
        assert obs["pred"].nunique() == majority.nunique() == 3
        assert "pred" not in domain_sdata["pt02_rna"].obs

    @pytest.mark.parametrize("n_clusters", [5, 6], ids=["five", "six"])
    def test_pred_has_n_clusters_levels_when_more_than_planted(self, domain_sdata, n_clusters):
        """``pred`` and ``refined_pred`` have ``n_clusters`` levels beyond the planted two."""
        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=n_clusters)

        obs = domain_sdata["pt01_rna"].obs
        assert obs["pred"].nunique() == obs["refined_pred"].nunique() == n_clusters

    def test_domains_follow_use_rep_when_named(self, domain_sdata):
        """The domains come from the ``use_rep`` embedding, not from ``X_pca``."""
        table = domain_sdata["pt01_rna"]
        table.obsm["X_domains"] = table.obsm["X_pca"]
        left = np.arange(30)[:, None] % 5 < 2
        table.obsm["X_pca"] = np.random.default_rng(1).normal(3.0 * left, 0.5, (30, 10))

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2, use_rep="X_domains")

        assert adjusted_rand_score(table.obs["domain"], table.obs["pred"]) == 1

    def test_labels_identical_when_run_again(self, domain_sdata):
        """A second run gives the same labels whatever the global random state."""
        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)
        obs = domain_sdata["pt01_rna"].obs
        first = obs[["pred", "refined_pred"]].copy()
        torch.rand(100)

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)

        pd.testing.assert_frame_equal(obs[["pred", "refined_pred"]], first)


class TestSpotAlignment:
    """Spots are matched to table rows by instance id, and read on the image's own grid."""

    def test_labels_follow_instance_ids_when_shapes_reordered(self, domain_sdata):
        """With shapes rows in another order, spots take their spatial neighbors' domain.

        Table rows 2 and 27 sit midway between the domains in expression, so their own
        neighborhood decides them. The caller's shapes keep their order and transformations.
        """
        domain_sdata["pt01_rna"].obsm["X_pca"][[2, 27]] = 1.5
        order = np.r_[0:30:2, 1:30:2]
        domain_sdata.shapes["pt01_shapes"] = domain_sdata["pt01_shapes"].iloc[order]
        reordered = list(domain_sdata["pt01_shapes"].index)

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)

        obs = domain_sdata["pt01_rna"].obs
        assert adjusted_rand_score(obs["domain"], obs["refined_pred"]) == 1
        shapes = domain_sdata["pt01_shapes"]
        assert list(shapes.index) == reordered
        assert list(get_transformation(shapes, get_all=True)) == ["global"]

    def test_shapes_outside_table_ignored_when_table_has_six_rows(self, domain_sdata):
        """Only the spots the table annotates are clustered, also when fewer than seven."""
        rows = np.r_[0:3, 27:30]
        domain_sdata.tables["pt01_rna"] = domain_sdata["pt01_rna"][rows].copy()

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)

        obs = domain_sdata["pt01_rna"].obs
        assert adjusted_rand_score(obs["domain"], obs["pred"]) == 1
        assert adjusted_rand_score(obs["domain"], obs["refined_pred"]) == 1

    def test_instance_key_column_read_when_index_differs(self, domain_sdata):
        """Shapes holding the instance ids in a column, not the index, are matched by it."""
        domain_sdata.shapes["pt01_shapes"] = domain_sdata["pt01_shapes"].reset_index()

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)

        obs = domain_sdata["pt01_rna"].obs
        assert adjusted_rand_score(obs["domain"], obs["pred"]) == 1

    def test_domains_recovered_when_spots_are_polygons(self, domain_sdata):
        """Disc polygons in place of buffered points give the planted domains."""
        shapes = domain_sdata["pt01_shapes"]
        shapes["geometry"] = shapes.buffer(shapes.pop("radius"))

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)

        obs = domain_sdata["pt01_rna"].obs
        assert adjusted_rand_score(obs["domain"], obs["pred"]) == 1

    @pytest.mark.parametrize("spot_pixels", [0.5], indirect=True, ids=["constant-spots"])
    def test_histology_read_under_spots_when_image_placed(self, placed_sdata):
        """An image constant under every spot has no contrast wherever it and the spots lie."""
        sdata, select = placed_sdata

        with pytest.raises(SpaGCNInputError, match="no contrast"):
            tl.spagcn(sdata, sampleid="pt01", n_clusters=2, **select)

    @pytest.mark.parametrize(
        "placed_sdata",
        [(2, Translation, ([100.0, 200.0], ("x", "y")))],
        indirect=True,
        ids=["translated-scale1"],
    )
    def test_domains_recovered_when_image_placed(self, placed_sdata):
        """The placed image and spots give the planted domains, as unplaced ones do."""
        sdata, select = placed_sdata

        tl.spagcn(sdata, sampleid="pt01", n_clusters=2, **select)

        obs = sdata["pt01_rna"].obs
        assert adjusted_rand_score(obs["domain"], obs["pred"]) == 1


class TestRefusals:
    """Each input SpaGCN cannot run on is refused."""

    @pytest.mark.parametrize("broken", ["pt01", "pt02"], ids=["pt01-broken", "pt02-broken"])
    def test_raises_before_any_write_when_spot_covers_no_pixel(self, domain_sdata, broken):
        """A spot too small to cover a pixel center is refused before any table is written."""
        domain_sdata[f"{broken}_shapes"].loc[f"{broken}_cell_4", "radius"] = 0.01

        with pytest.raises(SpaGCNInputError, match="cover no pixel"):
            tl.spagcn(domain_sdata, n_clusters=2)
        assert not any("pred" in table.obs for table in domain_sdata.tables.values())

    @pytest.mark.parametrize("broken", ["pt01", "pt02"], ids=["pt01-broken", "pt02-broken"])
    def test_raises_before_any_write_when_spot_covers_nan(self, domain_sdata, broken):
        """A NaN pixel under a spot is refused before any table is written."""
        pixels = domain_sdata[f"{broken}_image"].to_numpy()
        pixels[:, 0, 0] = np.nan
        config = ImageConfig(shape=(64, 64), image_data=pixels)
        domain_sdata.images[f"{broken}_image"] = create_image(config)

        with pytest.raises(SpaGCNInputError, match="cover non-finite pixels"):
            tl.spagcn(domain_sdata, n_clusters=2)
        assert not any("pred" in table.obs for table in domain_sdata.tables.values())

    @pytest.mark.parametrize("broken", ["pt01", "pt02"], ids=["pt01-broken", "pt02-broken"])
    def test_raises_before_any_write_when_use_rep_holds_nan(self, domain_sdata, broken):
        """A NaN in a spot's ``use_rep`` row is refused before any table is written."""
        domain_sdata[f"{broken}_rna"].obsm["X_pca"][0, 0] = np.nan

        with pytest.raises(SpaGCNInputError, match="is non-finite in"):
            tl.spagcn(domain_sdata, n_clusters=2)
        assert not any("pred" in table.obs for table in domain_sdata.tables.values())

    def test_raises_when_sample_lacks_an_image(self, domain_sdata):
        """A sample without exactly one table, image, and shapes element is refused."""
        del domain_sdata["pt01_image"]

        with pytest.raises(SpaGCNInputError, match="needs exactly one table"):
            tl.spagcn(domain_sdata, sampleid="pt01")

    def test_raises_when_table_selected_with_query(self, domain_sdata):
        """A table selected with a query clause is refused, since SpaGCN needs every row."""
        tables = {"rna": {"where": {"total_counts": [10, 15]}}}

        with pytest.raises(TableAnalysisSelectionError, match="selected with a query"):
            tl.spagcn(domain_sdata, tables=tables)

    def test_raises_when_use_rep_is_not_a_matrix(self, domain_sdata):
        """A ``use_rep`` naming a one-dimensional column is refused."""
        with pytest.raises(SpaGCNInputError, match="needs a 2-D matrix"):
            tl.spagcn(domain_sdata, sampleid="pt01", use_rep="total_counts")

    def test_raises_when_table_instance_missing_from_shapes(self, domain_sdata):
        """A table row whose instance the shapes do not hold is refused."""
        domain_sdata.shapes["pt01_shapes"] = domain_sdata["pt01_shapes"].drop("pt01_cell_4")

        with pytest.raises(SpaGCNInputError, match="does not hold"):
            tl.spagcn(domain_sdata, sampleid="pt01")

    def test_raises_when_shapes_repeat_an_instance(self, domain_sdata):
        """Shapes holding a table instance more than once are refused."""
        shapes = domain_sdata["pt01_shapes"]
        domain_sdata.shapes["pt01_shapes"] = pd.concat([shapes, shapes.iloc[3:4]])

        with pytest.raises(SpaGCNInputError, match="more than once"):
            tl.spagcn(domain_sdata, sampleid="pt01")

    @pytest.mark.parametrize(
        ("amplitudes", "match"),
        [
            ((1.0, 1.0), "SpaGCN reads three"),
            ((0.0, 0.0, 0.0), "no contrast"),
            ((1e-9, 1e-9, 1e-9), "no contrast"),
            ((0.0, 0.0, 0.0, 1.0), "no contrast"),
        ],
        ids=["two-channels", "constant", "rounding-level", "fourth-channel-only"],
    )
    def test_raises_when_image_unreadable(self, domain_sdata, amplitudes, match):
        """An image with under three channels or no contrast in its first three is refused."""
        noise = np.random.default_rng(1).random((len(amplitudes), 64, 64))
        pixels = 0.5 + np.array(amplitudes)[:, None, None] * noise
        config = ImageConfig(shape=(64, 64), n_channels=len(amplitudes), image_data=pixels)
        domain_sdata.images["pt01_image"] = create_image(config)

        with pytest.raises(SpaGCNInputError, match=match):
            tl.spagcn(domain_sdata, sampleid="pt01")
