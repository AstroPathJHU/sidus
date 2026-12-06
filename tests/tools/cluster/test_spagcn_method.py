"""Tests for `sidus.tools.spagcn`."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from spatialdata.models import TableModel
from spatialdata.transformations import (
    Identity,
    Scale,
    Sequence,
    Translation,
    get_transformation,
    set_transformation,
)

from sidus import tools as tl
from sidus.logging.exceptions import SpaGCNInputError, TableAnalysisSelectionError
from sidus.testing import ImageConfig, create_image


class TestDomains:
    """`spagcn` writes each selected sample's planted domains to its table."""

    def test_each_sample_recovers_domains_when_project_table_present(self, domain_sdata):
        """Each sample table gains categorical domains; the project table is left as it is."""
        tables = [domain_sdata["pt01_rna"], domain_sdata["pt02_rna"]]
        merged = ad.concat(tables, index_unique="-")
        merged.uns["sidus_attrs"] = dict(tables[0].uns["sidus_attrs"])
        regions = ["pt01_shapes", "pt02_shapes"]
        merged = TableModel.parse(
            merged, region=regions, region_key="regions", instance_key="cell_id"
        )
        domain_sdata.tables["merged_rna"] = merged

        tl.spagcn(domain_sdata, n_clusters=2)

        planted = np.repeat([0, 1], 15)
        for labels in (table.obs[key] for table in tables for key in ("pred", "refined_pred")):
            assert isinstance(labels.dtype, pd.CategoricalDtype)
            assert len(set(zip(planted, labels, strict=True))) == labels.nunique() == 2
        assert not {"pred", "refined_pred"} & set(domain_sdata["merged_rna"].obs)

    @pytest.mark.parametrize("domain_sdata", [3], indirect=True)
    def test_selected_sample_gets_n_clusters_domains_when_set(self, domain_sdata):
        """With ``sampleid`` only that sample is clustered, into ``n_clusters`` domains.

        Each planted domain holds most of one domain; a spot on the edge of the two-row middle
        domain may take its neighbours' domain.
        """
        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=3)

        labels = domain_sdata["pt01_rna"].obs["pred"]
        majority = pd.crosstab(np.repeat([0, 1, 2], 10), labels.to_numpy()).idxmax(axis=1)
        assert labels.nunique() == majority.nunique() == 3
        assert "pred" not in domain_sdata["pt02_rna"].obs

    @pytest.mark.parametrize("n_clusters", [4, 5, 6])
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

        labels = table.obs["pred"]
        planted = np.repeat([0, 1], 15)
        assert len(set(zip(planted, labels, strict=True))) == labels.nunique() == 2

    def test_labels_identical_when_run_again(self, domain_sdata):
        """A second run gives the same labels whatever the global random state."""
        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)
        obs = domain_sdata["pt01_rna"].obs
        first = obs[["pred", "refined_pred"]].copy()
        torch.rand(100)

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)

        labels = domain_sdata["pt01_rna"].obs["pred"]
        planted = np.repeat([0, 1], 15)
        assert len(set(zip(planted, labels, strict=True))) == labels.nunique() == 2
        pd.testing.assert_frame_equal(obs[["pred", "refined_pred"]], first)


class TestSpotAlignment:
    """Spots are matched to table rows by instance id, and read on the image's own grid."""

    def test_labels_follow_instance_ids_when_shapes_reordered(self, domain_sdata):
        """With shapes rows in another order, spots take their spatial neighbours' domain.

        Table rows 2 and 27 sit midway between the domains in expression, so their own
        neighbourhood decides them. The caller's shapes keep their order and transformations.
        """
        domain_sdata["pt01_rna"].obsm["X_pca"][[2, 27]] = 1.5
        order = np.r_[0:30:2, 1:30:2]
        domain_sdata.shapes["pt01_shapes"] = domain_sdata["pt01_shapes"].iloc[order]

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)

        labels = domain_sdata["pt01_rna"].obs["refined_pred"]
        planted = np.repeat([0, 1], 15)
        assert len(set(zip(planted, labels, strict=True))) == labels.nunique() == 2
        shapes = domain_sdata["pt01_shapes"]
        assert list(shapes.index) == [f"pt01_cell_{i + 1}" for i in order]
        assert list(get_transformation(shapes, get_all=True)) == ["global"]

    @pytest.mark.parametrize(
        "spans", [((0, 10), (20, 30)), ((0, 3), (27, 30))], ids=["twenty-rows", "six-rows"]
    )
    def test_shapes_outside_table_ignored_when_table_is_smaller(self, domain_sdata, spans):
        """Only the spots the table annotates are clustered, also when fewer than seven."""
        rows = np.hstack([np.arange(*span) for span in spans])
        domain_sdata.tables["pt01_rna"] = domain_sdata["pt01_rna"][rows].copy()

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)

        obs = domain_sdata["pt01_rna"].obs
        planted = np.repeat([0, 1], 15)[rows]
        for labels in (obs["pred"], obs["refined_pred"]):
            assert len(set(zip(planted, labels, strict=True))) == labels.nunique() == 2

    def test_instance_key_column_read_when_index_differs(self, domain_sdata):
        """Shapes holding the instance ids in a column, not the index, are matched by it."""
        domain_sdata.shapes["pt01_shapes"] = domain_sdata["pt01_shapes"].reset_index()

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)

        planted = np.repeat([0, 1], 15)
        labels = domain_sdata["pt01_rna"].obs["pred"]
        assert len(set(zip(planted, labels, strict=True))) == labels.nunique() == 2

    def test_polygons_clustered_when_spots_are_polygons(self, domain_sdata):
        """Disc polygons in place of buffered points give the planted domains."""
        shapes = domain_sdata["pt01_shapes"]
        shapes["geometry"] = shapes.buffer(shapes.pop("radius"))

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2)

        planted = np.repeat([0, 1], 15)
        labels = domain_sdata["pt01_rna"].obs["pred"]
        assert len(set(zip(planted, labels, strict=True))) == labels.nunique() == 2

    @pytest.mark.parametrize(
        ("factor", "placement", "args", "select"),
        [
            pytest.param(1, Identity, (), {}, id="plain"),
            pytest.param(1, Translation, ([100.5, 200.25], ("x", "y")), {}, id="translated"),
            pytest.param(
                2, Identity, (), {"images": {"pt01_image": {"scale": "scale1"}}}, id="scale1"
            ),
            pytest.param(
                2,
                Translation,
                ([100.0, 200.0], ("x", "y")),
                {"images": {"pt01_image": {"scale": "scale1"}}},
                id="translated-scale1",
                marks=pytest.mark.xfail(
                    strict=True,
                    reason="ImageHandler resamples a coarser scale under a non-identity "
                    "transformation from the wrong pixels",
                ),
            ),
        ],
    )
    def test_histology_read_under_spots_when_image_placed(
        self, domain_sdata, factor, placement, args, select
    ):
        """An image constant under every spot has no contrast wherever it and the spots lie.

        The image is upsampled by ``factor`` and read at the scale that undoes it.
        """
        shapes = domain_sdata["pt01_shapes"]
        pixels = domain_sdata["pt01_image"].to_numpy()
        pixels[
            :, np.floor(shapes.geometry.y).astype(int), np.floor(shapes.geometry.x).astype(int)
        ] = 0.5
        pixels = pixels.repeat(factor, axis=1).repeat(factor, axis=2)
        config = ImageConfig(shape=pixels.shape[1:], image_data=pixels, multiscale=factor > 1)
        domain_sdata.images["pt01_image"] = create_image(config)
        set_transformation(domain_sdata["pt01_image"], placement(*args), "global")
        scale = Scale([factor, factor], axes=("x", "y"))
        set_transformation(shapes, Sequence([scale, placement(*args)]), "global")

        with pytest.raises(SpaGCNInputError, match="no contrast"):
            tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2, **select)

    @pytest.mark.parametrize(
        ("factor", "placement", "args", "select"),
        [
            pytest.param(1, Translation, ([100.5, 200.25], ("x", "y")), {}, id="translated"),
            pytest.param(
                2, Identity, (), {"images": {"pt01_image": {"scale": "scale1"}}}, id="scale1"
            ),
        ],
    )
    def test_domains_recovered_when_image_placed(
        self, domain_sdata, factor, placement, args, select
    ):
        """A translated image, or a finer one read at its second scale, gives the domains."""
        pixels = domain_sdata["pt01_image"].to_numpy().repeat(factor, 1).repeat(factor, 2)
        config = ImageConfig(shape=pixels.shape[1:], image_data=pixels, multiscale=factor > 1)
        domain_sdata.images["pt01_image"] = create_image(config)
        set_transformation(domain_sdata["pt01_image"], placement(*args), "global")
        scale = Scale([factor, factor], axes=("x", "y"))
        set_transformation(
            domain_sdata["pt01_shapes"], Sequence([scale, placement(*args)]), "global"
        )

        tl.spagcn(domain_sdata, sampleid="pt01", n_clusters=2, **select)

        planted = np.repeat([0, 1], 15)
        labels = domain_sdata["pt01_rna"].obs["pred"]
        assert len(set(zip(planted, labels, strict=True))) == labels.nunique() == 2


class TestRefusals:
    """Each input SpaGCN cannot run on is refused before any column is written."""

    def test_raises_when_sample_lacks_an_image(self, domain_sdata):
        """A sample without exactly one table, image, and shapes element is refused."""
        del domain_sdata["pt01_image"]

        with pytest.raises(SpaGCNInputError, match="needs exactly one table"):
            tl.spagcn(domain_sdata, sampleid="pt01")
        assert "pred" not in domain_sdata["pt01_rna"].obs

    def test_raises_when_table_selected_with_query(self, domain_sdata):
        """A table selected with a query clause is refused, since SpaGCN needs every row."""
        tables = {"rna": {"where": {"total_counts": [10, 15]}}}

        with pytest.raises(TableAnalysisSelectionError, match="selected with a query"):
            tl.spagcn(domain_sdata, tables=tables)
        assert not any("pred" in table.obs for table in domain_sdata.tables.values())

    def test_raises_when_use_rep_is_not_a_matrix(self, domain_sdata):
        """A ``use_rep`` naming a one-dimensional column is refused."""
        with pytest.raises(SpaGCNInputError, match="needs a 2-D matrix"):
            tl.spagcn(domain_sdata, sampleid="pt01", use_rep="total_counts")
        assert "pred" not in domain_sdata["pt01_rna"].obs

    def test_raises_when_table_instance_missing_from_shapes(self, domain_sdata):
        """A table row whose instance the shapes do not hold is refused."""
        domain_sdata.shapes["pt01_shapes"] = domain_sdata["pt01_shapes"].drop("pt01_cell_4")

        with pytest.raises(SpaGCNInputError, match="does not hold"):
            tl.spagcn(domain_sdata, sampleid="pt01")
        assert "pred" not in domain_sdata["pt01_rna"].obs

    def test_raises_when_shapes_repeat_an_instance(self, domain_sdata):
        """Shapes holding a table instance more than once are refused."""
        shapes = domain_sdata["pt01_shapes"]
        domain_sdata.shapes["pt01_shapes"] = pd.concat([shapes, shapes.iloc[3:4]])

        with pytest.raises(SpaGCNInputError, match="more than once"):
            tl.spagcn(domain_sdata, sampleid="pt01")
        assert "pred" not in domain_sdata["pt01_rna"].obs

    def test_raises_when_spot_covers_no_pixel(self, domain_sdata):
        """A spot too small to cover a pixel center is refused."""
        domain_sdata["pt01_shapes"].loc["pt01_cell_4", "radius"] = 0.01

        with pytest.raises(SpaGCNInputError, match="cover no pixel"):
            tl.spagcn(domain_sdata, sampleid="pt01")
        assert "pred" not in domain_sdata["pt01_rna"].obs

    @pytest.mark.parametrize(
        ("n_channels", "amplitude", "match"),
        [(2, 1.0, "SpaGCN reads three"), (3, 0.0, "no contrast"), (3, 1e-9, "no contrast")],
        ids=["two-channels", "constant", "rounding-level"],
    )
    def test_raises_when_image_unreadable(self, domain_sdata, n_channels, amplitude, match):
        """An image with fewer than three channels, or no contrast over the spots, is refused."""
        pixels = 0.5 + amplitude * np.random.default_rng(1).random((n_channels, 64, 64))
        config = ImageConfig(shape=(64, 64), n_channels=n_channels, image_data=pixels)
        domain_sdata.images["pt01_image"] = create_image(config)

        with pytest.raises(SpaGCNInputError, match=match):
            tl.spagcn(domain_sdata, sampleid="pt01")
        assert "pred" not in domain_sdata["pt01_rna"].obs

    def test_raises_when_only_fourth_channel_has_contrast(self, domain_sdata):
        """Only the first three channels are read, so contrast in a fourth is not seen."""
        pixels = np.full((4, 64, 64), 0.5)
        pixels[3] = np.random.default_rng(1).random((64, 64))
        config = ImageConfig(shape=(64, 64), n_channels=4, image_data=pixels)
        domain_sdata.images["pt01_image"] = create_image(config)

        with pytest.raises(SpaGCNInputError, match="no contrast"):
            tl.spagcn(domain_sdata, sampleid="pt01")
