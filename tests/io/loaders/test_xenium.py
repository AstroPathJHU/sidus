"""Tests for loading Xenium Onboard Analysis (XOA) outputs."""

import dask
import numpy as np
import pandas as pd
import pytest
from spatialdata import (
    SpatialData,
    get_dask_backing_files,
    get_element_instances,
    read_zarr,
    transform,
)
from spatialdata.models import get_axes_names
from spatialdata.transformations import Affine, Identity, Scale, get_transformation

from sidus import io
from sidus.logging.exceptions import XOAOutputError
from sidus.testing import Data, refuse_compute
from sidus.testing.test_io import create_xenium_sample


class TestLoadXenium:
    """`io.load_xenium` on an XOA output."""

    def test_returns_empty_sdata_when_every_element_is_off(self, xenium_sample):
        """With every element flag off the load returns an empty SpatialData."""
        flags = {"cells_table": False, "cells_boundaries": False, "morphology_focus": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)

        assert isinstance(sdata, SpatialData)
        assert not list(sdata.gen_elements())


class TestRasters:
    """The rasters `io.load_xenium` returns from an XOA output."""

    @pytest.mark.parametrize(
        ("xenium_sample", "count"),
        [
            ({}, 1),
            ({"focus_channels": 4}, 4),
            ({"analysis_sw_version": "xenium-4.0.0.1", "focus_channels": 4}, 4),
        ],
        indirect=["xenium_sample"],
        ids=["one-file", "four-linked", "four-linked-xoa4"],
    )
    def test_focus_image_holds_stored_levels_per_file_when_flag_on(self, xenium_sample, count):
        """The focus image holds the stored levels of each file's named, stamped channel."""
        flags = {"cells_table": False, "cells_boundaries": False, "raster_store": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)
        image = sdata.images["sampleid_test_sample_image"]
        scale1, scale2 = image["scale1"]["image"], image["scale2"]["image"]
        channels = ["DAPI", "ATP1A1/CD45/E-Cadherin", "18S", "AlphaSMA/Vimentin"]

        assert list(image.children) == ["scale0", "scale1", "scale2"]
        assert [list(level.data_vars) for level in image.children.values()] == [["image"]] * 3
        assert scale1.dims == ("c", "y", "x")
        assert scale1.coords["c"].values.tolist() == channels[:count]
        np.testing.assert_array_equal(scale1.coords["y"].values[:2], [1.0, 3.0])
        np.testing.assert_array_equal(scale1.coords["x"].values[:2], [1.0, 3.0])
        np.testing.assert_array_equal(scale1[:, 40, 40], [13000, 13001, 13002, 13003][:count])
        np.testing.assert_array_equal(scale2[:, 0, 0], [20100, 20101, 20102, 20103][:count])
        assert get_transformation(image, get_all=True) == {"sampleid_test_sample": Identity()}

    @pytest.mark.parametrize(
        ("xenium_sample", "kind", "channels", "values"),
        [
            ({"aligned_images": ("he",)}, "he", ["r", "g", "b"], [80, 81, 82, 110, 111, 112]),
            ({"aligned_images": ("if",)}, "if", ["DAPI", "CD20"], [80, 81, 110, 111]),
        ],
        indirect=["xenium_sample"],
        ids=["rgb", "channel-first"],
    )
    def test_aligned_image_holds_stored_levels_in_sample_when_registered(
        self, xenium_sample, kind, channels, values
    ):
        """A registered image holds its stored levels beside the focus, mapped into both."""
        flags = {"cells_table": False, "cells_boundaries": False, "raster_store": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, aligned_images=True, **flags)
        label = f"sampleid_test_sample_image_{kind}"
        scale1, scale2 = sdata[label]["scale1"]["image"], sdata[label]["scale2"]["image"]
        affine = Affine([[0, 2, -8], [2, 0, -16], [0, 0, 1]], ("y", "x"), ("y", "x"))
        expected = {"sampleid_test_sample": affine, f"sampleid_test_sample_{kind}": Identity()}

        assert list(sdata.images) == ["sampleid_test_sample_image", label]
        assert list(sdata[label].children) == ["scale0", "scale1", "scale2"]
        assert scale1.dims == ("c", "y", "x")
        assert scale1.coords["c"].values.tolist() == channels
        np.testing.assert_array_equal(np.r_[scale1[:, 28, 40], scale2[:, 0, 0]], values)
        assert get_transformation(sdata[label], get_all=True) == expected

    @pytest.mark.parametrize(
        "xenium_sample",
        [pytest.param({"aligned_images": ("he",), "alignment_files": False}, id="he")],
        indirect=True,
    )
    def test_aligned_image_maps_into_own_system_alone_when_unregistered(self, xenium_sample):
        """An image without an alignment file maps by identity into its own system alone."""
        flags = {"cells_table": False, "cells_boundaries": False, "morphology_focus": False}
        aligned = {"aligned_images": True, "raster_store": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, **aligned)
        image = sdata["sampleid_test_sample_image_he"]
        expected = {"sampleid_test_sample_he": Identity()}

        assert get_transformation(image, get_all=True) == expected

    @pytest.mark.parametrize(
        "xenium_sample",
        [pytest.param({"aligned_images": ("ihc",), "aligned_levels": 1}, id="ihc")],
        indirect=True,
    )
    def test_aligned_image_holds_one_level_when_file_stores_one(self, xenium_sample):
        """A single-level aligned image loads with that level alone, no pyramid computed."""
        flags = {"cells_table": False, "cells_boundaries": False, "morphology_focus": False}
        aligned = {"aligned_images": True, "raster_store": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, **aligned)
        image = sdata["sampleid_test_sample_image_ihc"]

        assert list(image.children) == ["scale0"]
        np.testing.assert_array_equal(image["scale0"]["image"][:, 56, 80].values, [30, 31, 32])

    def test_label_image_alone_is_multiscale_of_mask_when_on(self, xenium_sample):
        """A label flag loads its image alone, a five-level integer multiscale of its mask."""
        flags = {"cells_table": False, "cells_boundaries": False, "morphology_focus": False}
        cells = {"cells_labels": True, "raster_store": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, **cells)
        labels = sdata.labels["sampleid_test_sample_cells_labels"]
        scale0 = labels["scale0"]["image"]
        row = [0, 1, 1, 1, 0, 2, 2, 2, 0, 3, 3, 3, 0, 4, 4, 4]

        assert list(sdata.labels) == ["sampleid_test_sample_cells_labels"]
        assert list(labels) == ["scale0", "scale1", "scale2", "scale3", "scale4"]
        assert scale0.dims == ("y", "x")
        assert np.issubdtype(scale0.dtype, np.integer)
        assert scale0.data.chunks == ((200, 200, 112), (300, 300, 168))
        assert get_transformation(labels, get_all=True) == {"sampleid_test_sample": Identity()}
        np.testing.assert_array_equal(scale0[100, ::48], row)

    def test_load_computes_and_writes_nothing_when_raster_store_off(self, xenium_sample):
        """With the store, table, and boundaries off, a load computes and writes nothing."""
        flags = {"cells_table": False, "cells_boundaries": False, "raster_store": False}
        elements = {"cells_labels": True, "nucleus_labels": True, "transcripts": True}
        with dask.config.set(scheduler=refuse_compute):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, **elements)

        assert not (xenium_sample / "spatial_rna" / "spatial_data.zarr").exists()

    def test_first_load_writes_requested_rasters_as_built_when_store_on(self, xenium_sample):
        """A first load writes only its rasters, as built, and returns the store's copies."""
        kwargs = {"chunks": (256, 256), "scale_factors": [2]}
        flags = {"cells_labels": True, "transcripts": True, "labels_models_kwargs": kwargs}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)
        store = xenium_sample / "spatial_rna" / "spatial_data.zarr"
        image = sdata["sampleid_test_sample_image"]
        labels = sdata["sampleid_test_sample_cells_labels"]
        scale1 = image["scale1"]["image"]

        written = [
            "images/sampleid_test_sample_image",
            "labels/sampleid_test_sample_cells_labels",
        ]
        assert read_zarr(store).elements_paths_on_disk() == written
        assert get_dask_backing_files(image) == [str(store / written[0])]
        assert get_dask_backing_files(labels) == [str(store / written[1])]
        np.testing.assert_array_equal(scale1[0, 40:42, 40:42].values, [[13000, 13000]] * 2)
        assert list(labels) == ["scale0", "scale1"]
        assert labels["scale0"]["image"].data.chunks == ((256, 256), (256, 256, 256))

    def test_later_load_takes_requested_rasters_from_store_when_it_exists(self, xenium_sample):
        """A later load returns only its rasters from the store, computing those it lacks."""
        flags = {"cells_table": False, "cells_boundaries": False}
        both = {"cells_labels": True, "nucleus_labels": True}
        io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, cells_labels=True)
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, nucleus_labels=True)
        with dask.config.set(scheduler=refuse_compute):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, **both)
        store = xenium_sample / "spatial_rna" / "spatial_data.zarr"
        image = sdata["sampleid_test_sample_image"]
        labels = sdata["sampleid_test_sample_nucleus_labels"]

        written = [
            "images/sampleid_test_sample_image",
            "labels/sampleid_test_sample_cells_labels",
            "labels/sampleid_test_sample_nucleus_labels",
        ]
        assert read_zarr(store).elements_paths_on_disk() == written
        assert list(sdata.images) == ["sampleid_test_sample_image"]
        assert list(sdata.labels) == ["sampleid_test_sample_nucleus_labels"]
        assert get_dask_backing_files(image) == [str(store / written[0])]
        assert get_dask_backing_files(labels) == [str(store / written[2])]
        np.testing.assert_array_equal(labels["scale0"]["image"][100, 96:192:48], [1, 0])

    @pytest.mark.parametrize(
        "xenium_sample", [{"aligned_images": ("he",)}], indirect=True, ids=["he"]
    )
    def test_stored_aligned_image_takes_alignment_when_file_changes(self, xenium_sample):
        """A stored image keeps its pixels and takes a changed alignment, as the store does."""
        flags = {"cells_table": False, "cells_boundaries": False, "morphology_focus": False}
        io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, aligned_images=True)
        spatial_rna = xenium_sample / "spatial_rna"
        (spatial_rna / "dataset_he_imagealignment.csv").write_text("1,0,5\n0,1,7\n0,0,1\n")
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, aligned_images=True)
        image = sdata["sampleid_test_sample_image_he"]
        store = spatial_rna / "spatial_data.zarr"
        written = store / "images" / "sampleid_test_sample_image_he"
        stored = read_zarr(store)["sampleid_test_sample_image_he"]
        xy, matrix = ("x", "y"), [[1, 0, 5], [0, 1, 7], [0, 0, 1]]
        affine = Affine([[1, 0, 7], [0, 1, 5], [0, 0, 1]], ("y", "x"), ("y", "x"))
        expected = {"sampleid_test_sample": affine, "sampleid_test_sample_he": Identity()}
        stored_affine = get_transformation(stored, "sampleid_test_sample")

        assert get_dask_backing_files(image) == [str(written)]
        assert image["scale1"]["image"].coords["c"].values.tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(image["scale1"]["image"][:, 28, 40].values, [80, 81, 82])
        assert get_transformation(image, get_all=True) == expected
        assert set(get_transformation(stored, get_all=True)) == set(expected)
        np.testing.assert_array_equal(stored_affine.to_affine_matrix(xy, xy), matrix)


class TestShapes:
    """The cell and nucleus boundaries load as shapes elements."""

    def test_boundaries_index_by_id_and_label_in_pixels_when_on(self, xenium_sample):
        """Cells index by string cell id, nuclei by integer label beside it, both in pixels."""
        flags = {"cells_table": False, "morphology_focus": False, "nucleus_boundaries": True}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)
        cells = sdata["sampleid_test_sample_cells_boundaries"]
        nuclei = sdata["sampleid_test_sample_nucleus_boundaries"]
        systems = [list(get_transformation(frame, get_all=True)) for frame in (cells, nuclei)]
        sample = "sampleid_test_sample"
        pixels = [transform(frame, to_coordinate_system=sample) for frame in (cells, nuclei)]
        bounds = [frame.geometry.iloc[0].bounds for frame in pixels]
        cell_ids = ["aaaaaaab-1", "aaaaaaac-1", "aaaaaaad-1", "aaaaaaae-1"]
        cell_ids += ["aaaaaaaf-1", "aaaaaaag-1", "aaaaaaah-1", "aaaaaaai-1"]

        assert list(cells.index) == cell_ids
        assert cells.index.name == "cell_id"
        assert pd.api.types.is_string_dtype(cells.index)
        assert list(nuclei.index) == [1, 2, 3, 4, 5, 6, 7, 8]
        assert nuclei.index.name == "label_index"
        assert pd.api.types.is_integer_dtype(nuclei.index)
        assert list(nuclei["cell_id"]) == cell_ids
        assert systems == [[sample], [sample]]
        np.testing.assert_allclose(bounds, [[32, 32, 160, 224], [80, 80, 112, 176]], atol=1e-4)

    @pytest.mark.parametrize(
        "xenium_sample", [{"multinucleate": True}], indirect=True, ids=["multinucleate"]
    )
    def test_row_per_nucleus_when_cell_has_two(self, xenium_sample):
        """A multinucleate cell has one row per nucleus."""
        flags = {"cells_table": False, "morphology_focus": False, "nucleus_boundaries": True}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)
        nuclei = sdata["sampleid_test_sample_nucleus_boundaries"]

        assert list(nuclei.index[nuclei["cell_id"] == "aaaaaaab-1"]) == [1, 2]
        assert len(nuclei) == 9


class TestTranscripts:
    """The transcripts points element."""

    def test_hold_file_rows_and_columns_in_sample_when_transcripts_on(self, xenium_sample):
        """The transcripts hold the file's rows and columns, keyed, 3D, in sample pixels."""
        flags = {"cells_table": False, "cells_boundaries": False, "morphology_focus": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, transcripts=True)
        points = sdata.points["sampleid_test_sample_transcripts"]
        computed = points.compute()
        scale = Scale([1 / 0.2125, 1 / 0.2125], axes=("x", "y"))
        keys = {"feature_key": "feature_name", "instance_key": "cell_id"}
        rest = ["transcript_id", "overlaps_nucleus", "qv", "fov_name", "nucleus_distance"]
        rest += ["codeword_index", "codeword_category", "is_gene"]
        features = ["Actb", "Cd3e", "Epcam", "Krt20", "NegControlCodeword_0500"]
        features += ["NegControlProbe_00042", "Ptprc", "UnassignedCodeword_0007", "Vim"]

        assert points.attrs["spatialdata_attrs"] == keys
        assert get_transformation(points, get_all=True) == {"sampleid_test_sample": scale}
        assert get_axes_names(points) == ("x", "y", "z")
        assert list(points.columns) == ["x", "y", "z", "feature_name", "cell_id", *rest]
        assert points.npartitions == 1
        assert points["feature_name"].cat.known
        assert list(computed["feature_name"].cat.categories) == features
        assert set(computed["feature_name"]) == set(features)
        assert isinstance(computed["cell_id"].dtype, pd.StringDtype)
        assert (computed["cell_id"] == "UNASSIGNED").sum() == 3
        assert len(computed) == 35


class TestTable:
    """The cells table built from any of the feature matrix, the cell summary, and the zarr."""

    def test_holds_rna_table_of_each_cell_when_loaded_by_default(self, xenium_sample):
        """The default load holds the rna table and attrs of each cell's counts and summary."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample)
        table = sdata.tables["sampleid_test_sample_rna"]
        sidus_attrs = {
            "datatype_key": "rna",
            "modality_key": "xenium",
            "merged_key": "merged_rna",
            "sampleid_key": "sampleid",
        }
        sdata_attrs = {
            "region": "sampleid_test_sample_cells_boundaries",
            "region_key": "region",
            "instance_key": "cell_id",
        }
        counts = [[0, 2, 4, 1, 3, 0], [1, 3, 0, 2, 4, 1]]
        columns = ["cell_id", "transcript_counts", "control_probe_counts"]
        columns += ["genomic_control_counts", "control_codeword_counts"]
        columns += ["unassigned_codeword_counts", "deprecated_codeword_counts", "total_counts"]
        columns += ["cell_area", "nucleus_area", "nucleus_count", "segmentation_method"]
        columns += ["z_level", "cells_labels", "region", "sampleid"]
        dtypes = ["str", *["int64"] * 7, "float64", "float64", "int64", "category", "float64"]
        dtypes += ["int64", "category", "category"]
        cell_ids = ["aaaaaaab-1", "aaaaaaac-1", "aaaaaaad-1", "aaaaaaae-1"]
        cell_ids += ["aaaaaaaf-1", "aaaaaaag-1", "aaaaaaah-1", "aaaaaaai-1"]
        x = [20.4, 61.2, 102.0, 142.8, 20.4, 61.2, 102.0, 142.8]
        y = [27.2, 27.2, 27.2, 27.2, 81.6, 81.6, 81.6, 81.6]

        assert list(sdata.tables) == ["sampleid_test_sample_rna"]
        assert table.uns["sidus_attrs"] == sidus_attrs
        assert table.uns["spatialdata_attrs"] == sdata_attrs
        assert set(table.uns) == {"sidus_attrs", "spatialdata_attrs"}
        assert table.shape == (8, 6)
        assert list(table.var_names) == ["Vim", "Epcam", "Actb", "Ptprc", "Cd3e", "Krt20"]
        assert list(table.var.columns) == ["gene_ids", "feature_types", "genome"]
        np.testing.assert_array_equal(table.X[:2].toarray(), counts)
        assert list(table.obs.columns) == columns
        assert list(table.obs.dtypes.astype(str)) == dtypes
        assert list(table.obs_names) == list(table.obs["cell_id"]) == cell_ids
        assert list(table.obs["z_level"]) == [4.0] * 8
        assert list(table.obs["cells_labels"]) == [1, 2, 3, 4, 5, 6, 7, 8]
        np.testing.assert_allclose(table.obsm["spatial"].T, [x, y])

    @pytest.mark.parametrize(
        ("xenium_sample", "zarr", "n_vars", "no_x"),
        [
            ({"cells_table": False}, ["z_level", "cells_labels"], 0, True),
            ({"cells_segmentation": False}, [], 6, False),
        ],
        indirect=["xenium_sample"],
        ids=["summary-and-zarr", "matrix-and-summary"],
    )
    def test_joins_files_unannotated_when_one_absent(self, xenium_sample, zarr, n_vars, no_x):
        """Obs joins the summary's columns then the zarr's by cell id and annotates nothing."""
        flags = {"cells_boundaries": False, "morphology_focus": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)
        table = sdata.tables["sampleid_test_sample_rna"]
        summary = ["cell_id", "transcript_counts", "control_probe_counts"]
        summary += ["genomic_control_counts", "control_codeword_counts"]
        summary += ["unassigned_codeword_counts", "deprecated_codeword_counts", "total_counts"]
        summary += ["cell_area", "nucleus_area", "nucleus_count", "segmentation_method"]
        cell_ids = ["aaaaaaab-1", "aaaaaaac-1", "aaaaaaad-1", "aaaaaaae-1"]
        cell_ids += ["aaaaaaaf-1", "aaaaaaag-1", "aaaaaaah-1", "aaaaaaai-1"]

        assert list(table.obs.columns) == [*summary, *zarr, "sampleid"]
        assert list(table.obsm) == ["spatial"]
        assert table.shape == (8, n_vars)
        assert (table.X is None) is no_x
        assert list(table.obs_names) == list(table.obs["cell_id"]) == cell_ids
        assert "spatialdata_attrs" not in table.uns

    @pytest.mark.parametrize(
        "xenium_sample", [{"cells_summary": False}], indirect=True, ids=["with-matrix"]
    )
    def test_takes_sizes_from_zarr_when_summary_omitted(self, xenium_sample):
        """Without the cell summary, the zarr names the cells and gives sizes and centroids."""
        flags = {"cells_boundaries": False, "morphology_focus": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)
        table = sdata.tables["sampleid_test_sample_rna"]
        columns = ["cell_id", "cell_area", "nucleus_area", "nucleus_count", "z_level"]
        columns += ["cells_labels", "sampleid"]
        dtypes = {"cell_area": "float64", "nucleus_area": "float64", "nucleus_count": "int64"}
        cell_ids = ["aaaaaaab-1", "aaaaaaac-1", "aaaaaaad-1", "aaaaaaae-1"]
        cell_ids += ["aaaaaaaf-1", "aaaaaaag-1", "aaaaaaah-1", "aaaaaaai-1"]
        x = [20.4, 61.2, 102.0, 142.8, 20.4, 61.2, 102.0, 142.8]
        y = [27.2, 27.2, 27.2, 27.2, 81.6, 81.6, 81.6, 81.6]

        assert list(table.obs.columns) == columns
        assert table.obs[list(dtypes)].dtypes.astype(str).to_dict() == dtypes
        np.testing.assert_allclose(table.obs["cell_area"], [1109.76] * 8)
        np.testing.assert_allclose(table.obs["nucleus_area"], [138.72] * 8)
        assert list(table.obs["nucleus_count"]) == [1] * 8
        np.testing.assert_allclose(table.obsm["spatial"].T, [x, y])
        assert table.shape == (8, 6)
        assert table.X is not None
        assert list(table.obs_names) == list(table.obs["cell_id"]) == cell_ids

    @pytest.mark.parametrize(
        "xenium_sample",
        [pytest.param({"cells_summary": False, "cells_segmentation": False}, id="matrix")],
        indirect=True,
    )
    def test_holds_cell_ids_alone_when_feature_matrix_alone_written(self, xenium_sample):
        """From the feature matrix alone, obs holds the cell ids and obsm holds nothing."""
        flags = {"cells_boundaries": False, "morphology_focus": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)
        table = sdata.tables["sampleid_test_sample_rna"]

        assert list(table.obs.columns) == ["cell_id", "sampleid"]
        assert not table.obsm
        assert table.shape == (8, 6)

    @pytest.mark.parametrize(
        "xenium_sample", [{"protein": True}], indirect=True, ids=["protein"]
    )
    def test_keeps_genes_alone_when_gex_only_and_every_feature_otherwise(self, xenium_sample):
        """``gex_only`` keeps the genes alone, else every feature loads, proteins unscaled."""
        flags = {"cells_boundaries": False, "morphology_focus": False}
        gex = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, gex_only=True)
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags, gex_only=False)
        table = sdata.tables["sampleid_test_sample_rna"]
        genes = ["Vim", "Epcam", "Actb", "Ptprc", "Cd3e", "Krt20"]
        features = [*genes, "UnassignedCodeword_0007", "NegControlProbe_00042"]
        features += ["NegControlCodeword_0500", "CD45", "PanCK"]
        first_cell = [0, 2, 4, 1, 3, 0, 2, 4, 1, 0.5, 1.5]
        cd45 = [0.5, 1.5, 2.5, 3.5, 0.5, 1.5, 2.5, 3.5]
        panck = [1.5, 2.5, 3.5, 0.5, 1.5, 2.5, 3.5, 0.5]

        assert list(gex.tables["sampleid_test_sample_rna"].var_names) == genes
        assert list(table.var_names) == features
        np.testing.assert_array_equal(table.X[0].toarray(), [first_cell])
        np.testing.assert_array_equal(table[:, ["CD45", "PanCK"]].X.toarray().T, [cd45, panck])

    @pytest.mark.parametrize(
        ("boundaries", "region", "key", "dtype"),
        [
            (True, "sampleid_test_sample_cells_boundaries", "cell_id", "str"),
            (False, "sampleid_test_sample_cells_labels", "cells_labels", "int64"),
        ],
        ids=["cells-boundaries", "cells-labels"],
    )
    def test_annotates_boundaries_when_loaded_and_labels_otherwise(
        self, xenium_sample, boundaries, region, key, dtype
    ):
        """The table annotates the cell boundaries, else the cells label image, by its key."""
        flags = {"cells_boundaries": boundaries, "cells_labels": True}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)
        table = sdata.tables["sampleid_test_sample_rna"]
        attrs = {"region": region, "region_key": "region", "instance_key": key}

        assert table.uns["spatialdata_attrs"] == attrs
        assert list(table.obs["region"].cat.categories) == [region]
        assert str(table.obs[key].dtype) == dtype
        assert list(get_element_instances(sdata[region])) == list(table.obs[key])

    @pytest.mark.parametrize(
        "xenium_sample", [{"cells_segmentation": False}], indirect=True, ids=["zarr-less"]
    )
    def test_is_unannotated_when_table_lacks_cells_labels(self, xenium_sample, tmp_path):
        """A loaded cells label image is no target for a table built without the zarr."""
        sample = create_xenium_sample(tmp_path, "labelled")
        flags = {"cells_boundaries": False, "morphology_focus": False, "raster_store": False}
        sources = {"cells_table": xenium_sample / "spatial_rna", "cells_labels": True}
        sdata = io.load_xenium(Data.SAMPLEID, sample, **flags, **sources)
        table = sdata.tables["sampleid_test_sample_rna"]

        assert list(sdata.labels) == ["sampleid_test_sample_cells_labels"]
        assert "spatialdata_attrs" not in table.uns
        assert "region" not in table.obs
        assert "cells_labels" not in table.obs

    def test_raises_when_cell_ids_disagree_across_files(self, xenium_sample):
        """A cell summary listing the cells in another order is refused."""
        summary = xenium_sample / "spatial_rna" / "cells.parquet"
        frame = pd.read_parquet(summary)
        frame["cell_id"] = frame["cell_id"].iloc[::-1].to_numpy()
        frame.to_parquet(summary)

        with pytest.raises(XOAOutputError, match="disagree on their cell ids"):
            io.load_xenium(Data.SAMPLEID, xenium_sample)
