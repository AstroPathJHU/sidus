"""Tests for loading Xenium Onboard Analysis (XOA) outputs."""

import dask
import numpy as np
import pandas as pd
import pytest
import tifffile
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
from sidus.logging.exceptions import AlignedImageError, XOAOutputError
from sidus.testing import Data, refuse_compute
from sidus.testing.test_io import create_xenium_sample
from sidus.utils.sdata_utils import lookup_element

ELEMENTS_OFF = {"cells_table": False, "cells_boundaries": False, "morphology_focus": False}
UNSTORED_FOCUS = {**ELEMENTS_OFF, "morphology_focus": True, "raster_store": False}
STORED_FOCUS = {**ELEMENTS_OFF, "morphology_focus": True}
TABLE_ONLY = {"cells_boundaries": False, "morphology_focus": False}


class TestLoadXenium:
    """`io.load_xenium` on an XOA output."""

    def test_returns_empty_sdata_when_every_element_is_off(self, xenium_sample):
        """With every element flag off the load returns an empty SpatialData."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)

        assert isinstance(sdata, SpatialData)
        assert not list(sdata.gen_elements())


class TestRasters:
    """The rasters `io.load_xenium` returns from an XOA output."""

    @pytest.mark.parametrize(
        "xenium_sample",
        [{}, {"analysis_sw_version": "xenium-4.0.0.1"}],
        indirect=True,
        ids=["xoa3", "xoa4"],
    )
    def test_focus_image_holds_stored_levels_when_flag_on(self, xenium_sample):
        """The focus image holds the file's stored levels as the image model shapes them."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **UNSTORED_FOCUS)
        image = sdata.images["sampleid_test_sample_image"]
        scale1, scale2 = image["scale1"]["image"], image["scale2"]["image"]

        assert list(image.children) == ["scale0", "scale1", "scale2"]
        assert [list(level.data_vars) for level in image.children.values()] == [["image"]] * 3
        assert scale1.dims == ("c", "y", "x")
        assert scale1.coords["c"].values.tolist() == ["DAPI"]
        np.testing.assert_array_equal(scale1.coords["y"].values[:2], [1.0, 3.0])
        np.testing.assert_array_equal(scale1.coords["x"].values[:2], [1.0, 3.0])
        np.testing.assert_array_equal(scale1[0, 40:42, 40:42].values, [[13000, 13000]] * 2)
        np.testing.assert_array_equal(scale2[0, :2, :2].values, [[20100, 20100]] * 2)
        assert get_transformation(image, get_all=True) == {"sampleid_test_sample": Identity()}

    @pytest.mark.parametrize(
        "xenium_sample",
        [
            {"focus_channels": 4},
            {"analysis_sw_version": "xenium-4.0.0.1", "focus_channels": 4},
        ],
        indirect=True,
        ids=["xoa3", "xoa4"],
    )
    def test_focus_image_holds_one_channel_per_file_when_four_linked(self, xenium_sample):
        """Four linked focus files load as one image of their named, stamped channels."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **UNSTORED_FOCUS)
        image = sdata.images["sampleid_test_sample_image"]
        scale1, scale2 = image["scale1"]["image"], image["scale2"]["image"]
        channels = ["DAPI", "ATP1A1/CD45/E-Cadherin", "18S", "AlphaSMA/Vimentin"]

        assert list(image.children) == ["scale0", "scale1", "scale2"]
        assert [list(level.data_vars) for level in image.children.values()] == [["image"]] * 3
        assert scale1.dims == ("c", "y", "x")
        assert scale1.coords["c"].values.tolist() == channels
        np.testing.assert_array_equal(scale1.coords["y"].values[:2], [1.0, 3.0])
        np.testing.assert_array_equal(scale1.coords["x"].values[:2], [1.0, 3.0])
        np.testing.assert_array_equal(scale1[:, 40, 40].values, [13000, 13001, 13002, 13003])
        np.testing.assert_array_equal(scale2[:, 0, 0].values, [20100, 20101, 20102, 20103])

    @pytest.mark.parametrize(
        ("flags", "expected"),
        [
            ({"cells_labels": True}, ["sampleid_test_sample_cells_labels"]),
            ({"nucleus_labels": True}, ["sampleid_test_sample_nucleus_labels"]),
        ],
        ids=["cells", "nucleus"],
    )
    def test_holds_label_image_when_flag_on_and_omits_it_otherwise(
        self, xenium_sample, flags, expected
    ):
        """A label image is loaded under its element label only when its flag is on."""
        sdata = io.load_xenium(
            Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, raster_store=False, **flags
        )

        assert list(sdata.labels) == expected

    @pytest.mark.parametrize(
        ("flag", "row"),
        [
            ("cells_labels", [0, 1, 1, 1, 0, 2, 2, 2, 0, 3, 3, 3, 0, 4, 4, 4]),
            ("nucleus_labels", [0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0]),
        ],
        ids=["cells", "nucleus"],
    )
    def test_label_image_is_multiscale_of_its_mask_when_loaded(self, xenium_sample, flag, row):
        """A label image is a five-level integer multiscale of its mask, in the mask's chunks."""
        sdata = io.load_xenium(
            Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, raster_store=False, **{flag: True}
        )
        (labels,) = sdata.labels.values()
        scale0 = labels["scale0"]["image"]

        assert list(labels) == ["scale0", "scale1", "scale2", "scale3", "scale4"]
        assert scale0.dims == ("y", "x")
        assert np.issubdtype(scale0.dtype, np.integer)
        assert scale0.data.chunks == ((200, 200, 112), (300, 300, 168))
        assert get_transformation(labels, get_all=True) == {"sampleid_test_sample": Identity()}
        np.testing.assert_array_equal(scale0[100, ::48], row)

    def test_load_computes_and_writes_nothing_when_raster_store_off(self, xenium_sample):
        """With the raster store, table, and boundaries off, a load computes and writes nothing."""
        flags = {"cells_labels": True, "nucleus_labels": True, "transcripts": True}
        with dask.config.set(scheduler=refuse_compute):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **UNSTORED_FOCUS, **flags)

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

    def test_later_load_returns_requested_rasters_when_store_exists(self, xenium_sample):
        """A later load returns only its rasters from the store, adding one the store lacks."""
        io.load_xenium(Data.SAMPLEID, xenium_sample, **STORED_FOCUS, cells_labels=True)
        sdata = io.load_xenium(
            Data.SAMPLEID, xenium_sample, **STORED_FOCUS, nucleus_labels=True
        )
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

    def test_load_computes_nothing_when_store_holds_its_rasters(self, xenium_sample):
        """A load whose rasters the store already holds computes nothing."""
        flags = {"cells_labels": True, "nucleus_labels": True}
        io.load_xenium(Data.SAMPLEID, xenium_sample, **STORED_FOCUS, **flags)
        with dask.config.set(scheduler=refuse_compute):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **STORED_FOCUS, **flags)

    @pytest.mark.parametrize("xenium_sample", [{"aligned_images": ("he",)}], indirect=True)
    def test_aligned_image_maps_into_sample_first_when_registered(self, xenium_sample):
        """A registered image maps first into the sample by its alignment, then its own."""
        sdata = io.load_xenium(
            Data.SAMPLEID, xenium_sample, **UNSTORED_FOCUS, aligned_images=True
        )
        image = sdata["sampleid_test_sample_image_he"]
        images = ["sampleid_test_sample_image", "sampleid_test_sample_image_he"]
        affine = Affine([[0, 2, -16], [2, 0, -8], [0, 0, 1]], ("x", "y"), ("x", "y"))
        expected = {"sampleid_test_sample": affine, "sampleid_test_sample_he": Identity()}

        assert list(sdata.images) == images
        assert lookup_element(sdata.images, label="image") == ["sampleid_test_sample_image"]
        assert list(get_transformation(image, get_all=True).items()) == list(expected.items())
        np.testing.assert_array_equal(image["scale1"]["image"][:, 28, 40].values, [80, 81, 82])

    @pytest.mark.parametrize(
        ("xenium_sample", "channels", "scale1", "scale2"),
        [
            ({"aligned_images": ("he",)}, ["r", "g", "b"], [80, 81, 82], [110, 111, 112]),
            ({"aligned_images": ("if",)}, ["DAPI", "CD20"], [80, 81], [110, 111]),
        ],
        indirect=["xenium_sample"],
        ids=["rgb", "channel-first"],
    )
    def test_aligned_image_holds_stored_levels_and_file_channels(
        self, xenium_sample, channels, scale1, scale2
    ):
        """An aligned image holds its stored levels; RGB channels are r, g, b, others named."""
        flags = {"aligned_images": True, "raster_store": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, **flags)
        (image,) = sdata.images.values()

        assert list(image.children) == ["scale0", "scale1", "scale2"]
        assert image["scale1"]["image"].dims == ("c", "y", "x")
        assert image["scale1"]["image"].coords["c"].values.tolist() == channels
        np.testing.assert_array_equal(image["scale1"]["image"][:, 28, 40].values, scale1)
        np.testing.assert_array_equal(image["scale2"]["image"][:, 0, 0].values, scale2)

    @pytest.mark.parametrize(
        "xenium_sample", [{"aligned_images": ("he",), "alignment_files": False}], indirect=True
    )
    def test_aligned_image_maps_into_own_system_alone_when_unregistered(self, xenium_sample):
        """An image without an alignment file maps by identity into its own system alone."""
        flags = {"aligned_images": True, "raster_store": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, **flags)
        image = sdata["sampleid_test_sample_image_he"]
        expected = {"sampleid_test_sample_he": Identity()}

        assert get_transformation(image, get_all=True) == expected
        np.testing.assert_array_equal(image["scale1"]["image"][:, 28, 40].values, [80, 81, 82])

    @pytest.mark.parametrize(
        "xenium_sample", [{"aligned_images": ("ihc",), "aligned_levels": 1}], indirect=True
    )
    def test_aligned_image_holds_one_level_when_file_stores_one(self, xenium_sample):
        """A single-level aligned image loads with that level alone, no pyramid computed."""
        flags = {"aligned_images": True, "raster_store": False}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, **flags)
        image = sdata["sampleid_test_sample_image_ihc"]

        assert list(image.children) == ["scale0"]
        np.testing.assert_array_equal(image["scale0"]["image"][:, 56, 80].values, [30, 31, 32])

    @pytest.mark.parametrize("xenium_sample", [{"aligned_images": ("he",)}], indirect=True)
    def test_stored_aligned_image_takes_alignment_when_file_changes(self, xenium_sample):
        """A stored image keeps its pixels and takes a changed alignment, as the store does."""
        flags = {**ELEMENTS_OFF, "aligned_images": True}
        io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)
        spatial_rna = xenium_sample / "spatial_rna"
        (spatial_rna / "dataset_he_imagealignment.csv").write_text("1,0,5\n0,1,7\n0,0,1\n")
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)
        image = sdata["sampleid_test_sample_image_he"]
        store = spatial_rna / "spatial_data.zarr"
        written = store / "images" / "sampleid_test_sample_image_he"
        stored = read_zarr(store)["sampleid_test_sample_image_he"]
        xy, matrix = ("x", "y"), [[1, 0, 5], [0, 1, 7], [0, 0, 1]]
        affine = Affine(matrix, xy, xy)
        expected = {"sampleid_test_sample": affine, "sampleid_test_sample_he": Identity()}
        stored_affine = get_transformation(stored, "sampleid_test_sample")

        assert get_dask_backing_files(image) == [str(written)]
        assert image["scale1"]["image"].coords["c"].values.tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(image["scale1"]["image"][:, 28, 40].values, [80, 81, 82])
        assert get_transformation(image, get_all=True) == expected
        assert list(get_transformation(stored, get_all=True)) == list(expected)
        np.testing.assert_array_equal(stored_affine.to_affine_matrix(xy, xy), matrix)

    @pytest.mark.parametrize("xenium_sample", [{"aligned_images": ("he",)}], indirect=True)
    @pytest.mark.parametrize(
        "matrix",
        ["1,0,x\n0,1,0\n0,0,1", "1,0,0\n0,1,0", "1,0,0\n0,1,0\n0,1,1", "1,2,0\n2,4,0\n0,0,1"],
        ids=["not-numeric", "two-rows", "last-row", "singular"],
    )
    def test_raises_when_alignment_matrix_malformed(self, xenium_sample, matrix):
        """An alignment file holding no invertible 3 by 3 affine matrix is refused at read."""
        (xenium_sample / "spatial_rna" / "dataset_he_imagealignment.csv").write_text(matrix)
        with pytest.raises(AlignedImageError, match="does not hold an affine matrix"):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, aligned_images=True)

    def test_raises_when_aligned_image_axes_unsupported(self, xenium_sample):
        """An aligned image neither interleaved RGB nor channel-first is refused at read."""
        image = xenium_sample / "spatial_rna" / "dataset_ihc_image.ome.tif"
        tifffile.imwrite(image, np.zeros((2, 8, 8), np.uint8), metadata={"axes": "ZYX"})
        with pytest.raises(AlignedImageError, match="neither interleaved RGB"):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, aligned_images=True)


class TestShapes:
    """The cell and nucleus boundaries load as shapes elements."""

    def test_boundaries_index_cells_by_id_and_nuclei_by_label_when_on(self, xenium_sample):
        """Cells are indexed by string cell id; nuclei by integer label id, beside a cell id."""
        sdata = io.load_xenium(
            Data.SAMPLEID,
            xenium_sample,
            cells_table=False,
            morphology_focus=False,
            nucleus_boundaries=True,
        )
        cells = sdata["sampleid_test_sample_cells_boundaries"]
        nuclei = sdata["sampleid_test_sample_nucleus_boundaries"]

        cell_ids = [
            "aaaaaaab-1",
            "aaaaaaac-1",
            "aaaaaaad-1",
            "aaaaaaae-1",
            "aaaaaaaf-1",
            "aaaaaaag-1",
            "aaaaaaah-1",
            "aaaaaaai-1",
        ]
        assert list(cells.index) == cell_ids
        assert cells.index.name == "cell_id"
        assert pd.api.types.is_string_dtype(cells.index)
        assert list(nuclei.index) == [1, 2, 3, 4, 5, 6, 7, 8]
        assert nuclei.index.name == "label_index"
        assert pd.api.types.is_integer_dtype(nuclei.index)
        assert list(nuclei["cell_id"]) == cell_ids

    @pytest.mark.parametrize(
        ("xenium_sample", "cell_id", "labels", "rows"),
        [
            ({"multinucleate": True}, "aaaaaaab-1", [1, 2], 9),
            ({"nucleus_free": True}, "aaaaaaac-1", [], 7),
        ],
        indirect=["xenium_sample"],
        ids=["multinucleate", "nucleus-free"],
    )
    def test_one_row_per_nucleus_when_cell_has_two_or_none(
        self, xenium_sample, cell_id, labels, rows
    ):
        """A multinucleate cell has one row per nucleus, and a nucleus-free cell has none."""
        sdata = io.load_xenium(
            Data.SAMPLEID,
            xenium_sample,
            cells_table=False,
            morphology_focus=False,
            nucleus_boundaries=True,
        )
        nuclei = sdata["sampleid_test_sample_nucleus_boundaries"]

        assert list(nuclei.index[nuclei["cell_id"] == cell_id]) == labels
        assert len(nuclei) == rows

    @pytest.mark.parametrize(
        ("element", "bounds"),
        [("cells_boundaries", [32, 32, 160, 224]), ("nucleus_boundaries", [80, 80, 112, 176])],
        ids=["cells", "nucleus"],
    )
    def test_boundaries_load_alone_in_sample_pixels_when_flag_on(
        self, xenium_sample, element, bounds
    ):
        """One boundary flag loads only its element, scaled from microns into sample pixels."""
        flags = {"cells_boundaries": False, element: True}
        sdata = io.load_xenium(
            Data.SAMPLEID, xenium_sample, cells_table=False, morphology_focus=False, **flags
        )
        shapes = sdata[f"sampleid_test_sample_{element}"]
        pixels = transform(shapes, to_coordinate_system="sampleid_test_sample")

        assert list(sdata.shapes) == [f"sampleid_test_sample_{element}"]
        assert list(get_transformation(shapes, get_all=True)) == ["sampleid_test_sample"]
        np.testing.assert_allclose(pixels.geometry.iloc[0].bounds, bounds, atol=1e-4)


class TestTranscripts:
    """The transcripts points element."""

    def test_names_keys_and_maps_into_sample_when_loaded(self, xenium_sample):
        """The transcripts name their feature and instance keys and map into the sample alone."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, transcripts=True)

        points = sdata.points[f"sampleid_{Data.SAMPLEID}_transcripts"]
        scale = Scale([1 / 0.2125, 1 / 0.2125], axes=("x", "y"))
        keys = {"feature_key": "feature_name", "instance_key": "cell_id"}
        assert points.attrs["spatialdata_attrs"] == keys
        assert get_transformation(points, get_all=True) == {f"sampleid_{Data.SAMPLEID}": scale}

    def test_is_3d_with_every_column_in_order_when_loaded(self, xenium_sample):
        """The transcripts are 3D and hold every file column, keys first, in one partition."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, transcripts=True)

        points = sdata.points[f"sampleid_{Data.SAMPLEID}_transcripts"]
        rest = ["transcript_id", "overlaps_nucleus", "qv", "fov_name", "nucleus_distance"]
        rest += ["codeword_index", "codeword_category", "is_gene"]
        assert get_axes_names(points) == ("x", "y", "z")
        assert list(points.columns) == ["x", "y", "z", "feature_name", "cell_id", *rest]
        assert points.npartitions == 1

    def test_keeps_file_features_and_unassigned_when_computed(self, xenium_sample):
        """Every transcript is kept, with the file's sorted features and unassigned cell ids."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF, transcripts=True)

        points = sdata.points[f"sampleid_{Data.SAMPLEID}_transcripts"]
        computed = points.compute()
        features = ["Actb", "Cd3e", "Epcam", "Krt20", "NegControlCodeword_0500"]
        features += ["NegControlProbe_00042", "Ptprc", "UnassignedCodeword_0007", "Vim"]
        assert points["feature_name"].cat.known
        assert list(computed["feature_name"].cat.categories) == features
        assert set(computed["feature_name"]) == set(features)
        assert isinstance(computed["cell_id"].dtype, pd.StringDtype)
        assert (computed["cell_id"] == "UNASSIGNED").sum() == 3
        assert len(computed) == 35


class TestTable:
    """The cells table built from any of the feature matrix, the cell summary, and the zarr."""

    def test_holds_rna_table_of_gene_counts_when_loaded_by_default(self, xenium_sample):
        """A default load holds the rna table, with its attrs, of each cell's gene counts."""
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
        assert list(sdata.tables) == ["sampleid_test_sample_rna"]
        assert table.uns["sidus_attrs"] == sidus_attrs
        assert table.uns["spatialdata_attrs"] == sdata_attrs
        assert set(table.uns) == {"sidus_attrs", "spatialdata_attrs"}
        assert table.shape == (8, 6)
        assert list(table.var_names) == ["Vim", "Epcam", "Actb", "Ptprc", "Cd3e", "Krt20"]
        assert list(table.var.columns) == ["gene_ids", "feature_types", "genome"]
        np.testing.assert_array_equal(table.X[:2].toarray(), counts)

    def test_obs_holds_each_cell_summary_when_loaded_by_default(self, xenium_sample):
        """Each cell's obs row holds its summary, z level, and label value; obsm its centroid."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample)

        table = sdata.tables["sampleid_test_sample_rna"]
        dtypes = {
            "cell_id": "str",
            "transcript_counts": "int64",
            "control_probe_counts": "int64",
            "genomic_control_counts": "int64",
            "control_codeword_counts": "int64",
            "unassigned_codeword_counts": "int64",
            "deprecated_codeword_counts": "int64",
            "total_counts": "int64",
            "cell_area": "float64",
            "nucleus_area": "float64",
            "nucleus_count": "int64",
            "segmentation_method": "category",
            "z_level": "float64",
            "cells_labels": "int64",
            "region": "category",
            "sampleid": "category",
        }
        cell_ids = [
            "aaaaaaab-1",
            "aaaaaaac-1",
            "aaaaaaad-1",
            "aaaaaaae-1",
            "aaaaaaaf-1",
            "aaaaaaag-1",
            "aaaaaaah-1",
            "aaaaaaai-1",
        ]
        x = [20.4, 61.2, 102.0, 142.8, 20.4, 61.2, 102.0, 142.8]
        y = [27.2, 27.2, 27.2, 27.2, 81.6, 81.6, 81.6, 81.6]
        assert table.obs.dtypes.astype(str).to_dict() == dtypes
        assert list(table.obs_names) == list(table.obs["cell_id"]) == cell_ids
        assert list(table.obs["z_level"]) == [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]
        assert list(table.obs["cells_labels"]) == [1, 2, 3, 4, 5, 6, 7, 8]
        np.testing.assert_allclose(table.obsm["spatial"].T, [x, y])

    @pytest.mark.parametrize(
        "xenium_sample",
        [{}, {"cells_table": False}],
        indirect=True,
        ids=["with-matrix", "obs-only"],
    )
    def test_holds_summary_and_zarr_columns_when_written(self, xenium_sample):
        """With the cell summary and zarr written, obs holds both files' columns."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **TABLE_ONLY)

        table = sdata.tables["sampleid_test_sample_rna"]
        columns = [
            "cell_id",
            "transcript_counts",
            "control_probe_counts",
            "genomic_control_counts",
            "control_codeword_counts",
            "unassigned_codeword_counts",
            "deprecated_codeword_counts",
            "total_counts",
            "cell_area",
            "nucleus_area",
            "nucleus_count",
            "segmentation_method",
            "z_level",
            "cells_labels",
            "sampleid",
        ]
        assert list(table.obs.columns) == columns
        assert list(table.obsm) == ["spatial"]

    @pytest.mark.parametrize(
        "xenium_sample",
        [{"cells_segmentation": False}, {"cells_table": False, "cells_segmentation": False}],
        indirect=True,
        ids=["with-matrix", "obs-only"],
    )
    def test_lacks_zarr_columns_when_segmentation_omitted(self, xenium_sample):
        """Without the zarr, obs holds the cell summary's columns and no zarr column."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **TABLE_ONLY)

        table = sdata.tables["sampleid_test_sample_rna"]
        columns = [
            "cell_id",
            "transcript_counts",
            "control_probe_counts",
            "genomic_control_counts",
            "control_codeword_counts",
            "unassigned_codeword_counts",
            "deprecated_codeword_counts",
            "total_counts",
            "cell_area",
            "nucleus_area",
            "nucleus_count",
            "segmentation_method",
            "sampleid",
        ]
        assert list(table.obs.columns) == columns
        assert list(table.obsm) == ["spatial"]

    @pytest.mark.parametrize(
        "xenium_sample",
        [{"cells_summary": False}, {"cells_table": False, "cells_summary": False}],
        indirect=True,
        ids=["with-matrix", "obs-only"],
    )
    def test_takes_sizes_from_zarr_when_summary_omitted(self, xenium_sample):
        """Without the cell summary, the zarr gives the areas, nucleus count, and centroids."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **TABLE_ONLY)

        table = sdata.tables["sampleid_test_sample_rna"]
        columns = [
            "cell_id",
            "cell_area",
            "nucleus_area",
            "nucleus_count",
            "z_level",
            "cells_labels",
            "sampleid",
        ]
        dtypes = {"cell_area": "float64", "nucleus_area": "float64", "nucleus_count": "int64"}
        cell_area = [1109.76, 1109.76, 1109.76, 1109.76, 1109.76, 1109.76, 1109.76, 1109.76]
        nucleus_area = [138.72, 138.72, 138.72, 138.72, 138.72, 138.72, 138.72, 138.72]
        x = [20.4, 61.2, 102.0, 142.8, 20.4, 61.2, 102.0, 142.8]
        y = [27.2, 27.2, 27.2, 27.2, 81.6, 81.6, 81.6, 81.6]
        assert list(table.obs.columns) == columns
        assert table.obs[list(dtypes)].dtypes.astype(str).to_dict() == dtypes
        np.testing.assert_allclose(table.obs["cell_area"], cell_area)
        np.testing.assert_allclose(table.obs["nucleus_area"], nucleus_area)
        assert list(table.obs["nucleus_count"]) == [1, 1, 1, 1, 1, 1, 1, 1]
        np.testing.assert_allclose(table.obsm["spatial"].T, [x, y])

    @pytest.mark.parametrize(
        "xenium_sample", [{"cells_summary": False, "cells_segmentation": False}], indirect=True
    )
    def test_holds_cell_ids_alone_when_feature_matrix_alone_written(self, xenium_sample):
        """From the feature matrix alone, obs holds the cell ids and obsm holds nothing."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **TABLE_ONLY)

        table = sdata.tables["sampleid_test_sample_rna"]
        assert list(table.obs.columns) == ["cell_id", "sampleid"]
        assert not table.obsm
        assert table.shape == (8, 6)

    @pytest.mark.parametrize(
        "xenium_sample",
        [
            {"cells_table": False},
            {"cells_table": False, "cells_segmentation": False},
            {"cells_table": False, "cells_summary": False},
        ],
        indirect=True,
        ids=["summary-and-zarr", "summary", "zarr"],
    )
    def test_is_obs_only_when_feature_matrix_absent(self, xenium_sample):
        """Without the feature matrix, ``X`` is None and another file names the cells."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **TABLE_ONLY)

        table = sdata.tables["sampleid_test_sample_rna"]
        cell_ids = [
            "aaaaaaab-1",
            "aaaaaaac-1",
            "aaaaaaad-1",
            "aaaaaaae-1",
            "aaaaaaaf-1",
            "aaaaaaag-1",
            "aaaaaaah-1",
            "aaaaaaai-1",
        ]
        assert table.X is None
        assert table.shape == (8, 0)
        assert list(table.obs_names) == list(table.obs["cell_id"]) == cell_ids

    @pytest.mark.parametrize("xenium_sample", [{"protein": True}], indirect=True)
    def test_keeps_gene_features_only_when_gex_only(self, xenium_sample):
        """Only the gene expression features are kept, the protein features dropped too."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **TABLE_ONLY, gex_only=True)

        table = sdata.tables["sampleid_test_sample_rna"]
        assert list(table.var_names) == ["Vim", "Epcam", "Actb", "Ptprc", "Cd3e", "Krt20"]

    @pytest.mark.parametrize("xenium_sample", [{"protein": True}], indirect=True)
    def test_keeps_every_feature_unscaled_when_not_gex_only(self, xenium_sample):
        """Every feature is kept, the protein counts unscaled from their fixed-point form."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **TABLE_ONLY, gex_only=False)

        table = sdata.tables["sampleid_test_sample_rna"]
        features = [
            "Vim",
            "Epcam",
            "Actb",
            "Ptprc",
            "Cd3e",
            "Krt20",
            "UnassignedCodeword_0007",
            "NegControlProbe_00042",
            "NegControlCodeword_0500",
            "CD45",
            "PanCK",
        ]
        first_cell = [0, 2, 4, 1, 3, 0, 2, 4, 1, 0.5, 1.5]
        cd45 = [0.5, 1.5, 2.5, 3.5, 0.5, 1.5, 2.5, 3.5]
        panck = [1.5, 2.5, 3.5, 0.5, 1.5, 2.5, 3.5, 0.5]
        assert list(table.var_names) == features
        np.testing.assert_array_equal(table.X[0].toarray(), [first_cell])
        np.testing.assert_array_equal(table[:, ["CD45", "PanCK"]].X.toarray().T, [cd45, panck])

    @pytest.mark.parametrize(
        ("boundaries", "store", "region", "key", "dtype"),
        [
            (True, True, "sampleid_test_sample_cells_boundaries", "cell_id", "str"),
            (False, True, "sampleid_test_sample_cells_labels", "cells_labels", "int64"),
            (False, False, "sampleid_test_sample_cells_labels", "cells_labels", "int64"),
        ],
        ids=["cells-boundaries", "stored-cells-labels", "unstored-cells-labels"],
    )
    def test_annotates_boundaries_when_loaded_and_labels_otherwise(
        self, xenium_sample, boundaries, store, region, key, dtype
    ):
        """The table annotates the cell boundaries, else the cells label image, by its key."""
        flags = {"cells_boundaries": boundaries, "cells_labels": True, "raster_store": store}
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **flags)

        table = sdata.tables["sampleid_test_sample_rna"]
        attrs = {"region": region, "region_key": "region", "instance_key": key}
        assert table.uns["spatialdata_attrs"] == attrs
        assert list(table.obs["region"].cat.categories) == [region]
        assert str(table.obs[key].dtype) == dtype
        assert list(get_element_instances(sdata[region])) == list(table.obs[key])

    def test_is_unannotated_when_no_cell_element_loaded(self, xenium_sample):
        """Without a loaded cell element the table annotates nothing and keeps both keys."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, cells_boundaries=False)

        table = sdata.tables["sampleid_test_sample_rna"]
        assert "spatialdata_attrs" not in table.uns
        assert "region" not in table.obs
        assert {"cell_id", "cells_labels"} <= set(table.obs.columns)

    @pytest.mark.parametrize("xenium_sample", [{"cells_segmentation": False}], indirect=True)
    def test_is_unannotated_when_table_lacks_cells_labels(self, xenium_sample, tmp_path):
        """A loaded cells label image is no target for a table built without the zarr."""
        sample = create_xenium_sample(tmp_path, "labelled")
        flags = {**TABLE_ONLY, "cells_labels": True, "raster_store": False}
        cells_table = xenium_sample / "spatial_rna"
        sdata = io.load_xenium(Data.SAMPLEID, sample, cells_table=cells_table, **flags)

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

    def test_omits_table_when_flag_off(self, xenium_sample):
        """With ``cells_table`` off the load holds no table."""
        sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, cells_table=False)

        assert not sdata.tables


class TestXOAVersionGate:
    """The XOA version read from the manifest decides whether the output loads."""

    @pytest.mark.parametrize(
        "xenium_sample",
        [{"analysis_sw_version": None}, {"analysis_sw_version": "3.0.0.15"}],
        indirect=True,
        ids=["missing", "unparsable"],
    )
    def test_raises_when_version_unreadable(self, xenium_sample):
        """A manifest without a readable XOA version is refused."""
        with pytest.raises(XOAOutputError, match="version could not be read"):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)

    @pytest.mark.parametrize(
        "xenium_sample", [{"analysis_sw_version": "xenium-1.9.0.2"}], indirect=True
    )
    def test_raises_when_version_below_floor(self, xenium_sample):
        """An output older than XOA 2.0.0 is refused."""
        with pytest.raises(XOAOutputError, match="is below the oldest supported"):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)

    @pytest.mark.parametrize(
        "xenium_sample", [{"analysis_sw_version": "xenium-5.0.0.1"}], indirect=True
    )
    def test_warns_once_and_loads_when_version_above_ceiling(self, xenium_sample, caplog):
        """An output newer than XOA major 4 logs one notice and still loads."""
        with caplog.at_level("WARNING", logger="sidus"):
            sdata = io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)

        assert isinstance(sdata, SpatialData)
        assert caplog.text.count("newer than the newest supported") == 1

    @pytest.mark.parametrize(
        "xenium_sample", [{"xenium_ranger_version": "xenium-1.5.0.1"}], indirect=True
    )
    def test_rerun_version_takes_precedence(self, xenium_sample):
        """A xeniumranger rerun's version decides the gate over the original run's."""
        with pytest.raises(XOAOutputError, match="is below the oldest supported"):
            io.load_xenium(Data.SAMPLEID, xenium_sample, **ELEMENTS_OFF)
