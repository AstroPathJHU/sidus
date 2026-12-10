"""Tests for Xenium path references."""

import pytest
from orjson import dumps
from packaging.version import Version

from sidus.io.paths.xenium import XeniumSpatialPaths
from sidus.logging.exceptions import (
    AlignedImageError,
    ElementPathNotFoundError,
    InvalidInputPathError,
    XOAOutputError,
)
from sidus.shared._constants import XeniumCONST
from sidus.testing import Data
from sidus.testing.test_io import create_xenium_tree


class TestXeniumSpatialPaths:
    """Every keyword resolves to a path or ``None`` at construction."""

    def test_elements_resolve_to_defaults_when_unset_or_on(self, tmp_path):
        """Unset flags keep defaults, on flags find default names, paths join the sample."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        (sample_path / "custom.parquet").touch()
        spatial_rna = sample_path / "spatial_rna"
        focus = spatial_rna / "morphology_focus"
        names = ("nucleus_boundaries", "transcripts", "cells_labels", "nucleus_labels")
        flags = dict.fromkeys(names, True) | {"cells_boundaries": "custom.parquet"}

        s = XeniumSpatialPaths(Data.SAMPLEID, sample_path)
        on = XeniumSpatialPaths(Data.SAMPLEID, sample_path, **flags)

        assert s.spatial_rna == spatial_rna
        assert s.manifest == {"analysis_sw_version": "xenium-3.0.0.15", "pixel_size": 0.2125}
        assert s.xoa_version == Version("3.0.0")
        assert s.cells_table == spatial_rna / "cell_feature_matrix.h5"
        assert s.cells_summary == spatial_rna / "cells.parquet"
        assert s.cells_segmentation == spatial_rna / "cells.zarr.zip"
        assert s.cells_boundaries == spatial_rna / "cell_boundaries.parquet"
        assert s.morphology_focus == focus / "morphology_focus_0000.ome.tif"
        assert s.raster_store == spatial_rna / "spatial_data.zarr"
        assert s.nucleus_boundaries is None
        assert s.transcripts is None
        assert s.cells_labels is None
        assert s.nucleus_labels is None
        assert not s.aligned_images
        assert on.cells_boundaries == sample_path / "custom.parquet"
        assert on.nucleus_boundaries == spatial_rna / "nucleus_boundaries.parquet"
        assert on.transcripts == spatial_rna / "transcripts.parquet"
        assert on.cells_labels == spatial_rna / "cells.zarr.zip"
        assert on.nucleus_labels == spatial_rna / "cells.zarr.zip"

    def test_raises_when_manifest_missing(self, tmp_path):
        """A sample tree without the manifest is not an XOA output."""
        omit = {XeniumCONST.XENIUM_SPECS}
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID, omit=omit)

        with pytest.raises(ElementPathNotFoundError, match="could not be found"):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path)

    @pytest.mark.parametrize(
        "flag",
        ["cells_table", "aligned_images", "raster_store"],
        ids=["table", "aligned", "store"],
    )
    def test_raises_when_flag_neither_bool_nor_path(self, tmp_path, flag):
        """A bool-or-path flag given anything else is refused."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)

        with pytest.raises(InvalidInputPathError, match="Invalid input path"):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path, **{flag: 1})

    @pytest.mark.parametrize(
        ("version", "name", "stray"),
        [
            ("xenium-3.0.0.15", "morphology_focus_0000.ome.tif", "ch0000_dapi.ome.tif"),
            ("xenium-4.0.0.1", "ch0000_dapi.ome.tif", "morphology_focus_0000.ome.tif"),
        ],
        ids=["xoa3", "xoa4"],
    )
    def test_focus_resolves_when_named_for_version(self, tmp_path, version, name, stray):
        """The first focus file resolves under its XOA version's name, never the other's."""
        omit = {XeniumCONST.MORPHOLOGY_FOCUS_SPEC}
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID, omit=omit, version=version)
        focus = sample_path / "spatial_rna" / "morphology_focus"
        focus.mkdir()
        (focus / stray).touch()

        with pytest.raises(ElementPathNotFoundError, match="could not be found"):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path)
        (focus / name).touch()

        assert XeniumSpatialPaths(Data.SAMPLEID, sample_path).morphology_focus == focus / name

    @pytest.mark.parametrize(
        ("table", "expected"),
        [
            ("spatial_rna/c", ("c/cell_feature_matrix.h5", "c/cells.parquet", None)),
            ("spatial_rna/c/m.h5", ("c/m.h5", "c/cells.parquet", "cells.zarr.zip")),
        ],
        ids=["directory", "matrix-file"],
    )
    def test_table_files_resolve_when_given_folder_or_matrix(self, tmp_path, table, expected):
        """A folder is searched alone, a matrix file's folder first; a missed file is None."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        spatial_rna = sample_path / "spatial_rna"
        (spatial_rna / "c").mkdir()
        for name in ("cell_feature_matrix.h5", "m.h5", "cells.parquet"):
            (spatial_rna / "c" / name).touch()

        s = XeniumSpatialPaths(Data.SAMPLEID, sample_path, cells_table=table)

        resolved = (s.cells_table, s.cells_summary, s.cells_segmentation)
        assert resolved == tuple(spatial_rna / p if p else None for p in expected)

    def test_table_pin_replaces_search_when_flag_on_and_ignored_otherwise(self, tmp_path):
        """A relative pin replaces its file's search; with the table off no file resolves."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        (sample_path / "pinned.parquet").touch()
        kwargs_io = {"cells_summary": "pinned.parquet"}
        off_flags = {"cells_table": False, "cells_table_kwargs_io": kwargs_io}

        on = XeniumSpatialPaths(Data.SAMPLEID, sample_path, cells_table_kwargs_io=kwargs_io)
        off = XeniumSpatialPaths(Data.SAMPLEID, sample_path, **off_flags)

        assert on.cells_summary == sample_path / "pinned.parquet"
        assert on.cells_table == sample_path / "spatial_rna" / "cell_feature_matrix.h5"
        assert not any((off.cells_table, off.cells_summary, off.cells_segmentation))

    def test_table_raises_when_explicit_path_missing(self, tmp_path):
        """A cells table path that does not exist is refused."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)

        with pytest.raises(FileNotFoundError, match="Could not find path"):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path, cells_table="missing.h5")

    def test_table_raises_when_search_finds_no_file(self, tmp_path):
        """A search that finds none of the cells table files is refused."""
        omit = {"cell_feature_matrix.h5", "cells.parquet", "cells.zarr.zip"}
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID, omit=omit)

        with pytest.raises(ElementPathNotFoundError, match="could not be found"):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path)

    def test_raster_store_resolves_when_bool_relative_or_absolute(self, tmp_path):
        """A relative store resolves against ``spatial_rna``, and no store need exist yet."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        absolute = tmp_path / "elsewhere" / "store.zarr"

        relative = XeniumSpatialPaths(Data.SAMPLEID, sample_path, raster_store="store.zarr")
        pinned = XeniumSpatialPaths(Data.SAMPLEID, sample_path, raster_store=absolute)
        off = XeniumSpatialPaths(Data.SAMPLEID, sample_path, raster_store=False)

        assert relative.raster_store == sample_path / "spatial_rna" / "store.zarr"
        assert pinned.raster_store == absolute
        assert off.raster_store is None


class TestXeniumXOAVersion:
    """The XOA version read from the manifest decides whether the paths build."""

    @pytest.mark.parametrize(
        ("version", "match"),
        [
            (None, "version could not be read"),
            ("3.0.0.15", "version could not be read"),
            ("xenium-1.9.0.2", "is below the oldest supported"),
        ],
        ids=["missing", "unparsable", "below-floor"],
    )
    def test_raises_when_version_unreadable_or_below_floor(self, tmp_path, version, match):
        """A manifest without a supported XOA version is refused, even with the focus off."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID, version=version)

        with pytest.raises(XOAOutputError, match=match):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path, morphology_focus=False)

    @pytest.mark.parametrize(
        ("rerun", "expected"),
        [({"version": "xenium-4.1.0.2"}, "4.1.0"), (None, "3.0.0")],
        ids=["rerun", "null-rerun"],
    )
    def test_version_is_rerun_when_set_and_original_otherwise(self, tmp_path, rerun, expected):
        """A xeniumranger rerun's version takes precedence over the original run's."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        manifest = {"analysis_sw_version": "xenium-3.0.0.15", "xenium_ranger": rerun}
        (sample_path / "spatial_rna" / "experiment.xenium").write_bytes(dumps(manifest))

        s = XeniumSpatialPaths(Data.SAMPLEID, sample_path, morphology_focus=False)

        assert s.xoa_version == Version(expected)

    def test_warns_once_and_resolves_when_version_above_ceiling(self, tmp_path, caplog):
        """An output newer than XOA major 4 logs one notice and resolves as an XOA 4 output."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID, version="xenium-5.0.0.1")
        focus = sample_path / "spatial_rna" / "morphology_focus"

        with caplog.at_level("WARNING", logger="sidus"):
            s = XeniumSpatialPaths(Data.SAMPLEID, sample_path)

        assert s.xoa_version == Version("5.0.0")
        assert s.morphology_focus == focus / "ch0000_dapi.ome.tif"
        assert caplog.text.count("newer than the newest supported") == 1


class TestXeniumAlignedImages:
    """Each aligned image resolves by kind to its image file and alignment file or ``None``."""

    @pytest.mark.parametrize(
        ("aligned_images", "folder"),
        [(True, "spatial_rna"), ("spatial_rna/nested", "spatial_rna/nested")],
        ids=["true", "directory"],
    )
    def test_search_pairs_each_kind_when_true_or_dir(self, tmp_path, aligned_images, folder):
        """A search reads only its folder's top level and pairs each image by name."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        (sample_path / "spatial_rna" / "nested").mkdir()
        names = ("morphology.ome.tif", "x_he_image.ome.tif", "x_he_imagealignment.csv")
        names += ("x_if_image.ome.tiff", "x_if_imagealignment.csv", "x_ihc_image.ome.tif")
        for parent in ("spatial_rna", "spatial_rna/nested"):
            for name in names:
                (sample_path / parent / name).touch()

        s = XeniumSpatialPaths(Data.SAMPLEID, sample_path, aligned_images=aligned_images)

        root = sample_path / folder
        expected = {
            "he": (root / "x_he_image.ome.tif", root / "x_he_imagealignment.csv"),
            "if": (root / "x_if_image.ome.tiff", root / "x_if_imagealignment.csv"),
            "ihc": (root / "x_ihc_image.ome.tif", None),
        }
        assert s.aligned_images == expected

    def test_pin_replaces_kind_search_when_flag_on_and_ignored_otherwise(self, tmp_path):
        """A relative pin resolves against the sample, its alignment pinned or beside it."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        spatial_rna, other = sample_path / "spatial_rna", sample_path / "other"
        other.mkdir()
        for name in ("x_he_image.ome.tif", "x_ihc_image.ome.tif"):
            (spatial_rna / name).touch()
        for name in ("stain.ome.tif", "stainalignment.csv", "dapi.tif", "matrix.csv"):
            (other / name).touch()
        dapi = {"image": "other/dapi.tif", "alignment": "other/matrix.csv"}
        pins = {"he": {"image": "other/stain.ome.tif"}, "dapi": dapi}
        flags = {"aligned_images": True, "aligned_images_kwargs_io": pins}

        on = XeniumSpatialPaths(Data.SAMPLEID, sample_path, **flags)
        off = XeniumSpatialPaths(Data.SAMPLEID, sample_path, aligned_images_kwargs_io=pins)

        expected = {
            "ihc": (spatial_rna / "x_ihc_image.ome.tif", None),
            "he": (other / "stain.ome.tif", other / "stainalignment.csv"),
            "dapi": (other / "dapi.tif", other / "matrix.csv"),
        }
        assert on.aligned_images == expected
        assert not off.aligned_images

    def test_raises_when_flag_on_and_no_image_found_or_pinned(self, tmp_path):
        """A flag that is on refuses a search that finds no image when nothing is pinned."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)

        with pytest.raises(ElementPathNotFoundError, match="could not be found"):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path, aligned_images=True)

    def test_raises_when_kind_found_twice_and_resolves_pin_otherwise(self, tmp_path):
        """Two images of one kind found by a search are refused until that kind is pinned."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        spatial_rna = sample_path / "spatial_rna"
        for name in ("a_he_image.ome.tif", "b_he_image.ome.tiff"):
            (spatial_rna / name).touch()
        pin = {"he": {"image": "spatial_rna/b_he_image.ome.tiff"}}
        flags = {"aligned_images": True, "aligned_images_kwargs_io": pin}

        pinned = XeniumSpatialPaths(Data.SAMPLEID, sample_path, **flags)

        assert pinned.aligned_images == {"he": (spatial_rna / "b_he_image.ome.tiff", None)}
        with pytest.raises(AlignedImageError, match="more than one image of kind"):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path, aligned_images=True)
