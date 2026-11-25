"""Tests for Xenium path references."""

from dataclasses import fields
from pathlib import Path

import pytest

from sidus.io.paths.xenium import XeniumSpatialPaths
from sidus.logging.exceptions import InvalidInputPathError
from sidus.shared._constants import XeniumCONST
from sidus.testing import Data
from sidus.testing.test_io import create_xenium_tree


class TestXeniumSpatialPaths:
    """Every keyword resolves to a path or ``None`` at construction."""

    def test_defaults_resolve_table_boundaries_focus_and_store(self, tmp_path):
        """With no keywords only the table, cell boundaries, focus image, and store resolve."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        spatial_rna = sample_path / "spatial_rna"

        s = XeniumSpatialPaths(Data.SAMPLEID, sample_path)

        assert s.spatial_rna == spatial_rna
        assert s.manifest == spatial_rna / "experiment.xenium"
        assert s.cells_table == spatial_rna / "cell_feature_matrix.h5"
        assert s.cells_summary == spatial_rna / "cells.parquet"
        assert s.cells_segmentation == spatial_rna / "cells.zarr.zip"
        assert s.cells_boundaries == spatial_rna / "cell_boundaries.parquet"
        assert s.morphology_focus == spatial_rna / "morphology_focus"
        assert s.raster_store == spatial_rna / "spatial_data.zarr"
        assert s.nucleus_boundaries is None
        assert s.transcripts is None
        assert s.cells_labels is None
        assert s.nucleus_labels is None
        assert s.aligned_images is False
        resolved = [
            getattr(s, f.name)
            for f in fields(s)
            if f.name not in {"sampleid", "aligned_images"}
        ]
        assert all(v is None or isinstance(v, Path) for v in resolved)

    @pytest.mark.parametrize("flag", ["cells_table", "raster_store"], ids=["table", "store"])
    def test_raises_when_flag_neither_bool_nor_path(self, tmp_path, flag):
        """A cells table or raster store input that is neither a bool nor a path is refused."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)

        with pytest.raises(InvalidInputPathError):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path, **{flag: 1})

    @pytest.mark.parametrize(
        ("flag", "name"),
        [
            ("cells_boundaries", "cell_boundaries.parquet"),
            ("nucleus_boundaries", "nucleus_boundaries.parquet"),
            ("transcripts", "transcripts.parquet"),
        ],
        ids=["cells-boundaries", "nucleus-boundaries", "transcripts"],
    )
    def test_parquet_flag_resolves_when_bool_or_path(self, tmp_path, flag, name):
        """``True`` finds the parquet in ``spatial_rna``, a relative path the sample's file."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        (sample_path / "custom.parquet").touch()

        on = XeniumSpatialPaths(Data.SAMPLEID, sample_path, **{flag: True})
        pinned = XeniumSpatialPaths(Data.SAMPLEID, sample_path, **{flag: "custom.parquet"})
        off = XeniumSpatialPaths(Data.SAMPLEID, sample_path, **{flag: False})

        assert getattr(on, flag) == sample_path / "spatial_rna" / name
        assert getattr(pinned, flag) == sample_path / "custom.parquet"
        assert getattr(off, flag) is None

    @pytest.mark.parametrize(
        "flag",
        ["cells_boundaries", "nucleus_boundaries", "transcripts"],
        ids=["cells-boundaries", "nucleus-boundaries", "transcripts"],
    )
    def test_parquet_flag_raises_when_true_and_file_missing(self, tmp_path, flag):
        """A parquet flag that is on refuses a tree without its file."""
        omit = {
            XeniumCONST.CELLS_BOUNDARIES_SPEC,
            XeniumCONST.NUCLEUS_BOUNDARIES_SPEC,
            XeniumCONST.TRANSCRIPTS_SPEC,
        }
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID, omit=omit)
        flags = {"cells_boundaries": False, flag: True}

        with pytest.raises(FileNotFoundError, match="could not be found"):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path, **flags)

    def test_label_and_focus_flags_resolve_to_segmentation_and_focus_dir(self, tmp_path):
        """Both label flags resolve to the cells zarr and the focus flag to its directory."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        spatial_rna = sample_path / "spatial_rna"

        s = XeniumSpatialPaths(
            Data.SAMPLEID, sample_path, cells_labels=True, nucleus_labels=True
        )
        off = XeniumSpatialPaths(Data.SAMPLEID, sample_path, morphology_focus=False)

        assert s.cells_labels == spatial_rna / "cells.zarr.zip"
        assert s.nucleus_labels == spatial_rna / "cells.zarr.zip"
        assert s.morphology_focus == spatial_rna / "morphology_focus"
        assert off.morphology_focus is None

    @pytest.mark.parametrize(
        ("flag", "omit"),
        [
            ("cells_labels", XeniumCONST.CELLS_SEGMENTATION_SPEC),
            ("nucleus_labels", XeniumCONST.CELLS_SEGMENTATION_SPEC),
            ("morphology_focus", XeniumCONST.MORPHOLOGY_FOCUS_SPEC),
        ],
        ids=["cells-labels", "nucleus-labels", "focus"],
    )
    def test_raster_flag_raises_when_its_entry_missing(self, tmp_path, flag, omit):
        """A label or focus flag that is on refuses a tree without its entry."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID, omit={omit})
        flags = {"cells_table": False, "morphology_focus": False, flag: True}

        with pytest.raises(FileNotFoundError, match="could not be found"):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path, **flags)

    @pytest.mark.parametrize(
        ("cells_table", "expected"),
        [
            (
                True,
                (
                    "spatial_rna/cell_feature_matrix.h5",
                    "spatial_rna/cells.parquet",
                    "spatial_rna/cells.zarr.zip",
                ),
            ),
            ("custom", ("custom/cell_feature_matrix.h5", "custom/cells.parquet", None)),
            (
                "custom/m.h5",
                ("custom/m.h5", "custom/cells.parquet", "spatial_rna/cells.zarr.zip"),
            ),
            (False, (None, None, None)),
        ],
        ids=["true", "directory", "matrix-file", "false"],
    )
    def test_cells_table_files_resolve_when_given_each_form(
        self, tmp_path, cells_table, expected
    ):
        """A directory is searched alone, a matrix file's directory before ``spatial_rna``."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        custom = sample_path / "custom"
        custom.mkdir()
        for name in ("cell_feature_matrix.h5", "m.h5", "cells.parquet"):
            (custom / name).touch()

        s = XeniumSpatialPaths(Data.SAMPLEID, sample_path, cells_table=cells_table)

        resolved = (s.cells_table, s.cells_summary, s.cells_segmentation)
        assert resolved == tuple(sample_path / p if p else None for p in expected)

    def test_cells_table_file_is_none_when_absent_from_default_search(self, tmp_path):
        """A cells table file the default search does not find resolves to ``None``."""
        omit = {XeniumCONST.CELLS_TABLE_SPEC, XeniumCONST.CELLS_SEGMENTATION_SPEC}
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID, omit=omit)

        s = XeniumSpatialPaths(Data.SAMPLEID, sample_path)

        assert s.cells_table is None
        assert s.cells_summary == sample_path / "spatial_rna" / "cells.parquet"
        assert s.cells_segmentation is None

    def test_cells_table_kwargs_io_pins_file_when_flag_on_and_is_ignored_otherwise(
        self, tmp_path
    ):
        """A relative pin resolves against the sample path and replaces the search for it."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID)
        (sample_path / "pinned.parquet").touch()
        kwargs_io = {"cells_summary": "pinned.parquet"}

        on = XeniumSpatialPaths(Data.SAMPLEID, sample_path, cells_table_kwargs_io=kwargs_io)
        off = XeniumSpatialPaths(
            Data.SAMPLEID, sample_path, cells_table=False, cells_table_kwargs_io=kwargs_io
        )

        assert on.cells_summary == sample_path / "pinned.parquet"
        assert on.cells_table == sample_path / "spatial_rna" / "cell_feature_matrix.h5"
        assert off.cells_summary is None

    @pytest.mark.parametrize(
        ("flags", "omit", "match"),
        [
            ({"cells_table": "missing.h5"}, (), "Could not find path"),
            (
                {"cells_table_kwargs_io": {"cells_summary": "missing.parquet"}},
                (),
                "Could not find path",
            ),
            (
                {},
                ("cell_feature_matrix.h5", "cells.parquet", "cells.zarr.zip"),
                "could not be found",
            ),
        ],
        ids=["explicit-path", "pinned-path", "empty-search"],
    )
    def test_cells_table_raises_when_path_missing_or_search_empty(
        self, tmp_path, flags, omit, match
    ):
        """An explicit missing path and a search that finds no cells table file each refuse."""
        sample_path = create_xenium_tree(tmp_path, Data.SAMPLEID, omit=omit)

        with pytest.raises(FileNotFoundError, match=match):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path, **flags)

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

    def test_raises_when_manifest_missing(self, tmp_path):
        """A sample tree without the manifest is not an XOA output."""
        sample_path = create_xenium_tree(
            tmp_path, Data.SAMPLEID, omit={XeniumCONST.XENIUM_SPECS}
        )

        with pytest.raises(FileNotFoundError, match=r"experiment\.xenium"):
            XeniumSpatialPaths(Data.SAMPLEID, sample_path)
