"""Tests for Visium path references."""

from pathlib import Path

import pytest

from sidus.io.paths.visium import VisiumSpatialPaths
from sidus.testing import Data
from sidus.testing.test_io import create_visium_base_tree, create_visium_sample_tree


class TestVisiumSpatialPathsInit:
    """The Space Ranger output folder and the paths under it resolve at construction."""

    def test_paths_resolve_under_spatial_rna_when_default_or_given(self, tmp_path):
        """Derived paths follow the found or given ``spatial_rna``; IO kwargs are copied."""
        sample_path = create_visium_sample_tree(tmp_path, Data.SAMPLEID)
        (sample_path / "spatial_rna_2").mkdir()
        spatial = sample_path / "spatial_rna" / "spatial"
        io_kwargs = {"a": 1, "b": "x"}

        s = VisiumSpatialPaths(Data.SAMPLEID, sample_path, spatial_io_kwargs=io_kwargs)
        given = VisiumSpatialPaths(Data.SAMPLEID, sample_path, spatial_rna="spatial_rna_2")

        assert s.spatial_rna == sample_path / "spatial_rna"
        assert s.counts_file == "filtered_feature_bc_matrix.h5"
        assert s.spaceranger_spatial == spatial
        assert s.tissue_positions_list == spatial / "tissue_positions_list.csv"
        assert s.spatial_io_kwargs == io_kwargs
        assert s.spatial_io_kwargs is not io_kwargs
        assert given.spatial_rna == sample_path / "spatial_rna_2"
        assert given.spaceranger_spatial == sample_path / "spatial_rna_2" / "spatial"


class TestVisiumSpatialPathsOptions:
    """Counts file and ``spatial_rna`` options resolve to Space Ranger files and folders."""

    def test_counts_file_is_path_when_unknown_and_expands_otherwise(self, tmp_path):
        """An unknown counts file name is kept as a ``Path``, and ``matrix`` expands."""
        sample_path = create_visium_sample_tree(tmp_path, Data.SAMPLEID)
        unknown = "filtered_feature_bc_matrix_2.h5"

        s = VisiumSpatialPaths(Data.SAMPLEID, sample_path, counts_file=unknown)
        short = VisiumSpatialPaths(Data.SAMPLEID, sample_path, counts_file="matrix")

        assert s.counts_file == Path(unknown)
        assert short.counts_file == "matrix.mtx"

    @pytest.mark.parametrize(
        ("counts_file", "expected"),
        [
            ("barcodes", "barcodes.tsv"),
            ("features", "features.tsv"),
            ("raw_feature_bc_matrix", "raw_feature_bc_matrix.h5"),
        ],
        ids=["barcodes", "features", "raw-counts"],
    )
    def test_counts_file_expands_when_given_short_name(self, tmp_path, counts_file, expected):
        """A counts file short name expands to its Space Ranger file name."""
        sample_path = create_visium_sample_tree(tmp_path, Data.SAMPLEID)

        s = VisiumSpatialPaths(Data.SAMPLEID, sample_path, counts_file=counts_file)

        assert s.counts_file == expected

    def test_spatial_rna_is_sample_when_sample_holds_counts_file(self, tmp_path):
        """A sample folder holding the counts file is itself the ``spatial_rna`` folder."""
        sample_path = create_visium_base_tree(tmp_path)

        s = VisiumSpatialPaths(Data.SAMPLEID, sample_path)

        assert s.spatial_rna == sample_path


class TestVisiumSpatialPathsDerivedPaths:
    """The spot positions file and cell annotations resolve under ``spatial_rna``."""

    def test_spots_use_second_name_when_present_and_folder_otherwise(self, tmp_path, caplog):
        """A missing spots file falls back to the second name, else to the spatial folder."""
        sample_path = create_visium_sample_tree(tmp_path, Data.SAMPLEID)
        spatial = sample_path / "spatial_rna" / "spatial"
        (spatial / "tissue_positions_list.csv").unlink()

        s = VisiumSpatialPaths(Data.SAMPLEID, sample_path)
        with caplog.at_level("WARNING", logger="sidus"):
            folder = s.tissue_positions_list
        (spatial / "tissue_positions.csv").touch()

        assert folder == spatial
        assert "could not find tissue_positions" in caplog.text
        assert s.tissue_positions_list == spatial / "tissue_positions.csv"

    def test_cell_annotations_found_when_spatial_rna_set_and_off_otherwise(self, tmp_path):
        """The annotations glob finds its file in ``spatial_rna``, and is off without it."""
        sample_path = create_visium_sample_tree(tmp_path, Data.SAMPLEID)
        annotations = sample_path / "spatial_rna" / "Path_Anns.csv"
        annotations.touch()

        on = VisiumSpatialPaths(Data.SAMPLEID, sample_path)
        off = VisiumSpatialPaths(
            Data.SAMPLEID, sample_path, spatial_rna=False, cell_annotations=True
        )

        assert on.cell_annotations == annotations
        assert off.spatial_rna is None
        assert off.cell_annotations is None
