"""visisum tests"""

from pathlib import Path

import pytest

from sidus.io.paths.visium import VisiumSpatialPaths
from sidus.shared._constants import VisiumCONST

SAMPLE_ID = "test_sample"


def _create_fake_visium_sample(tmp_path: Path, sampleid: str) -> Path:
    """Create a fake Visium sample directory for path tests."""
    sample_path = tmp_path / sampleid
    spatial_rna = sample_path / "spatial_rna"
    spatial = spatial_rna / "spatial"

    spatial.mkdir(parents=True)
    (spatial_rna / "filtered_feature_bc_matrix.h5").touch()
    (spatial / "tissue_positions_list.csv").touch()

    return sample_path


def _create_fake_visium_base(tmp_path: Path) -> Path:
    """Create a fake directory where sample_path is already spatial_rna."""
    spatial_rna = tmp_path / "spatial_rna"
    spatial_rna.mkdir(parents=True)
    (spatial_rna / "filtered_feature_bc_matrix.h5").touch()
    return spatial_rna


class TestVisiumSpatialPathsInit:
    """Tests for VisiumSpatialPaths initialization behavior."""

    def test_init(self, tmp_path):
        """
        Test visium paths on init with sampleid and sample_path.
        """
        sample_path = _create_fake_visium_sample(tmp_path, SAMPLE_ID)
        s = VisiumSpatialPaths(SAMPLE_ID, sample_path)
        assert s.sampleid == SAMPLE_ID
        assert s.sample == Path(sample_path)
        assert s.spatial_rna == Path(sample_path, "spatial_rna")
        assert s.counts_file == "filtered_feature_bc_matrix.h5"
        assert s.spaceranger_spatial == Path.joinpath(s.spatial_rna, "spatial")
        assert s.tissue_positions_list == Path.joinpath(
            s.spatial_rna, "spatial", "tissue_positions_list.csv"
        )

    def test_init_rna_spatial_path(self, tmp_path):
        """
        Test visium paths on init with sampleid, sample_path, rna_spatial_path.
        """
        # with spatial_rna_path
        sample_path = _create_fake_visium_sample(tmp_path, SAMPLE_ID)
        s = VisiumSpatialPaths(
            SAMPLE_ID,
            sample_path,
            spatial_rna="spatial_rna_2",
        )
        assert s.sampleid == SAMPLE_ID
        assert s.sample == Path(sample_path)
        assert s.spatial_rna == Path("spatial_rna_2")
        assert s.spaceranger_spatial == Path.joinpath(s.spatial_rna, "spatial")

    def test_init_spatial_io_kwargs_copied(self, tmp_path):
        """Test spatial_io_kwargs is copied into a plain dict."""
        sample_path = _create_fake_visium_sample(tmp_path, SAMPLE_ID)
        input_kwargs = {"a": 1, "b": "x"}

        s = VisiumSpatialPaths(
            SAMPLE_ID,
            sample_path,
            spatial_io_kwargs=input_kwargs,
        )

        assert s.spatial_io_kwargs == input_kwargs
        assert s.spatial_io_kwargs is not input_kwargs


class TestVisiumSpatialPathsOptions:
    """Tests for optional VisiumSpatialPaths inputs."""

    def test_init_counts_file(self, tmp_path):
        """
        Test visium paths on init with counts_file input.
        """
        sample_path = _create_fake_visium_sample(tmp_path, SAMPLE_ID)
        #
        s = VisiumSpatialPaths(
            SAMPLE_ID,
            sample_path,
            counts_file="filtered_feature_bc_matrix_2.h5",
        )
        #
        assert s.counts_file == Path("filtered_feature_bc_matrix_2.h5")
        #
        s = VisiumSpatialPaths(SAMPLE_ID, SAMPLE_ID, counts_file="matrix")
        #
        assert s.counts_file == "matrix.mtx"

    @pytest.mark.parametrize(
        "counts_file,expected",
        [
            pytest.param(
                "barcodes",
                VisiumCONST.BARCODES_SPEC,
                id="barcodes-short-name",
            ),
            pytest.param(
                "features",
                VisiumCONST.FEATURES_SPEC,
                id="features-short-name",
            ),
            pytest.param(
                "raw_feature_bc_matrix",
                "raw_feature_bc_matrix.h5",
                id="raw-counts-short-name",
            ),
        ],
    )
    def test_counts_file_short_names(self, tmp_path, counts_file, expected):
        """Test count-file short names map to known Space Ranger names."""
        sample_path = _create_fake_visium_sample(tmp_path, SAMPLE_ID)
        s = VisiumSpatialPaths(SAMPLE_ID, sample_path, counts_file=counts_file)
        assert s.counts_file == expected

    def test_counts_file_default_when_none(self, tmp_path):
        """Test count-file defaults to filtered counts spec."""
        sample_path = _create_fake_visium_sample(tmp_path, SAMPLE_ID)
        s = VisiumSpatialPaths(SAMPLE_ID, sample_path, counts_file=None)
        assert s.counts_file == VisiumCONST.FILTERED_COUNTS_SPEC

    def test_spatial_rna_none(self, tmp_path):
        """
        Test visium paths on init with counts_file input.
        """
        sample_path = _create_fake_visium_sample(tmp_path, SAMPLE_ID)
        #
        s = VisiumSpatialPaths(SAMPLE_ID, sample_path, spatial_rna=False)
        #
        assert s.spatial_rna is None

    def test_spatial_rna_as_base(self, tmp_path):
        """
        Test visium paths on init with counts_file input.
        """
        sample_path = _create_fake_visium_base(tmp_path)
        #
        s = VisiumSpatialPaths(SAMPLE_ID, sample_path)
        #
        assert s.spatial_rna == sample_path


class TestVisiumSpatialPathsDerivedPaths:
    """Tests for derived Visium path properties."""

    def test_tissue_positions_fallback_to_spec2(self, tmp_path):
        """Test tissue_positions_list resolves second file convention."""
        sample_path = tmp_path / SAMPLE_ID
        spatial_rna = sample_path / "spatial_rna"
        spatial = spatial_rna / "spatial"
        spatial.mkdir(parents=True)
        (spatial_rna / "filtered_feature_bc_matrix.h5").touch()
        (spatial / VisiumCONST.TISSUE_POSITIONS_SPEC_2).touch()

        s = VisiumSpatialPaths(SAMPLE_ID, sample_path)

        expected = spatial / VisiumCONST.TISSUE_POSITIONS_SPEC_2
        assert s.tissue_positions_list == expected

    def test_tissue_positions_missing_returns_spatial_dir(self, tmp_path):
        """Test tissue_positions_list returns spatial dir if both files miss."""
        sample_path = tmp_path / SAMPLE_ID
        spatial_rna = sample_path / "spatial_rna"
        spatial = spatial_rna / "spatial"
        spatial.mkdir(parents=True)
        (spatial_rna / "filtered_feature_bc_matrix.h5").touch()

        s = VisiumSpatialPaths(SAMPLE_ID, sample_path)

        assert s.tissue_positions_list == spatial

    def test_cell_annotations_auto_detected(self, tmp_path):
        """Test cell_annotations auto-detection by default glob."""
        sample_path = _create_fake_visium_sample(tmp_path, SAMPLE_ID)
        annotations = sample_path / "spatial_rna" / "Path_Anns.csv"
        annotations.touch()

        s = VisiumSpatialPaths(SAMPLE_ID, sample_path)

        assert s.cell_annotations == annotations

    def test_cell_annotations_disabled_when_spatial_rna_none(self, tmp_path):
        """Test cell_annotations gets disabled when spatial_rna is False."""
        sample_path = _create_fake_visium_sample(tmp_path, SAMPLE_ID)

        s = VisiumSpatialPaths(
            SAMPLE_ID,
            sample_path,
            spatial_rna=False,
            cell_annotations=True,
        )

        assert s.spatial_rna is None
        assert s.cell_annotations is None
