"""Tests for AstroPath path references."""

from pathlib import Path

import pytest

from sidus.io.paths.astropath import AstroPathMxFSpatialPaths
from sidus.logging.exceptions import InvalidAstroPathSampleIDError

SAMPLE_ID = "1"


def _create_astropath_sample_tree(tmp_path: Path, sampleid: str) -> Path:
    """Create a fake AstroPath sample tree with default-matching files."""
    sample_path = tmp_path / sampleid

    sample_path.mkdir(parents=True)
    (sample_path / "image.zarr").mkdir()
    (sample_path / "cells.parquet").touch()
    (sample_path / "cells_boundaries.parquet").touch()
    #
    dbload = sample_path / "dbload"

    dbload.mkdir(parents=True)
    (dbload / f"{sampleid}_regions.csv").touch()
    (dbload / f"{sampleid}_annotations.csv").touch()
    (dbload / f"{sampleid}_fields.csv").touch()

    im3_scan = sample_path / "im3" / "Scan3"
    im3_scan.mkdir(parents=True)
    (im3_scan / "batchid.txt").write_text("1")

    batch_dir = tmp_path / "Batch"
    batch_dir.mkdir(parents=True)
    (batch_dir / "MergeConfig_01.csv").touch()

    return sample_path


class TestAstroPathMxFSpatialPaths:
    """Tests for AstroPathMxFSpatialPaths."""

    def test_init_with_defaults(self, tmp_path):
        """Test default element lookup on a fake AstroPath tree."""
        sample_path = _create_astropath_sample_tree(tmp_path, SAMPLE_ID)

        s = AstroPathMxFSpatialPaths(SAMPLE_ID, sample_path)

        assert s.sampleid == SAMPLE_ID
        assert s.sample == sample_path
        assert s.image == sample_path / "image.zarr"
        assert s.dbload == sample_path / "dbload"
        assert s.annotations == sample_path / f"dbload/{SAMPLE_ID}_regions.csv"
        assert s.annotations_metadata == (
            sample_path / f"dbload/{SAMPLE_ID}_annotations.csv"
        )
        assert s.fields == sample_path / f"dbload/{SAMPLE_ID}_fields.csv"
        assert s.cells_table == sample_path / "cells.parquet"
        assert s.cells_boundaries == sample_path / "cells_boundaries.parquet"
        assert s.batchid == "01"
        assert s.merge_config.name == "MergeConfig_01.csv"

    def test_invalid_sampleid_raises(self, tmp_path):
        """Test AstroPath sample ID must be numeric."""
        sample_path = tmp_path / "test_astrosample"
        sample_path.mkdir(parents=True)

        with pytest.raises(InvalidAstroPathSampleIDError):
            AstroPathMxFSpatialPaths("test_astrosample", sample_path)

    def test_slideid_updates_sample_path(self, tmp_path):
        """Test slideid swaps the sample folder name."""
        sample_path = _create_astropath_sample_tree(tmp_path, SAMPLE_ID)

        s = AstroPathMxFSpatialPaths(SAMPLE_ID, sample_path, slideid="pt99")

        assert s.sample == sample_path.with_name("pt99")

    def test_batchid_lookup_from_im3_scan_folder(self, tmp_path):
        """Test batchid lookup from im3/ScanN batch id files."""
        sample_path = _create_astropath_sample_tree(tmp_path, SAMPLE_ID)
        scan = sample_path / "im3" / "Scan2"
        scan.mkdir(parents=True)
        (scan / "batchid.txt").write_text("7")

        batch_dir = tmp_path / "Batch"
        (batch_dir / "MergeConfig_07.csv").touch()

        s = AstroPathMxFSpatialPaths(SAMPLE_ID, sample_path, merge_config=None)

        assert s.batchid == "07"
        assert s.merge_config.name == "MergeConfig_07.csv"

    def test_explicit_batchid_and_merge_config(self, tmp_path):
        """Test explicit batchid/merge_config are respected."""
        sample_path = _create_astropath_sample_tree(tmp_path, SAMPLE_ID)

        s = AstroPathMxFSpatialPaths(
            SAMPLE_ID,
            sample_path,
            batchid=3,
            merge_config="custom_merge.csv",
        )

        assert s.batchid == "03"
        assert s.merge_config == Path("custom_merge.csv")
