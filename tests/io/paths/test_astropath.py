"""Tests for AstroPath path references."""

import pytest

from sidus.io.paths.astropath import AstroPathMxFSpatialPaths
from sidus.logging.exceptions import InvalidAstroPathSampleIDError
from sidus.testing import Data
from sidus.testing.test_io import create_astropath_sample_tree


class TestAstroPathMxFSpatialPaths:
    """Tests for AstroPathMxFSpatialPaths."""

    def test_init_with_defaults(self, tmp_path):
        """Test default element lookup on a fake AstroPath tree."""
        sample_path = create_astropath_sample_tree(tmp_path, Data.SAMPLEID_NUM)

        s = AstroPathMxFSpatialPaths(Data.SAMPLEID_NUM, sample_path)

        assert s.sampleid == Data.SAMPLEID_NUM
        assert s.sample == sample_path
        assert s.image == sample_path / "image.zarr"
        assert s.dbload == sample_path / "dbload"
        assert s.annotations == sample_path / f"dbload/{Data.SAMPLEID_NUM}_regions.csv"
        assert s.annotations_metadata == (
            sample_path / f"dbload/{Data.SAMPLEID_NUM}_annotations.csv"
        )
        assert s.fields == sample_path / f"dbload/{Data.SAMPLEID_NUM}_fields.csv"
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
        sample_path = create_astropath_sample_tree(tmp_path, Data.SAMPLEID_NUM)
        slide_path = sample_path.with_name("pt99") / "image.zarr"
        slide_path.parent.mkdir(parents=True)
        slide_path.touch()

        s = AstroPathMxFSpatialPaths(Data.SAMPLEID_NUM, sample_path, slideid="pt99")

        assert s.sample == sample_path.with_name("pt99")

    @pytest.mark.parametrize(
        ("text", "batchid"), [("7", "07"), ("", "01")], ids=["highest-scan", "empty-skipped"]
    )
    def test_batchid_from_top_scan_when_set_and_next_otherwise(self, tmp_path, text, batchid):
        """The highest-numbered scan's batch id file sets the batchid, an empty one skipped."""
        sample_path = create_astropath_sample_tree(tmp_path, Data.SAMPLEID_NUM)
        scan = sample_path / "im3" / "Scan10"
        scan.mkdir()
        (scan / "batchid.txt").write_text(text)
        (tmp_path / "Batch" / f"MergeConfig_{batchid}.csv").touch()

        s = AstroPathMxFSpatialPaths(Data.SAMPLEID_NUM, sample_path, merge_config=None)

        assert s.batchid == batchid
        assert s.merge_config.name == f"MergeConfig_{batchid}.csv"

    def test_explicit_batchid_and_merge_config(self, tmp_path):
        """Test explicit batchid/merge_config are resolved from the sample."""
        sample_path = create_astropath_sample_tree(tmp_path, Data.SAMPLEID_NUM)
        merge_config = sample_path / "custom_merge.csv"
        merge_config.touch()

        s = AstroPathMxFSpatialPaths(
            Data.SAMPLEID_NUM, sample_path, batchid=3, merge_config="custom_merge.csv"
        )

        assert s.batchid == "03"
        assert s.merge_config == merge_config

    def test_cells_table_uses_fallback_when_explicitly_enabled(self, tmp_path):
        """Use the slower AstroPath table format only after an explicit request."""
        sample_path = create_astropath_sample_tree(tmp_path, Data.SAMPLEID_NUM)
        (sample_path / "cells.parquet").unlink()
        fallback_path = sample_path / "inform_data" / "Phenotyped" / "Results" / "Tables"
        fallback_path.mkdir(parents=True)

        s = AstroPathMxFSpatialPaths(Data.SAMPLEID_NUM, sample_path, cells_table=True)

        assert s.cells_table == fallback_path
