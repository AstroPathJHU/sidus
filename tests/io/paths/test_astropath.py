"""Tests for AstroPath path references."""

import pytest

from sidus.io.paths.astropath import AstroPathMxFSpatialPaths
from sidus.logging.exceptions import InvalidAstroPathSampleIDError
from sidus.testing import Data
from sidus.testing.test_io import create_astropath_sample_tree


class TestAstroPathMxFSpatialPaths:
    """An AstroPath sample's elements, batch, and merge config resolve at construction."""

    def test_defaults_resolve_when_tree_holds_default_files(self, tmp_path):
        """Each element, ``dbload`` glob, batchid, and merge config resolves to its default."""
        sample_path = create_astropath_sample_tree(tmp_path, Data.SAMPLEID_NUM)
        metadata = sample_path / f"dbload/{Data.SAMPLEID_NUM}_annotations.csv"

        s = AstroPathMxFSpatialPaths(Data.SAMPLEID_NUM, sample_path)

        assert s.sample == sample_path
        assert s.image == sample_path / "image.zarr"
        assert s.dbload == sample_path / "dbload"
        assert s.annotations == sample_path / f"dbload/{Data.SAMPLEID_NUM}_regions.csv"
        assert s.annotations_metadata == metadata
        assert s.fields == sample_path / f"dbload/{Data.SAMPLEID_NUM}_fields.csv"
        assert s.cells_table == sample_path / "cells.parquet"
        assert s.cells_boundaries == sample_path / "cells_boundaries.parquet"
        assert s.batchid == "01"
        assert s.merge_config.name == "MergeConfig_01.csv"

    def test_raises_when_sampleid_not_numeric(self, tmp_path):
        """An AstroPath sample ID must be convertible to an integer."""
        sample_path = tmp_path / "test_astrosample"
        sample_path.mkdir(parents=True)

        with pytest.raises(InvalidAstroPathSampleIDError, match="convertable to integer"):
            AstroPathMxFSpatialPaths("test_astrosample", sample_path)

    def test_sample_is_slide_folder_when_slideid_given(self, tmp_path):
        """A slide ID swaps the sample folder's name, and the elements resolve under it."""
        sample_path = create_astropath_sample_tree(tmp_path, Data.SAMPLEID_NUM)
        slide_path = sample_path.with_name("pt99")
        (slide_path / "image.zarr").mkdir(parents=True)

        s = AstroPathMxFSpatialPaths(Data.SAMPLEID_NUM, sample_path, slideid="pt99")

        assert s.sample == slide_path
        assert s.image == slide_path / "image.zarr"

    @pytest.mark.parametrize(
        ("text", "arg", "batchid"),
        [("7", None, "07"), ("", None, "01"), ("7", 3, "03")],
        ids=["highest-scan", "empty-skipped", "explicit"],
    )
    def test_batchid_is_arg_when_given_and_scan_otherwise(self, tmp_path, text, arg, batchid):
        """A given batchid wins, else the highest scan's non-empty batch id file sets it."""
        sample_path = create_astropath_sample_tree(tmp_path, Data.SAMPLEID_NUM)
        scan = sample_path / "im3" / "Scan10"
        scan.mkdir()
        (scan / "batchid.txt").write_text(text)
        (tmp_path / "Batch" / f"MergeConfig_{batchid}.csv").touch()

        s = AstroPathMxFSpatialPaths(Data.SAMPLEID_NUM, sample_path, batchid=arg)

        assert s.batchid == batchid
        assert s.merge_config.name == f"MergeConfig_{batchid}.csv"

    def test_cells_table_uses_fallback_when_explicitly_enabled(self, tmp_path):
        """Use the slower AstroPath table format only after an explicit request."""
        sample_path = create_astropath_sample_tree(tmp_path, Data.SAMPLEID_NUM)
        (sample_path / "cells.parquet").unlink()
        fallback_path = sample_path / "inform_data" / "Phenotyped" / "Results" / "Tables"
        fallback_path.mkdir(parents=True)

        s = AstroPathMxFSpatialPaths(Data.SAMPLEID_NUM, sample_path, cells_table=True)

        assert s.cells_table == fallback_path
