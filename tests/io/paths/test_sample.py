"""irrefs tests."""

from pathlib import Path

import pytest

from sidus.io.paths.sample import SampleSpatialPaths
from sidus.logging.exceptions import InvalidInputPathError
from tests._data import Data

# pylint: disable=protected-access


class TestSampleSpatialPaths:
    """Tests for SampleSpatialPaths."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        """Setup a temporary sample path for testing."""
        self.tmp_path = tmp_path
        self.sample_path = tmp_path / Data.SAMPLEID
        self.sample_path.mkdir(parents=True)
        (self.sample_path / "spatial_rna").mkdir()
        (self.sample_path / "spatial_rna" / "matrix.h5").touch()

    def test_init(self, tmp_path):
        """Test init with alternative sample IDs and sample paths."""
        s = SampleSpatialPaths(Data.SAMPLEID, tmp_path / Data.SAMPLEID)
        assert s.sampleid == Data.SAMPLEID
        assert s.sample == tmp_path / Data.SAMPLEID

    def test_init_sampleid_cast_to_str(self, tmp_path):
        """Test sampleid is normalized to string during init."""
        sample_path = tmp_path / "10"
        sample_path.mkdir(parents=True)
        s = SampleSpatialPaths(10, tmp_path / "10")
        assert s.sampleid == "10"

    def test_init_h5ad_file(self, tmp_path):
        """Test h5ad_file default False resolves to None."""
        s = SampleSpatialPaths(Data.SAMPLEID, tmp_path / Data.SAMPLEID)
        assert s.h5ad_file is None

        expected = tmp_path / Data.SAMPLEID / "adata.h5ad"
        expected.touch()

        s = SampleSpatialPaths(Data.SAMPLEID, tmp_path / Data.SAMPLEID, h5ad_file=True)
        assert s.h5ad_file == expected

    def test_init_h5ad_file_as_explicit_path(self, tmp_path):
        """Test explicit h5ad_file path is preserved."""
        s = SampleSpatialPaths(
            Data.SAMPLEID, tmp_path / Data.SAMPLEID, h5ad_file="custom/sample.h5ad"
        )
        assert s.h5ad_file == Path("custom/sample.h5ad")

    def test_append_sample_path(self, tmp_path):
        """Test sample-level path appending."""
        s = SampleSpatialPaths(Data.SAMPLEID, tmp_path / Data.SAMPLEID)
        new_path = s._append_sample_path("thing")
        assert Path(tmp_path / Data.SAMPLEID).joinpath("thing") == new_path

    def test_append_sample_path_with_modality(self, tmp_path):
        """Test append includes modality prefix when set."""
        s = SampleSpatialPaths(Data.SAMPLEID, tmp_path / Data.SAMPLEID, modality="spatial_rna")
        new_path = s._append_sample_path("spatial", "image.png")
        expected = Path(tmp_path / Data.SAMPLEID, "spatial_rna", "spatial", "image.png")
        assert new_path == expected

    def test_search_on_path_use_dirname(self, tmp_path):
        """Test _search_on_path returns parent path when requested."""
        sample_path = tmp_path / Data.SAMPLEID
        target = sample_path / "spatial_rna" / "matrix.h5"

        s = SampleSpatialPaths(Data.SAMPLEID, sample_path)
        result = s._search_on_path(str(sample_path / "**" / "matrix.h5"))
        assert result == target

        result_dir = s._search_on_path(str(sample_path / "**" / "matrix.h5"), use_dirname=True)
        assert result_dir == target.parent

    def test_validate_element_args(self, tmp_path):
        """Test _validate_element_args behavior for supported input types."""
        sample_path = tmp_path / Data.SAMPLEID
        spatial_rna_path = sample_path / "spatial_rna"

        s = SampleSpatialPaths(Data.SAMPLEID, sample_path)
        spatial_rna_path = Path.joinpath(sample_path, "spatial_rna")
        # None input, should find default
        new_path = s._validate_element_args(None, "spatial_rna")
        assert spatial_rna_path == new_path
        # boolean True input, should find default
        new_path = s._validate_element_args(True, "spatial_rna")  # noqa: FBT003
        assert spatial_rna_path == new_path
        # boolean False input, should return None
        new_path = s._validate_element_args(
            False,  # noqa: FBT003
            "spatial_rna",
        )
        assert new_path is None
        # string input, should return Path of string
        new_path = s._validate_element_args("a/b/c", "spatial_rna")
        assert Path("a/b/c") == new_path
        # Path input, should return Path input
        new_path = s._validate_element_args(Path("a/b/c"), "spatial_rna")
        assert Path("a/b/c") == new_path
        # None input, with 2 defaults, should find first default
        new_path = s._validate_element_args(None, "spatial_rna", "other_path")
        assert spatial_rna_path == new_path
        # None input, 2 defaults, first default does not exist, find second
        new_path = s._validate_element_args(None, "other_path2", "spatial_rna")
        assert spatial_rna_path == new_path
        # None input, 2 defaults, neither exists; should return None
        new_path = s._validate_element_args(None, "other_path2", "other_path3")
        assert new_path is None
        # invalid input type should raise InvalidInputPathError
        with pytest.raises(InvalidInputPathError):
            s._validate_element_args(3.4, "spatial_rna")

    def test_validate_element_args_stops_after_second_default_for_none(self, tmp_path):
        """Test None only checks first two defaults by design."""
        sample_path = tmp_path / Data.SAMPLEID

        (sample_path / "third_only").mkdir()

        s = SampleSpatialPaths(Data.SAMPLEID, sample_path)
        new_path = s._validate_element_args(None, "first_missing", "second_missing", "third_only")
        assert new_path is None

    def test_validate_element_args_with_append_to_method(self, tmp_path):
        """Test custom append function is used for default path lookup."""
        sample_path = tmp_path / Data.SAMPLEID
        alt_root = sample_path / "alt"
        target = alt_root / "thing.txt"
        target.parent.mkdir(parents=True)
        target.touch()

        s = SampleSpatialPaths(Data.SAMPLEID, sample_path)
        new_path = s._validate_element_args(
            True,  # noqa: FBT003
            "thing.txt",
            append_to_method=lambda p: alt_root / p,
        )
        assert new_path == target
