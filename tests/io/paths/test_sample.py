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
        # pylint: disable=attribute-defined-outside-init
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
        """Test explicit h5ad_file paths are resolved from the sample."""
        expected = tmp_path / Data.SAMPLEID / "custom" / "sample.h5ad"
        expected.parent.mkdir()
        expected.touch()
        s = SampleSpatialPaths(
            Data.SAMPLEID, tmp_path / Data.SAMPLEID, h5ad_file="custom/sample.h5ad"
        )
        assert s.h5ad_file == expected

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
        new_path = s._validate_element_args(defaults=("spatial_rna",))
        assert spatial_rna_path == new_path
        # boolean True input, should find default
        new_path = s._validate_element_args(input_path=True, defaults=("spatial_rna",))
        assert spatial_rna_path == new_path
        # boolean False input, should skip lookup
        new_path = s._validate_element_args(input_path=False, defaults=("spatial_rna",))
        assert new_path is None
        # None input, with multiple preferred paths, should find first matching path
        new_path = s._validate_element_args(
            defaults=("spatial_rna", "other_path2"), input_path="spatial_rna"
        )
        assert spatial_rna_path == new_path
        # None input ignores the fallback paths
        new_path = s._validate_element_args(
            defaults=("other_path2",), fallbacks=("spatial_rna",)
        )
        assert new_path is None
        # True input searches fallback paths after preferred paths
        new_path = s._validate_element_args(
            input_path=True, defaults=("other_path2",), fallbacks=("spatial_rna",)
        )
        assert spatial_rna_path == new_path
        # invalid input type should raise InvalidInputPathError
        with pytest.raises(InvalidInputPathError):
            s._validate_element_args(input_path=3.4, defaults=("spatial_rna",))

    def test_validate_element_args_raises_when_true_has_no_match(self, tmp_path):
        """Require a matching candidate when an element is explicitly enabled."""
        sample_path = tmp_path / Data.SAMPLEID
        s = SampleSpatialPaths(Data.SAMPLEID, sample_path)
        with pytest.raises(FileNotFoundError, match="test_sample"):
            s._validate_element_args(
                input_path=True, defaults=("first_missing",), fallbacks=("second_missing",)
            )

    def test_validate_element_args_resolves_explicit_path_from_sample(self, tmp_path):
        """Resolve an explicit relative element path from the sample directory."""
        sample_path = tmp_path / Data.SAMPLEID
        target = sample_path / "custom" / "adata.h5ad"
        target.parent.mkdir()
        target.touch()
        s = SampleSpatialPaths(Data.SAMPLEID, sample_path)

        result = s._validate_element_args(input_path="custom/adata.h5ad", defaults=())

        assert result == target
