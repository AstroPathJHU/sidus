"""Tests for sample-level path references."""

import pytest

from sidus.io.paths.sample import SampleSpatialPaths
from sidus.logging.exceptions import ElementPathNotFoundError, InvalidInputPathError
from sidus.testing import Data

# pylint: disable=protected-access


class TestSampleSpatialPaths:
    """A sample's identifier, folder, and element flags resolve at construction."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        """A sample folder holding ``spatial_rna/matrix.h5``."""
        # pylint: disable=attribute-defined-outside-init
        self.sample_path = tmp_path / Data.SAMPLEID
        self.sample_path.mkdir(parents=True)
        (self.sample_path / "spatial_rna").mkdir()
        (self.sample_path / "spatial_rna" / "matrix.h5").touch()

    def test_keeps_sampleid_as_str_and_sample_when_given_int_id(self):
        """An int sample ID is kept as a str and the sample folder is resolved."""
        s = SampleSpatialPaths(10, self.sample_path)

        assert s.sampleid == "10"
        assert s.sample == self.sample_path

    def test_h5ad_file_resolves_when_on_or_path_and_is_none_otherwise(self):
        """``h5ad_file`` is off by default, finds ``adata.h5ad``, or resolves a path."""
        (self.sample_path / "adata.h5ad").touch()
        (self.sample_path / "custom").mkdir()
        (self.sample_path / "custom" / "a.h5ad").touch()

        off = SampleSpatialPaths(Data.SAMPLEID, self.sample_path)
        on = SampleSpatialPaths(Data.SAMPLEID, self.sample_path, h5ad_file=True)
        given = SampleSpatialPaths(Data.SAMPLEID, self.sample_path, h5ad_file="custom/a.h5ad")

        assert off.h5ad_file is None
        assert on.h5ad_file == self.sample_path / "adata.h5ad"
        assert given.h5ad_file == self.sample_path / "custom" / "a.h5ad"

    def test_element_defaults_sit_under_modality_when_modality_set(self):
        """A modality prefixes every default element path under the sample."""
        (self.sample_path / "spatial_rna" / "adata.h5ad").touch()

        s = SampleSpatialPaths(Data.SAMPLEID, self.sample_path, "spatial_rna", h5ad_file=True)

        assert s.h5ad_file == self.sample_path / "spatial_rna" / "adata.h5ad"

    def test_search_returns_file_or_its_folder_when_glob_is_recursive(self):
        """A ``**`` glob finds the nested file, or its folder with ``use_dirname``."""
        target = self.sample_path / "spatial_rna" / "matrix.h5"
        pattern = str(self.sample_path / "**" / "matrix.h5")

        s = SampleSpatialPaths(Data.SAMPLEID, self.sample_path)

        assert s._search_on_path(pattern) == target
        assert s._search_on_path(pattern, use_dirname=True) == target.parent

    def test_validate_element_args_resolves_when_given_each_input_form(self):
        """None searches defaults, True adds fallbacks, False skips, and a path resolves."""
        spatial_rna_path = self.sample_path / "spatial_rna"

        s = SampleSpatialPaths(Data.SAMPLEID, self.sample_path)

        # None input, should find default
        new_path = s._validate_element_args(defaults=("spatial_rna",))
        assert spatial_rna_path == new_path
        # boolean True input, should find default
        new_path = s._validate_element_args(input_path=True, defaults=("spatial_rna",))
        assert spatial_rna_path == new_path
        # boolean False input, should skip lookup
        new_path = s._validate_element_args(input_path=False, defaults=("spatial_rna",))
        assert new_path is None
        # explicit path input resolves against the sample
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
        with pytest.raises(InvalidInputPathError, match="Invalid input path"):
            s._validate_element_args(input_path=3.4, defaults=("spatial_rna",))

    def test_validate_element_args_raises_when_true_has_no_match(self):
        """Require a matching candidate when an element is explicitly enabled."""
        s = SampleSpatialPaths(Data.SAMPLEID, self.sample_path)

        with pytest.raises(ElementPathNotFoundError, match="could not be found"):
            s._validate_element_args(
                input_path=True, defaults=("first_missing",), fallbacks=("second_missing",)
            )

    def test_validate_element_args_resolves_from_sample_when_path_relative(self):
        """Resolve an explicit relative element path from the sample directory."""
        target = self.sample_path / "custom" / "adata.h5ad"
        target.parent.mkdir()
        target.touch()
        s = SampleSpatialPaths(Data.SAMPLEID, self.sample_path)

        result = s._validate_element_args(input_path="custom/adata.h5ad", defaults=())

        assert result == target
