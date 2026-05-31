"""irrefs tests."""

from pathlib import Path

import pytest

from sidus.io.paths.sample import SampleSpatialPaths
from sidus.logging.exceptions import InvalidInputPathError

# pylint: disable=protected-access

SAMPLE_PATH_2 = "X:/sample_2"
SAMPLE_PATH_1 = "X:/sample_1"
SAMPLE_ID_1 = "sample_1"
SAMPLE_ID_2 = "sample_2"


class TestSampleSpatialPaths:
    """Tests for SampleSpatialPaths."""

    @pytest.mark.parametrize(
        ("sampleid", "sample_path"),
        [
            pytest.param(
                SAMPLE_ID_1,
                SAMPLE_PATH_1,
                id="sample-1-path-sample-1",
            ),
            pytest.param(
                SAMPLE_ID_1,
                SAMPLE_PATH_2,
                id="sample-1-path-sample-2",
            ),
            pytest.param(
                SAMPLE_ID_2,
                SAMPLE_PATH_1,
                id="sample-2-path-sample-1",
            ),
            pytest.param(
                SAMPLE_ID_2,
                SAMPLE_PATH_2,
                id="sample-2-path-sample-2",
            ),
        ],
    )
    def test_init(self, sampleid, sample_path):
        """Test init with alternative sample IDs and sample paths."""
        s = SampleSpatialPaths(sampleid, sample_path)
        assert s.sampleid == sampleid
        assert s.sample == Path(sample_path)

    def test_init_sampleid_cast_to_str(self):
        """Test sampleid is normalized to string during init."""
        s = SampleSpatialPaths(10, SAMPLE_PATH_1)
        assert s.sampleid == "10"

    def test_init_h5ad_file_defaults_to_none(self):
        """Test h5ad_file default False resolves to None."""
        s = SampleSpatialPaths(SAMPLE_ID_1, SAMPLE_PATH_1)
        assert s.h5ad_file is None

    def test_init_h5ad_file_detected(self, tmp_path):
        """Test h5ad_file is auto-detected when default exists."""
        sample_path = tmp_path / SAMPLE_ID_1
        sample_path.mkdir(parents=True)
        expected = sample_path / "adata.h5ad"
        expected.touch()

        s = SampleSpatialPaths(SAMPLE_ID_1, sample_path, h5ad_file=True)
        assert s.h5ad_file == expected

    def test_init_h5ad_file_as_explicit_path(self):
        """Test explicit h5ad_file path is preserved."""
        s = SampleSpatialPaths(
            SAMPLE_ID_1,
            SAMPLE_PATH_1,
            h5ad_file="custom/sample.h5ad",
        )
        assert s.h5ad_file == Path("custom/sample.h5ad")

    def test_append_sample_path(self):
        """Test sample-level path appending."""
        s = SampleSpatialPaths(SAMPLE_ID_1, SAMPLE_PATH_1)
        new_path = s._append_sample_path("thing")
        assert Path(SAMPLE_PATH_1).joinpath("thing") == new_path

    def test_append_sample_path_with_modality(self):
        """Test append includes modality prefix when set."""
        s = SampleSpatialPaths(
            SAMPLE_ID_1,
            SAMPLE_PATH_1,
            modality="spatial_rna",
        )
        new_path = s._append_sample_path("spatial", "image.png")
        expected = Path(
            SAMPLE_PATH_1,
            "spatial_rna",
            "spatial",
            "image.png",
        )
        assert new_path == expected

    def test_search_on_path_use_dirname(self, tmp_path):
        """Test _search_on_path returns parent path when requested."""
        sample_path = tmp_path / SAMPLE_ID_1
        target = sample_path / "spatial_rna" / "matrix.h5"
        target.parent.mkdir(parents=True)
        target.touch()

        s = SampleSpatialPaths(SAMPLE_ID_1, sample_path)
        result = s._search_on_path(str(sample_path / "**" / "matrix.h5"))
        assert result == target

        result_dir = s._search_on_path(
            str(sample_path / "**" / "matrix.h5"),
            use_dirname=True,
        )
        assert result_dir == target.parent

    def test_validate_element_args(self, tmp_path):
        """Test _validate_element_args behavior for supported input types."""
        sample_path = tmp_path / SAMPLE_ID_1
        spatial_rna_path = sample_path / "spatial_rna"
        spatial_rna_path.mkdir(parents=True)

        s = SampleSpatialPaths(SAMPLE_ID_1, sample_path)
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

    def test_validate_element_args_stops_after_second_default_for_none(
        self, tmp_path
    ):
        """Test None only checks first two defaults by design."""
        sample_path = tmp_path / SAMPLE_ID_1
        sample_path.mkdir(parents=True)
        (sample_path / "third_only").mkdir()

        s = SampleSpatialPaths(SAMPLE_ID_1, sample_path)
        new_path = s._validate_element_args(
            None,
            "first_missing",
            "second_missing",
            "third_only",
        )
        assert new_path is None

    def test_validate_element_args_with_append_to_method(self, tmp_path):
        """Test custom append function is used for default path lookup."""
        sample_path = tmp_path / SAMPLE_ID_1
        alt_root = sample_path / "alt"
        target = alt_root / "thing.txt"
        target.parent.mkdir(parents=True)
        target.touch()

        s = SampleSpatialPaths(SAMPLE_ID_1, sample_path)
        new_path = s._validate_element_args(
            True,  # noqa: FBT003
            "thing.txt",
            append_to_method=lambda p: alt_root / p,
        )
        assert new_path == target
