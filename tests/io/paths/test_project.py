"""irrefs tests."""

from pathlib import Path

import pytest

from sidus.io.paths.project import ProjectSpatialPaths
from sidus.shared._constants import PathCONST


class TestProjectSpatialPaths:
    """Tests for ProjectSpatialPaths."""

    @pytest.fixture(autouse=True)
    def setup_method(self, tmp_path):
        """Setup for each test method."""
        samples_path = Path(tmp_path / "samples.csv")
        samples_path.touch()
        #
        subdir_path = Path(tmp_path / "subdir")
        subdir_path.mkdir()

    @pytest.mark.parametrize(
        ("input_paths", "output_paths"),
        [
            pytest.param(("", None), ("", "samples.csv"), id="project-only"),
            pytest.param((None, "samples.csv"), ("", "samples.csv"), id="samples-only"),
            pytest.param(
                ("subdir", "samples.csv"), ("subdir", "samples.csv"), id="samples-path"
            ),
            pytest.param((None, None), (None, None), id="both-none"),
        ],
    )
    def test_init(
        self,
        tmp_path: Path,
        input_paths: tuple[str | None, str | None],
        output_paths: tuple[str | None, str | None],
    ):
        """Test project/sample path resolution and defaults."""
        input_paths = [None if i is None else Path(tmp_path, i) for i in input_paths]
        output_paths = [None if o is None else Path(tmp_path, o) for o in output_paths]
        #
        s = ProjectSpatialPaths(*input_paths)
        #
        assert s.project == output_paths[0]
        assert s.samples == output_paths[1]

    def test_append_project_path(self, tmp_path):
        """Test append_project_path helper method."""
        s = ProjectSpatialPaths(project_path=tmp_path)
        assert s.append_project_path("sample_1") == Path(tmp_path, "sample_1")

    def test_project_kwargs_are_retained(self, tmp_path):
        """Test extra kwargs are stored as project_kwargs."""
        s = ProjectSpatialPaths(project_path=tmp_path, modality="visium", merge_tables=True)
        assert s.project_kwargs == {"modality": "visium", "merge_tables": True}

    def test_samples_default_uses_project_constant(self, tmp_path):
        """Test default samples file comes from PathCONST.SAMPLES_SPEC."""
        s = ProjectSpatialPaths(project_path=tmp_path)
        assert s.samples == Path(tmp_path, PathCONST.SAMPLES_SPEC)
