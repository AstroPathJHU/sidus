"""Tests for project-level path references."""

import pytest

from sidus.io.paths.project import ProjectSpatialPaths


class TestProjectSpatialPaths:
    """The project folder and its samples file resolve from either input."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        """A project folder holding ``samples.csv`` and a ``subdir`` folder."""
        (tmp_path / "samples.csv").touch()
        (tmp_path / "subdir").mkdir()

    @pytest.mark.parametrize(
        ("given", "project"),
        [
            ({"project_path": ""}, ""),
            ({"samples_csv_path": "samples.csv"}, ""),
            ({"project_path": "subdir", "samples_csv_path": "samples.csv"}, "subdir"),
        ],
        ids=["project-only", "samples-only", "both"],
    )
    def test_paths_resolve_when_given_either_or_both(self, tmp_path, given, project):
        """Each path resolves as given, or defaults from the other input when absent."""
        s = ProjectSpatialPaths(**{key: tmp_path / value for key, value in given.items()})

        assert s.project == tmp_path / project
        assert s.samples == tmp_path / "samples.csv"

    def test_paths_are_none_when_given_neither(self):
        """Without a project or a samples file both paths are ``None``."""
        s = ProjectSpatialPaths()

        assert s.project is None
        assert s.samples is None

    def test_appends_to_project_and_keeps_kwargs_when_given_extra_keywords(self, tmp_path):
        """``append_project_path`` joins onto the project and extra keywords are kept."""
        s = ProjectSpatialPaths(project_path=tmp_path, modality="visium", merge_tables=True)

        assert s.append_project_path("sample_1") == tmp_path / "sample_1"
        assert s.project_kwargs == {"modality": "visium", "merge_tables": True}
