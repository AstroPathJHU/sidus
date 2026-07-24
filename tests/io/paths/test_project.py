"""irrefs tests."""

from pathlib import Path

import pytest

from sidus.io.paths.project import ProjectSpatialPaths
from sidus.shared._constants import PCONST


class TestProjectSpatialPaths:
    """Tests for ProjectSpatialPaths."""

    @pytest.mark.parametrize(
        ("project_path", "samples_csv_path", "expected_project", "expected_samples"),
        [
            pytest.param("c:/", None, "c:/", "c:/samples.csv", id="project-only"),
            pytest.param(None, "c:/samples.csv", "c:/", "c:/samples.csv", id="samples-only"),
            pytest.param(
                "d:/project", "c:/samples.csv", "d:/project", "c:/samples.csv", id="samples-path"
            ),
            pytest.param(None, None, None, None, id="both-none"),
        ],
    )
    def test_init(self, project_path, samples_csv_path, expected_project, expected_samples):
        """Test project/sample path resolution and defaults."""
        s = ProjectSpatialPaths(project_path=project_path, samples_csv_path=samples_csv_path)
        expected_project = None if expected_project is None else Path(expected_project)
        assert s.project == expected_project
        expected_samples = None if expected_samples is None else Path(expected_samples)
        assert s.samples == expected_samples

    def test_append_project_path(self):
        """Test append_project_path helper method."""
        s = ProjectSpatialPaths(project_path="c:/")
        assert s.append_project_path("sample_1") == Path("c:/", "sample_1")

    def test_project_kwargs_are_retained(self):
        """Test extra kwargs are stored as project_kwargs."""
        s = ProjectSpatialPaths(project_path="c:/project", modality="visium", merge_tables=True)
        assert s.project_kwargs == {"modality": "visium", "merge_tables": True}

    def test_samples_default_uses_project_constant(self):
        """Test default samples file comes from PCONST.SAMPLES_SPEC."""
        s = ProjectSpatialPaths(project_path="c:/project")
        assert s.samples == Path("c:/project", PCONST.SAMPLES_SPEC)
