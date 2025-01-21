"""irrefs tests"""

from pathlib import Path

from sidus.io.paths import ProjectSpatialPaths


class TestIRSpatialPaths:
    """Test VisiumSpatialPaths init and updating."""

    def test_init(self):
        """
        Test ir paths on init with sampleid and sample_path.
        """
        s = ProjectSpatialPaths(project_path="c:/")
        assert s.project == Path("c:/")
        assert s.samples == Path("c:/", "samples.csv")
        #
        s = ProjectSpatialPaths(samples_csv_path="c:/samples.csv")
        assert s.project == Path("c:/")
        assert s.samples == Path("c:/", "samples.csv")
