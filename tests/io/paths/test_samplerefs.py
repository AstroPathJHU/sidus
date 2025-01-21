"""irrefs tests"""

from pathlib import Path

from sidus.io.paths import SampleSpatialPaths


class TestSampleSpatialPaths:
    """Test SampleSpatialPaths init and updating."""

    def test_init(
        self, sampleid_pt15, sampleid_pt19, sample_path_pt15, sample_path_pt19
    ):
        """
        Test sample paths init, check with alternative sampleids and paths.
        """
        s = SampleSpatialPaths(sampleid_pt15, sample_path_pt15)
        assert s.sampleid == sampleid_pt15
        assert s.sample == Path(sample_path_pt15)
        #
        s = SampleSpatialPaths(sampleid_pt15, sample_path_pt19)
        assert s.sampleid == sampleid_pt15
        assert s.sample == Path(sample_path_pt19)
        #
        s = SampleSpatialPaths(sampleid_pt19, sample_path_pt15)
        assert s.sampleid == sampleid_pt19
        assert s.sample == Path(sample_path_pt15)
        #
        s = SampleSpatialPaths(sampleid_pt19, sample_path_pt19)
        assert s.sampleid == sampleid_pt19
        assert s.sample == Path(sample_path_pt19)

    def test_samplerefs_append(self, sampleid_pt15, sample_path_pt15):
        """
        Test sample append paths.
        """
        s = SampleSpatialPaths(sampleid_pt15, sample_path_pt15)
        new_path = s._append_sample_path(  # pylint: disable=protected-access
            "thing"
        )
        assert Path(sample_path_pt15).joinpath("thing") == new_path
