"""tests for path methods"""

import pytest

from sidus import io

from ..._helpers_tests import create_astropath_sample


class TestLoadAstroPath:
    """Tests for `io.load_astropath`."""

    @pytest.mark.parametrize("sampleid", [1, "1"])
    @pytest.mark.parametrize("slideid", [None, "sampleid_1"])
    @pytest.mark.parametrize("test_path", ["sampleid", "slideid"])
    def test_astropath_load(self, tmp_path, sampleid, slideid, test_path):
        """Load an astropath sample from a generated layout."""
        # create sample without cells so only annotations are present by default
        if test_path == "sampleid" or slideid is None:
            sample_path = create_astropath_sample(
                tmp_path, str(sampleid), cells=False, dbload=True
            )
        else:
            sample_path = create_astropath_sample(
                tmp_path, slideid, cells=False, dbload=True
            )

        spatialobj = io.load_astropath(sampleid, sample_path, slideid=slideid)

        # element-wise checks: no tables, one annotation shape, no points
        assert len(spatialobj.tables) == 0
        assert len(spatialobj.points) == 0
        #
        if test_path == "sampleid" and slideid is not None:
            assert "sampleid_1_annotations" not in spatialobj.shapes
        else:
            assert len(spatialobj.shapes) == 1
            assert spatialobj["sampleid_1_annotations"].shape == (2, 11)

    @pytest.mark.parametrize("merge_config", [False, True])
    @pytest.mark.parametrize("cells_table", [False, True])
    @pytest.mark.parametrize("cells_boundaries", [False, True])
    def test_astropath_load_cells(
        self, tmp_path, merge_config, cells_table, cells_boundaries
    ):
        """Load an astropath sample with different cell/table options."""
        sample_path = create_astropath_sample(
            tmp_path, "1", cells=True, dbload=True
        )
        spatialobj = io.load_astropath(
            1,
            sample_path,
            merge_config=merge_config,
            cells_table=cells_table,
            cells_boundaries=cells_boundaries,
        )

        assert spatialobj["sampleid_1_annotations"].shape == (2, 11)
        #
        if cells_table and merge_config:
            assert "sampleid_1_mIF" in spatialobj.tables
            assert spatialobj["sampleid_1_mIF"].shape == (5, 7)
            #
            assert "sampleid_1_cells_positions" in spatialobj.points
            assert spatialobj["sampleid_1_cells_positions"].compute().shape == (
                5,
                4,
            )
        else:
            assert "sampleid_1_mIF" not in spatialobj.tables
        #
        if cells_boundaries:
            assert "sampleid_1_cells_boundaries" in spatialobj.shapes
            assert spatialobj["sampleid_1_cells_boundaries"].shape == (5, 2)
        else:
            assert "sampleid_1_cells_boundaries" not in spatialobj.shapes

    # def test_load_astropath_image(tmp_path, mocker, image_cyx):
    #    """Test image loading by mocking the image reader.
    #
    #    The image reader is mocked to return `image_cyx`.
    #    """
    #    sample_path = create_astropath_sample(tmp_path, "1")
    #    _ = mocker.patch(
    #        "sidus.io.loaders.astropath._read_as_spatialdata_image",
    #        return_value=image_cyx,
    #    )
    #    spatialobj = io.load_astropath(1, sample_path)
    #    assert "sampleid_1_images" in spatialobj.images

    def test_astropath_load_inform_cells(self, datafiles, sampleid_astropath):
        """Cells table loads correctly for mIF samples."""
        sample_path = datafiles / sampleid_astropath

        spatialobj = io.load_astropath(
            1,
            sample_path,
            slideid=sampleid_astropath,
            image=True,
            cells_table=True,
            cells_boundaries=True,
        )

        assert "sampleid_1_mIF" in spatialobj.tables
        assert spatialobj["sampleid_1_mIF"].shape == (40020, 7)
