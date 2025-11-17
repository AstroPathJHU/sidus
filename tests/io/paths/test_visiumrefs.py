"""visisum tests"""

from pathlib import Path

from sidus.io.paths import VisiumSpatialPaths


class TestVisiumSpatialPaths:
    """Test VisiumSpatialPaths init and updating."""

    def test_init(self, sampleid_pt15, datafiles):
        """
        Test visium paths on init with sampleid and sample_path.
        """
        sample_path = datafiles / sampleid_pt15
        s = VisiumSpatialPaths(sampleid_pt15, sample_path)
        assert s.sampleid == sampleid_pt15
        assert s.sample == Path(sample_path)
        assert s.spatial_rna == Path(sample_path, "spatial_rna")
        assert s.counts_file == "filtered_feature_bc_matrix.h5"
        assert s.spaceranger_spatial == Path.joinpath(s.spatial_rna, "spatial")
        assert s.tissue_positions_list == Path.joinpath(
            s.spatial_rna, "spatial", "tissue_positions_list.csv"
        )

    def test_init_rna_spatial_path(self, sampleid_pt15, datafiles):
        """
        Test visium paths on init with sampleid, sample_path, rna_spatial_path.
        """
        # with spatial_rna_path
        sample_path = datafiles / sampleid_pt15
        s = VisiumSpatialPaths(
            sampleid_pt15, sample_path, spatial_rna="spatial_rna_2"
        )
        assert s.sampleid == sampleid_pt15
        assert s.sample == Path(sample_path)
        assert s.spatial_rna == Path("spatial_rna_2")
        assert s.spaceranger_spatial == Path.joinpath(s.spatial_rna, "spatial")

    def test_init_counts_file(self, sampleid_pt15, datafiles):
        """
        Test visium paths on init with counts_file input.
        """
        sample_path = datafiles / sampleid_pt15
        #
        s = VisiumSpatialPaths(
            sampleid_pt15,
            sample_path,
            counts_file="filtered_feature_bc_matrix_2.h5",
        )
        #
        assert s.counts_file == Path("filtered_feature_bc_matrix_2.h5")
        #
        s = VisiumSpatialPaths(
            sampleid_pt15, sampleid_pt15, counts_file="matrix"
        )
        #
        assert s.counts_file == "matrix.mtx"

    def test_spatial_rna_none(self, sampleid_pt15, datafiles):
        """
        Test visium paths on init with counts_file input.
        """
        sample_path = datafiles / sampleid_pt15
        #
        s = VisiumSpatialPaths(sampleid_pt15, sample_path, spatial_rna=False)
        #
        assert s.spatial_rna is None

    def test_spatial_rna_as_base(self, sampleid_pt15, datafiles):
        """
        Test visium paths on init with counts_file input.
        """
        sample_path = datafiles / sampleid_pt15 / "spatial_rna"
        #
        s = VisiumSpatialPaths(sampleid_pt15, sample_path)
        #
        assert s.spatial_rna == sample_path
