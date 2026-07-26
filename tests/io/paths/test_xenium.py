"""Tests for Xenium path references."""

from sidus.io.paths.xenium import XeniumSpatialPaths
from sidus.shared._constants import XeniumCONST
from sidus.shared._constants.pathconst import PathCONST
from tests._data import Data
from tests.io._test_io_factories._xenium import _create_xenium_tree


class TestXeniumSpatialPaths:
    """Tests for XeniumSpatialPaths."""

    def test_init_defaults(self, tmp_path):
        """Test defaults for Xenium paths and IO kwargs."""
        sample_path = _create_xenium_tree(tmp_path, Data.SAMPLEID)

        s = XeniumSpatialPaths(Data.SAMPLEID, sample_path)

        assert s.sampleid == Data.SAMPLEID
        assert s.sample == sample_path
        assert s.spatial_rna == sample_path / PathCONST.SPATIAL_RNA
        assert s.cells_boundaries is None
        assert s.nucleus_boundaries is None
        assert s.transcripts is None
        assert s.cells_labels is False
        assert s.nucleus_labels is False
        assert s.cells_table is False
        assert s.create_image_backing is True
        assert s.xenium_sdata == (s.spatial_rna / XeniumCONST.SDATA_ZARR_STORE)
        assert s.spatial_io_kwargs["morphology_focus"] is True
        assert s.spatial_io_kwargs["aligned_images"] is True

    def test_lookup_boundary_and_transcript_paths(self, tmp_path):
        """Test element path lookup when bool flags are True."""
        sample_path = _create_xenium_tree(tmp_path, Data.SAMPLEID)

        s = XeniumSpatialPaths(
            Data.SAMPLEID,
            sample_path,
            cells_boundaries=True,
            nucleus_boundaries=True,
            transcripts=True,
        )

        spatial_rna = sample_path / PathCONST.SPATIAL_RNA
        assert s.cells_boundaries == (spatial_rna / XeniumCONST.CELLS_BOUNDARIES_SPEC)
        assert s.nucleus_boundaries == (spatial_rna / XeniumCONST.NUCLEUS_BOUNDARIES_SPEC)
        assert s.transcripts == spatial_rna / XeniumCONST.TRANSCRIPTS_SPEC

    def test_explicit_paths_and_spatial_rna_override(self, tmp_path):
        """Test explicit path values are resolved from the sample rna path."""
        sample_path = _create_xenium_tree(tmp_path, Data.SAMPLEID)
        custom_spatial = tmp_path / "custom_spatial"
        custom_spatial.mkdir(parents=True)
        cells_boundaries = sample_path / "c.parquet"
        nucleus_boundaries = sample_path / "n.parquet"
        transcripts = sample_path / "t.parquet"
        cells_boundaries.touch()
        nucleus_boundaries.touch()
        transcripts.touch()

        s = XeniumSpatialPaths(
            Data.SAMPLEID,
            sample_path,
            spatial_rna=custom_spatial,
            cells_boundaries="c.parquet",
            nucleus_boundaries="n.parquet",
            transcripts="t.parquet",
        )

        assert s.spatial_rna == custom_spatial
        assert s.cells_boundaries == cells_boundaries
        assert s.nucleus_boundaries == nucleus_boundaries
        assert s.transcripts == transcripts

    def test_spatial_io_kwargs_and_labels_model_kwargs(self, tmp_path):
        """Test kwargs wiring for xenium read configuration."""
        sample_path = _create_xenium_tree(tmp_path, Data.SAMPLEID)
        imread_kwargs = {"foo": 1}
        image_models_kwargs = {"bar": 2}
        labels_models_kwargs = {"baz": 3}

        s = XeniumSpatialPaths(
            Data.SAMPLEID,
            sample_path,
            morphology_focus=False,
            aligned_images=False,
            imread_kwargs=imread_kwargs,
            image_models_kwargs=image_models_kwargs,
            labels_models_kwargs=labels_models_kwargs,
            create_image_backing=False,
            cells_labels=True,
            nucleus_labels=True,
            cells_table=True,
        )

        assert s.spatial_io_kwargs == {
            "morphology_focus": False,
            "aligned_images": False,
            "imread_kwargs": imread_kwargs,
            "image_models_kwargs": image_models_kwargs,
        }
        assert s.labels_models_kwargs == labels_models_kwargs
        assert s.create_image_backing is False
        assert s.cells_labels is True
        assert s.nucleus_labels is True
        assert s.cells_table is True
