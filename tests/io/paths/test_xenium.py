"""Tests for Xenium path references."""

from pathlib import Path

from sidus.io.paths.xenium import XeniumSpatialPaths
from sidus.shared._constants import XeniumCONST

SAMPLE_ID = "sample_1"


def _create_xenium_tree(tmp_path: Path, sampleid: str) -> Path:
    """Create a fake Xenium sample tree."""
    sample_path = tmp_path / sampleid
    spatial_rna = sample_path / XeniumCONST.SPATIAL_RNA_SPEC
    spatial_rna.mkdir(parents=True)

    (spatial_rna / XeniumCONST.CELLS_BOUNDARIES_SPEC).touch()
    (spatial_rna / XeniumCONST.NUCLEUS_BOUNDARIES_SPEC).touch()
    (spatial_rna / XeniumCONST.TRANSCRIPTS_SPEC).touch()

    return sample_path


class TestXeniumSpatialPaths:
    """Tests for XeniumSpatialPaths."""

    def test_init_defaults(self, tmp_path):
        """Test defaults for Xenium paths and IO kwargs."""
        sample_path = _create_xenium_tree(tmp_path, SAMPLE_ID)

        s = XeniumSpatialPaths(SAMPLE_ID, sample_path)

        assert s.sampleid == SAMPLE_ID
        assert s.sample == sample_path
        assert s.spatial_rna == sample_path / XeniumCONST.SPATIAL_RNA_SPEC
        assert s.cells_boundaries is None
        assert s.nucleus_boundaries is None
        assert s.transcripts is None
        assert s.cells_labels is False
        assert s.nucleus_labels is False
        assert s.cells_table is False
        assert s.create_image_backing is True
        assert s.xenium_sdata == (s.spatial_rna / XeniumCONST.SDATA_ZARR_SPEC)
        assert s.spatial_io_kwargs["morphology_focus"] is True
        assert s.spatial_io_kwargs["aligned_images"] is True

    def test_lookup_boundary_and_transcript_paths(self, tmp_path):
        """Test element path lookup when bool flags are True."""
        sample_path = _create_xenium_tree(tmp_path, SAMPLE_ID)

        s = XeniumSpatialPaths(
            SAMPLE_ID,
            sample_path,
            cells_boundaries=True,
            nucleus_boundaries=True,
            transcripts=True,
        )

        spatial_rna = sample_path / XeniumCONST.SPATIAL_RNA_SPEC
        assert s.cells_boundaries == (
            spatial_rna / XeniumCONST.CELLS_BOUNDARIES_SPEC
        )
        assert s.nucleus_boundaries == (
            spatial_rna / XeniumCONST.NUCLEUS_BOUNDARIES_SPEC
        )
        assert s.transcripts == spatial_rna / XeniumCONST.TRANSCRIPTS_SPEC

    def test_explicit_paths_and_spatial_rna_override(self, tmp_path):
        """Test explicit path values are preserved."""
        sample_path = _create_xenium_tree(tmp_path, SAMPLE_ID)
        custom_spatial = tmp_path / "custom_spatial"
        custom_spatial.mkdir(parents=True)

        s = XeniumSpatialPaths(
            SAMPLE_ID,
            sample_path,
            spatial_rna=custom_spatial,
            cells_boundaries="c.parquet",
            nucleus_boundaries="n.parquet",
            transcripts="t.parquet",
        )

        assert s.spatial_rna == custom_spatial
        assert s.cells_boundaries == Path("c.parquet")
        assert s.nucleus_boundaries == Path("n.parquet")
        assert s.transcripts == Path("t.parquet")

    def test_spatial_io_kwargs_and_labels_model_kwargs(self, tmp_path):
        """Test kwargs wiring for xenium read configuration."""
        sample_path = _create_xenium_tree(tmp_path, SAMPLE_ID)
        imread_kwargs = {"foo": 1}
        image_models_kwargs = {"bar": 2}
        labels_models_kwargs = {"baz": 3}

        s = XeniumSpatialPaths(
            SAMPLE_ID,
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
