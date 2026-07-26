"""Test I/O factories for Xenium data."""

from pathlib import Path

from sidus.shared._constants import PathCONST, XeniumCONST


def _create_xenium_tree(tmp_path: Path, sampleid: str) -> Path:
    """Create a fake Xenium sample tree."""
    sample_path = tmp_path / sampleid
    spatial_rna = sample_path / PathCONST.SPATIAL_RNA
    spatial_rna.mkdir(parents=True)

    (spatial_rna / XeniumCONST.CELLS_BOUNDARIES_SPEC).touch()
    (spatial_rna / XeniumCONST.NUCLEUS_BOUNDARIES_SPEC).touch()
    (spatial_rna / XeniumCONST.TRANSCRIPTS_SPEC).touch()

    return sample_path
