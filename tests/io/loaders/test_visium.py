"""Tests for loading Visium samples."""

import pytest
from xarray import DataTree

from sidus import io
from sidus.io.loaders.visium import VisiumSample
from sidus.testing import Data, VisiumData
from sidus.testing.test_io import make_visium_sample, write_annotations_csv


class TestLoadVisium:
    """`io.load_visium` and `VisiumSample.load_visium` on a Space Ranger output."""

    def test_holds_annotated_table_image_and_spots_when_loaded(self, tmp_path):
        """A load holds the annotated rna table, the two-scale image, and the spots."""
        make_visium_sample(tmp_path, sampleid=Data.SAMPLEID)
        sample = tmp_path / Data.SAMPLEID
        annotations = sample / "spatial_rna" / "PathAnns.csv"
        write_annotations_csv(annotations, VisiumData.OBS_NAMES)
        sdata = io.load_visium(Data.SAMPLEID, sample, cell_annotations=annotations)
        table = sdata["test_sample_rna"]
        image = sdata["test_sample_image"]
        spots = sdata["test_sample_spots"]

        assert list(sdata.tables) == ["test_sample_rna"]
        assert list(table.obs_names) == ["AAAC-1", "GGGT-1", "TTTA-1"]
        assert list(table.var_names) == ["GeneA", "GeneB"]
        assert table.obs["spot_id"].dtype == int
        assert list(table.obs["pathology_annotations"]) == ["healthy", "diseased", "healthy"]
        assert isinstance(image, DataTree)
        assert list(image) == ["scale0", "scale1"]
        assert list(spots.index) == [0, 1, 2]
        assert list(spots.columns) == ["geometry", "radius"]

    def test_raises_when_spatial_rna_disabled(self, tmp_path):
        """A load without the spatial RNA directory is refused."""
        make_visium_sample(tmp_path, sampleid=Data.SAMPLEID)
        sample = VisiumSample(Data.SAMPLEID, tmp_path / Data.SAMPLEID, spatial_rna=False)

        with pytest.raises(ValueError, match="'spatial_rna' path is required"):
            sample.load_visium()
