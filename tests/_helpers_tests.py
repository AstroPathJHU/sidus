# pylint: skip-file

"""my conftest"""

import awkward as ak
import numpy as np
from spatialdata_io import visium as visum_rna_io
from warnings import catch_warnings, simplefilter

from sidus.tools import update_sidus_attrs
from sidus import io
from sidus import externals as ext
from sidus.shared._constants import MODALITYCONST, SpatialDataCONST


def load_rna_sdata(sampleid, files):
    """A spatial data object for pt15"""
    sample_path = files / sampleid
    #
    with catch_warnings():
        simplefilter("ignore")
        sdata = visum_rna_io(
            path=sample_path / "spatial_rna", dataset_id=sampleid
        )
    #
    return update_sidus_attrs(
        sdata,
        table_key=SpatialDataCONST.TABLE_ID,
        datatype_key=MODALITYCONST.RNA_DATATYPE,
        modality_key=MODALITYCONST.VISIUM_MODALITY_ID,
        merged_key=MODALITYCONST.RNA_MERGED_KEY,
        sampleid=sampleid,
    )


def load_astropath_plotting_sdata(sid, dfiles):
    """Load astropath sdata object"""
    sample_path = dfiles / sid
    spatialobj = io.load_astropath(
        1,
        sample_path,
        slideid=sid,
        image=True,
        cells_table=True,
        cells_boundaries=True,
    )
    return spatialobj


def preprocessed_sample(
    sampleid,
    datafiles,
    dummy_categories=False,
    dummy_copy=False,
    rank_groups=False,
    awkward_array=False,
):
    """
    Load and preprocess the visium sample
    """
    sample_path = datafiles / sampleid
    sample = io.load_visium(sampleid, sample_path, datatype="rna")
    ext.preprocess(sample)
    #
    sample_name = f"{sampleid}_rna"
    rng = np.random.default_rng(seed=42)
    #
    if dummy_copy:
        sample["dummy"] = sample[sample_name].copy()
    #
    if dummy_categories:
        cat_1 = ["Cat", "Dog", "Hamster", "Rabbit"]
        cat_2 = ["A", "B"]
        #
        _sample_1 = rng.choice(cat_1, len(sample[sample_name].obs.index))
        _sample_2 = rng.choice(cat_2, len(sample[sample_name].obs.index))
        #
        sample[sample_name].obs["cat_1"] = _sample_1
        sample[sample_name].obs["cat_2"] = _sample_2
    #
    if rank_groups:
        ext.basic_scanpy(sample)
        ext.cluster_leiden(sample)
        ext.rank_groups_and_get_dendrogram(sample)
    #
    if awkward_array:
        cat_1 = ["A", "B", "C", "D"]
        _sample_1 = rng.choice(cat_1, len(sample[sample_name].obs.index))
        _sample_2 = rng.integers(
            low=0, high=100, size=len(sample[sample_name].obs.index)
        )
        result = [
            [{"locus": _sample_1[i], "umi_count": _sample_2[i]}]
            for i, _ in enumerate(sample[sample_name].obs.index)
        ]
        sample[sample_name].obsm["airr"] = ak.Array(result)

    #
    return sample
