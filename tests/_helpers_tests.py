# pylint: skip-file

"""my conftest"""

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
        image_path=True,
        cells_table_path=True,
        cells_boundaries_path=True,
    )
    return spatialobj


def preprocessed_sample(
    sampleid,
    datafiles,
    dummy_categories=False,
    dummy_copy=False,
    rank_groups=False,
):
    """
    Load and preprocess the visium sample
    """
    sample_path = datafiles / sampleid
    sample = io.load_visium(sampleid, sample_path, datatype="rna")
    ext.preprocess(sample)
    #
    sample_name = f"{sampleid}_rna"
    #
    if dummy_copy:
        sample["dummy"] = sample[sample_name].copy()
    #
    if dummy_categories:
        cat_1 = ["Cat", "Dog", "Hamster", "Rabbit"]
        cat_2 = ["A", "B"]
        #
        _sample_1 = np.random.choice(cat_1, len(sample[sample_name].obs.index))
        _sample_2 = np.random.choice(cat_2, len(sample[sample_name].obs.index))
        #
        sample[sample_name].obs["cat_1"] = _sample_1
        sample[sample_name].obs["cat_2"] = _sample_2
    if rank_groups:
        ext.basic_scanpy(sample)
        ext.cluster_leiden(sample)
        ext.rank_groups_and_get_dendrogram(sample)
    #
    return sample
