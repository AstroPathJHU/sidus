# pylint: skip-file

""" my conftest """

from spatialdata_io import visium as visum_rna_io
from warnings import catch_warnings, simplefilter

from sidus.tools import update_sidus_attrs
from sidus.shared._constants import DCONST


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
        table_key=DCONST.SPATIALDATA_TABLE_ID,
        datatype_key=DCONST.RNA_MODALITY_ID,
        merged_key=DCONST.RNA_MODALITY_MERGED_KEY,
        sampleid=sampleid,
    )
