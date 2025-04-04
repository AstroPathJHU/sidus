# pylint: skip-file

"""my conftest"""

from spatialdata_io import visium as visum_rna_io
from warnings import catch_warnings, simplefilter

from sidus.tools import update_sidus_attrs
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
