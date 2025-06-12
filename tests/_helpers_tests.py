# pylint: skip-file

"""my conftest"""

from spatialdata_io import visium as visum_rna_io
from warnings import catch_warnings, simplefilter

from sidus.tools import update_sidus_attrs
from sidus import io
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
