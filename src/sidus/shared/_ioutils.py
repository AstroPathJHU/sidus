"""
Utilities for data input and output
"""

from typing import Optional
from spatialdata import SpatialData
from spatialdata.models import TableModel

from ._constants import DCONST


def update_sidus_attrs(
    sdata: SpatialData,
    table_key: str,
    datatype_key: Optional[str] = None,
    merged_key: Optional[str] = None,
    sampleid: Optional[str] = None,
) -> SpatialData:
    """
    Update the ``spatialdata_attrs`` in``sdata`` with *SIDUS* keys.

    Add the key input variables (defined in the parameters section below)
    to new named keys in the ``spatialdata_attrs`` of the
    :attr:`~anndata.AnnData.uns`. We call these the *SIDUS* keys.

    New ``spatialdata_attrs`` keys:
        - ``datatype_key`` (defaults to "rna")
        - ``merged_key`` (defaults to "merged")
        - ``default_coordinate_system_key``
            (defaults to "downscaled_hires")


    If a ``table_key`` and ``sampleid`` are added, rename the
    :attr:`~spatialdata.SpatialData.tables` ``table_key`` to
    ":term:`sampleid`\\_``datatype_key``".

    Args:
        sdata: A :class:`~spatialdata.SpatialData` to update.
        table_key: The table key to work on.
        datatype_key: A value specifying the ``datatype``. This will be added
            to a "datatype_key" in the ``spatialdata_attrs``
            (Defaults to "rna").
        merged_key: A value specifying a group of samples to concatenate and
            analyze together downstream. This will be added to a "merged_key"
            in the ``spatialdata_attrs`` (Defaults to "merged)".
        default_coordinate_system_key: A value specifying the default
            coordinate system that will be used for plotting the sample
            in the :mod:`.plotting` methods (Defaults to "downscaled_hires").
        sampleid: If added will be appended with "_\\ ``datatype_key``" and
            the table will be renamed to this.

    Note:
        Defaults do not replace pre-existing values.
    """
    if datatype_key is None:
        sdata[table_key].uns[TableModel.ATTRS_KEY].setdefault(
            DCONST.DATATYPE_KEY, DCONST.RNA_MODALITY_ID
        )
    else:
        sdata[table_key].uns[TableModel.ATTRS_KEY][
            DCONST.DATATYPE_KEY
        ] = datatype_key
    #
    if merged_key is None:
        sdata[table_key].uns[TableModel.ATTRS_KEY].setdefault(
            DCONST.MERGED_KEY, DCONST.RNA_MODALITY_MERGED_KEY
        )
    else:
        sdata[table_key].uns[TableModel.ATTRS_KEY][
            DCONST.MERGED_KEY
        ] = merged_key
    #
    if table_key is not None and sampleid is not None:
        new_key = DCONST.LABEL_SPACER.join(
            (
                sampleid,
                sdata[table_key].uns[TableModel.ATTRS_KEY][DCONST.DATATYPE_KEY],
            )
        )
        #
        if new_key != table_key:
            sdata[new_key] = sdata[table_key]
            del sdata[table_key]
    #
    return sdata
