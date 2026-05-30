"""tables utilities."""

import pandas as pd
from anndata import AnnData
from pandas.api.types import is_string_dtype
from spatialdata import SpatialData
from spatialdata.models import TableModel

from sidus.shared._constants import (
    MODALITYCONST,
    SIDUSCONST,
    AstroPathCONST,
    SpatialDataCONST,
)
from sidus.shared.utils._utils import _column_to_category
from sidus.shared.utils.sdata_utils import (
    sidus_element_label,
    update_sidus_attrs,
)


def __get_spatial_keys_from_dataframe(
    data: pd.DataFrame,
    sample_id: str = SIDUSCONST.SAMPLE_LABEL,
    region_id: str = TableModel.REGION_KEY,
    label: str | None = None,
):
    """Convert columns to correct types and find distinct regions.

    Args:
        data: A pandas DataFrame to get the keys from.
        sample_id: The sampleid column (Defaults to ``"sampleid"``).
        region_id: The region key column (Defaults to ``"region"``).
        label: The label for the element which will be used for the
            element (Defaults to "sampleid_X_mIF").

    Returns:
        Updated dataframe and unique regions
    """
    if not is_string_dtype(data[sample_id]):
        data[sample_id] = data[sample_id].astype(str)
    data[sample_id] = data[sample_id].astype("category")
    #
    if "ptype" in data.columns and not isinstance(
        data["ptype"], pd.CategoricalDtype
    ):
        data["ptype"] = data["ptype"].astype(int)
        data["ptype"] = data["ptype"].astype("category")
    # sample_keys
    samples = list(data[sample_id].unique())
    #
    if label is None:
        label = sidus_element_label(
            samples[0], MODALITYCONST.MIF_DATATYPE, sample_label=True
        )
    #
    if region_id not in data.columns:
        raise ValueError("add region_id to data")
    _column_to_category(data, region_id)
    regions = list(data[region_id].unique())
    #
    return data, regions, label, samples


# pylint: disable=too-many-positional-arguments
# pylint: disable=too-many-branches
def add_table_from_dataframe(
    sdata: SpatialData,
    cells: pd.DataFrame,
    expression_ids: list[str],
    metadata_ids: list[str] | None = None,
    sample_id: str = SIDUSCONST.SAMPLE_LABEL,
    region_id: str = TableModel.REGION_KEY,
    instance_id: str = AstroPathCONST.CELLID,
    coordinate_ids: list[str] | None = None,
    label: str | None = None,
    datatype_key: str = "misc",
    modality_key: str | None = "misc",
    merged_key: str | None = None,
    uns: str | None = None,
):
    """Add a :class:`~pandas.DataFrame` to the tables element.

    The input is converted to a :class:`~anndata.AnnData` which
    is subsequently added to the :class:`~spatialdata.SpatialData`.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
        cells: A :class:`~pandas.DataFrame` to add to the instance.
        expression_ids: A list of expression columns to use for the
            `var` elements of :class:`~anndata.AnnData`.
        metadata_ids: Optional metadata columns to retain in ``obs``.
        sample_id: The sampleid column (Defaults to "sampleid").
        region_id: The column to use for the region key (Defaults to "region").
        instance_id: The column used for matching obs to the region key
            (Defaults to "cellid").
        coordinate_ids: A list of coordinate columns to use
            (Defaults to 'px', 'py').
        label: The label for the element which will be used for the
            element (Defaults to "sampleid_X_mIF").
        datatype_key: for :term:`sidus attributes` (Defaults to "misc")
        modality_key: for :term:`sidus attributes` (Defaults to "misc")
        merged_key: for :term:`sidus attributes` (Defaults to "merged")
        uns: Optional payload stored under ``astropath_keys`` in table ``uns``.
    """
    #
    cells.columns = map(str.lower, cells.columns)
    cells, regions, label, sampleids = __get_spatial_keys_from_dataframe(
        cells, sample_id, region_id, label
    )
    #
    if coordinate_ids is None:
        coordinate_ids = SIDUSCONST.CELLS_POSITIONS
    #
    metadata_ids = list(cells.columns) if metadata_ids is None else metadata_ids
    metadata_ids = [
        col
        for col in metadata_ids
        if col not in expression_ids + coordinate_ids and col in cells.columns
    ]
    #
    adata = AnnData(
        X=cells[expression_ids].to_numpy(),
        obs={"obs_names": cells[instance_id].astype(str)},
        var=pd.DataFrame(index=expression_ids),
        obsm={SpatialDataCONST.SPATIAL: cells[coordinate_ids].to_numpy()},
    )
    cells.index = cells.index.astype(str)
    adata.obs = cells.loc[:, metadata_ids]
    sdata[label] = TableModel.parse(
        adata,
        instance_key=instance_id,
        region=regions,
        region_key=region_id,
    )
    if uns is not None:
        sdata[label].uns["astropath_keys"] = uns
    #
    update_sidus_attrs(
        sdata,
        table_key=label,
        datatype_key=datatype_key,
        modality_key=modality_key,
        merged_key=merged_key,
        sampleid=sampleids,
    )
