"""
Utilities for interacting with :class:`~spatialdata.SpatialData`.
"""

from collections import defaultdict
from collections.abc import Mapping
from re import compile as re_compile
from typing import Union, Optional
import warnings

from anndata import AnnData, concat as anndata_concat
from geopandas import GeoDataFrame
import numpy as np
import pandas as pd
from pandas.api.types import is_string_dtype
from spatialdata import SpatialData, get_extent
from spatialdata.models import (
    ShapesModel,
    Image2DModel,
    TableModel,
    SpatialElement,
)
from spatialdata.transformations import (
    get_transformation,
    Identity,
    BaseTransformation,
)
from spatialdata.transformations._utils import (
    _get_transformations,
    _set_transformations,
)
from xarray import DataArray

from sidus.logging import LOGDEFS
from sidus.logging.exceptions import CoordinateSystemError
from sidus.shared._constants import (
    AnndataCONST,
    DCONST,
    SIDUSCONST,
    AstroPathCONST,
    MODALITYCONST,
    SpatialDataCONST as SDCONST,
)
from sidus.tools._math import get_transformed_aabb
from sidus.tools._utils import _join_list, _as_list, _column_to_category


def sidus_element_label(
    sampleid: Union[str, int],
    element_label: str,
    sample_label: Optional[Union[bool, str]] = None,
) -> str:
    """Generalize element label creation"""
    sampleid = str(sampleid) if sampleid is not None else None
    if sample_label is not None:
        if isinstance(sample_label, bool):
            return _join_list(SIDUSCONST.SAMPLE_LABEL, sampleid, element_label)
        return _join_list(sample_label, sampleid, element_label)
    return _join_list(sampleid, element_label)


def _set_sidus_attr(
    attrs: dict,
    key: str,
    default: Optional[str] = None,
    input_value: Optional[str] = None,
):
    """Set a sidus attribute key in the attrs dictionary."""
    if input_value:
        attrs[key] = input_value
    elif not attrs.get(key):
        if default is not None:
            attrs[key] = default
        else:
            raise ValueError(
                f"{key} must be supplied on initial attribute " "definition"
            )
    #
    return attrs


def update_sidus_attrs(
    sdata: Union[SpatialData, AnnData],
    table_key: Optional[str] = None,
    datatype_key: Optional[str] = None,
    modality_key: Optional[str] = None,
    merged_key: Optional[str] = None,
    sampleid_key: Optional[str] = None,
    sampleid: Optional[Union[str, int, list]] = None,
) -> SpatialData:
    """
    Update or add the :term:`sidus attributes` in *tables* of `sdata`.

    Add the key input variables (defined in the parameters section below)
    to new named keys in the :term:`sidus attributes` of the
    :attr:`~anndata.AnnData.uns`.

    :term:`sidus attributes` keys:
        - :term:`datatype_key`
        - :term:`modality_key`
        - :term:`merged_key` (defaults to "merged")
        - :term:`sampleid_key`


    If a `sampleid` is added, rename the :attr:`~spatialdata.SpatialData.tables`
    `table_key` to ":term:`sampleid`\\_`datatype_key`" if not already set.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` to update.
        table_key: The table key to work on.
        datatype_key: A value specifying the ``datatype``. This will be added
            to a "datatype_key" in the :term:`sidus attributes`.
        modality_key: A value specifying the ``modality``. This will be added
            to a "modality_key" in the :term:`sidus attributes`.
        merged_key: A value specifying a group of samples to concatenate and
            analyze together downstream. This will be added to a "merged_key"
            in the :term:`sidus attributes` (Defaults to "merged)".
        sampleid_key: A value specifying the column in the
            :attr:`~anndata.AnnData.obs` table indicating the :term:`sampleid`
            of the sample.
        sampleid: If added will be appended with "_\\ ``datatype_key``" and
            prepended with "sampleid\\_". The table will be renamed to this
            if not already set to this or the name without "sampleid\\_".

    .. seealso::

        :ref:`loading_data` for an example of implementation.
    """
    table = sdata[table_key] if table_key is not None else sdata
    #
    if not isinstance(table, AnnData):
        raise ValueError(
            "input must be a SpatialData instance with a `table_key` or an"
            "AnnData instance to update sidus attrs"
        )
    attrs = table.uns.get(SIDUSCONST.ATTRS_KEY, {})
    #
    for key, default, input_value in zip(
        *SIDUSCONST.SIDUS_DEFAULT_ATTRS_LIST,
        (datatype_key, modality_key, merged_key, sampleid_key),
    ):
        attrs = _set_sidus_attr(attrs, key, default, input_value)
    #
    new_key = None
    if sampleid is not None:
        if isinstance(sampleid, list) and len(sampleid) == 1:
            sampleid = sampleid[0]
        if isinstance(sampleid, (str, int)):
            unlabeled_key = sidus_element_label(
                sampleid, attrs[SIDUSCONST.DATATYPE_KEY]
            )
            labeled_key = sidus_element_label(
                sampleid, attrs[SIDUSCONST.DATATYPE_KEY], True
            )
            #
            if table_key is not None and table_key not in [
                unlabeled_key,
                labeled_key,
            ]:
                new_key = unlabeled_key
            #
            if attrs[SIDUSCONST.SAMPLEID_KEY] not in table.obs.columns or set(
                table.obs[attrs[SIDUSCONST.SAMPLEID_KEY]].astype(str).unique()
            ) != set([str(sampleid)]):
                table.obs[attrs[SIDUSCONST.SAMPLEID_KEY]] = sampleid
    #
    if attrs[SIDUSCONST.SAMPLEID_KEY] not in table.obs.columns:
        sample_lable = table_key if table_key is not None else "unknown"
        table.obs[attrs[SIDUSCONST.SAMPLEID_KEY]] = sample_lable
    #
    table.uns[SIDUSCONST.ATTRS_KEY] = attrs
    _column_to_category(table.obs, attrs[SIDUSCONST.SAMPLEID_KEY])
    #
    if new_key is not None:
        sdata[unlabeled_key] = sdata[table_key]
        del sdata[table_key]
    #
    return sdata if table_key is not None else table


def _validate_lookup_elements(output, element_name, label, sampleid, expected):
    """
    Validate the output of a lookup function for a given element type.
    """
    output = _as_list(output)
    #
    if expected is None or expected is False:
        return output
    #
    if len(output) == 0:
        raise ValueError(
            f"Could not find any matching elements for"
            f" (label: {label}, sampleid: {sampleid}) in {element_name}"
        )
    #
    if expected is True:
        return output
    #
    if not isinstance(expected, int):
        raise TypeError(
            f"'expected' must be None, bool, or int, got {type(expected)}"
        )
    #
    if len(output) != expected:
        raise ValueError(
            f"Expected {expected} elements, but found {len(output)} elements: "
            f"{output} (label: {label}, sampleid: {sampleid}) in "
            f"{element_name}"
        )
    #
    return output


def lookup_element(
    element,
    label: Optional[str] = None,
    sampleid: Optional[Union[str, int]] = None,
    exclusive_label: bool = False,
    expected: Optional[int] = None,
) -> list:
    """
    Lookup element keys by full name, suffix-like label, and/or sampleid.

    Elements are assumed to follow a naming scheme like
    sampleid_<sampleid>_<label> (e.g., sampleid_1_image,
    sampleid_1_annotations, sampleid_1_cell_geoms)

    Args:
        element: The spatial data element to perform the lookup on
            (EX: 'images', 'shapes', 'tables') or a list of keys.
        label: Either a full key or the suffix-like label to search for.
        sampleid: A specific sampleid to lookup. This will be used to find
            as a prefix with or without a prepending "sampleid\\_".
        exclusive_label: If True, the label must be included in the
            element key with no additional characters (other than the sampleid
            prefix if sampleid is provided).
        expected: If provided, will check the number of matching elements to
            the expected number or throw an error. ``True`` evaluates to any.

    Returns:
        A list of all matching keys.
    """
    element_name = type(element).__name__
    validation_args = (element_name, label, sampleid, expected)
    #
    keys = list(element.keys()) if not isinstance(element, list) else element
    #
    if label is None and sampleid is None:
        raise ValueError(
            f"Either 'element label' or 'sampleid' must be provided"
            f" for lookup in {element_name}."
        )
    #
    if label is not None and not isinstance(label, str):
        raise TypeError(
            f"Lookup element label must be a string, got {type(label)}"
        )
    #
    if sampleid is not None and not isinstance(sampleid, (str, int)):
        raise TypeError(
            f"Lookup sampleid must be a string or int, got {type(sampleid)}"
        )

    sampleid = str(sampleid) if sampleid is not None else None
    #
    if label is not None and label in keys:
        return _validate_lookup_elements(label, *validation_args)
    #
    if label and sampleid and f"{sampleid}_" not in label:
        #
        preferred = _join_list(sampleid, label)
        if preferred in keys:
            return _validate_lookup_elements(preferred, *validation_args)
        #
        preferred = _join_list(SIDUSCONST.SAMPLE_LABEL, sampleid, label)
        if preferred in keys:
            return _validate_lookup_elements(preferred, *validation_args)
    #
    sample_pattern = ""
    if sampleid is not None:
        sample_pattern = _join_list(
            f"^(?:{SIDUSCONST.SAMPLE_LABEL}",
            f")?{sampleid}{DCONST.LABEL_SPACER}",
        )
    #
    search_str = sample_pattern
    #
    if label is not None:
        search_str = _join_list(
            sample_pattern, f"{label}$", sep=f".*{DCONST.LABEL_SPACER}"
        )
    #
    matched_elements = list(filter(re_compile(search_str).match, keys))
    #
    if matched_elements or exclusive_label:
        return _validate_lookup_elements(matched_elements, *validation_args)
    #
    if sampleid is not None:
        return _validate_lookup_elements(
            list(filter(re_compile(sample_pattern).match, keys)),
            *validation_args,
        )
    #
    return _validate_lookup_elements([], *validation_args)


def get_sidus_keys(table: AnnData) -> tuple[str, str, str]:
    """
    Returns the sidus keys for a table.

    Returns a tuple as :term:`datatype_key`, :term:`merged_key`,
    :term:`sampleid_key`, :term:`modality_key`.
    """
    if not isinstance(table, AnnData):
        raise ValueError("input must be a AnnData instance to get keys")
    #
    if SIDUSCONST.ATTRS_KEY not in table.uns:
        update_sidus_attrs(
            table,
            None,
            datatype_key="unknown",
            modality_key="unknown",
        )
    #
    datatype_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.DATATYPE_KEY]
    modality_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.MODALITY_KEY]
    merged_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.MERGED_KEY]
    sampleid_key = table.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.SAMPLEID_KEY]
    #
    return datatype_key, merged_key, sampleid_key, modality_key


def _get_table_groups(
    sdata: SpatialData,
    elements: list[str] = None,
) -> tuple[defaultdict, defaultdict, defaultdict]:
    """
    Fill the attributes from :attr:`~spatialdata.SpatialData.tables`.

    Returns:
        tuple: dictionaries with keys for each :term:`merged_key`,
            :term:`datatype_key`, and :term:`sampleid_key` found
            in the tables and values indicating the corresponding tables
            or samples.
    """
    table_groups = defaultdict(list)
    table_datatypes = defaultdict(list)
    datatype_samples = defaultdict(list)
    #
    if isinstance(sdata, SpatialData):
        tables = sdata.tables
    elif isinstance(sdata, Mapping):
        tables = sdata
    else:
        raise ValueError(
            f"Input must be a SpatialData instance or a mapping of tables, got "
            f"{type(sdata)}"
        )
    #
    if elements is None:
        elements = list(tables.keys())
    #
    for table_key, table in tables.items():
        if table_key not in elements:
            continue
        keys = get_sidus_keys(table)
        table_groups[keys[1]].append(table_key)
        if table_key in table_groups:
            continue
        table_datatypes[keys[0]].append(table_key)
        sampleids = list(table.obs[keys[2]].cat.categories)
        datatype_samples[keys[0]] += sampleids
    #
    return table_groups, table_datatypes, datatype_samples


def _validate_transform_attrs(element, default_transform=None):
    """
    Validate that the element has the necessary transforms attr for SpatialData
    """
    if isinstance(element, AnnData):
        return
    #
    transforms = _get_transformations(element)
    #
    if transforms is not None and (
        default_transform is None
        or (
            isinstance(default_transform, str)
            and default_transform in transforms
        )
    ):
        return
    #
    if transforms is None:
        transforms = {}
    #
    if default_transform is None:
        transforms["global"] = Identity()
    elif isinstance(default_transform, str):
        transforms[default_transform] = Identity()
    #
    if not isinstance(transforms, Mapping):
        raise TypeError(
            f"unsupported transform type, got {type(transforms)}, "
            "must be a string, a dictionary, or None."
        )

    _set_transformations(element, transforms)


def _validate_coordinate_system(
    element: Optional[SpatialElement] = None,
    coordinate_system: Optional[str] = None,
):
    """
    Validate the coordinate system for a given element.

    Args:
        element: The element to validate the coordinate system for.
        coordinate_system: The coordinate system to validate. If None, it will
            be set to "global" if it exists in the element, or to the first
            coordinate system in the list of coordinate systems.
    """
    if element is None:
        return None
    #
    coordinate_systems = list(get_transformation(element, get_all=True).keys())
    #
    if coordinate_system is not None:
        if coordinate_system not in coordinate_systems:
            raise CoordinateSystemError(coordinate_system, element)
        return coordinate_system
    #
    if len(coordinate_systems) == 0:
        return None
    #
    if "global" in coordinate_systems:
        return "global"
    #
    return coordinate_systems[0]


def _validate_coordinate_system_consistency(
    sdata: SpatialData,
    elements: list[str] = None,
    coordinate_system: Optional[Union[str, bool]] = None,
):
    """
    Validate that the coordinate system is consistent across the elements.

    Args:
        sdata: The SpatialData instance to validate.
        elements: The list of elements to validate. If None, it will validate
            all elements in the SpatialData instance.
        coordinate_system: The coordinate system to validate. If None, it will
            be set to "global" if it exists in the SpatialData instance, or to
            the first coordinate system in the list of coordinate systems.

    Raises:
        CoordinateSystemError: If the coordinate system is not consistent
            across the elements.
    """
    if sdata is None or coordinate_system is False:
        return None
    #
    if elements is None:
        elements = []
        for element in ["labels", "images", "shapes", "points"]:
            elements.extend(list(getattr(sdata, element).keys()))
    #
    if not elements:
        return None
    #
    element_coordinate_systems = {}
    #
    for element_id in elements:
        element = sdata[element_id]
        element_coordinate_systems[element_id] = list(
            get_transformation(element, get_all=True).keys()
        )
    #
    if coordinate_system is not None:
        for (
            element_id,
            coordinate_systems,
        ) in element_coordinate_systems.items():
            if coordinate_system not in coordinate_systems:
                raise CoordinateSystemError(coordinate_system, element_id)
        return coordinate_system
    # find common coordinate systems across all elements
    common_coordinate_systems = set.intersection(
        *[
            set(coordinate_systems)
            for coordinate_systems in element_coordinate_systems.values()
        ]
    )
    #
    if len(common_coordinate_systems) == 0:
        raise ValueError(
            "No common coordinate system found across elements; found the "
            f"following coordinate systems: {element_coordinate_systems}"
        )
    if "global" in common_coordinate_systems:
        return "global"
    common_cs = list(common_coordinate_systems)
    return common_cs[0] if len(common_cs) == 1 else common_cs


def _validate_transform(
    element: SpatialElement,
    coordinate_system: Optional[str] = None,
    transform: Optional[Union[BaseTransformation, np.ndarray]] = None,
    inverse: bool = False,
) -> np.ndarray:
    """
    Validates the transformation matrix.

    Args:
        element: The element to validate the transformation for.
        coordinate_system: The coordinate system to validate the transformation
            for.
        transform: The transformation matrix to validate.
        inverse: Whether to validate the inverse transformation.

    Returns:
        The validated transformation matrix.
    """
    if transform is None:
        if coordinate_system is not None:
            coordinate_system = _validate_coordinate_system(
                element, coordinate_system
            )
            transform = get_transformation(element, coordinate_system)
        else:
            raise ValueError(
                "Must provide either a coordinate system or a transform."
            )
    #
    if isinstance(transform, BaseTransformation):
        if inverse:
            transform = transform.inverse()
        return transform.to_affine_matrix(("x", "y"), ("x", "y"))
    #
    if not isinstance(transform, np.ndarray) and transform.shape != (3, 3):
        raise ValueError(
            "Transform must be a `BaseTransformation` or a 3x3 numpy array."
        )
    #
    if inverse:
        return np.linalg.inv(transform)
    #
    return transform


def __get_table_value_key(
    table: AnnData, column: str, var_column: str, required: bool = True
) -> str:
    """
    Determine where a requested value is stored in an AnnData table.
    """
    if column is None:
        if var_column is not None and var_column in table.var.columns:
            return "var"
        return None
    if column in table.obs.columns:
        return "obs"
    if var_column is not None and var_column in table.var.columns:
        if column in table.var[var_column].values:
            return "var"
        if required:
            raise ValueError(
                f"Column '{column}' not found in obs or var[{var_column}]."
            )
    if column in table.var.index:
        return "var"
    if column in table.var.columns:
        return "var_columns"
    if column in table.obsm:
        return "obsm"
    if ":" in column:
        prefix = column.split(":", 1)[0]
        if prefix in table.obsm:
            return "obsm_awkward"
    if required:
        raise ValueError(
            f"Column '{column}' & var column '{var_column}' not found in any "
            "valid location in tables. Please check that the names are "
            "correct and that the column is in the obs, var, var columns, "
            "obsm, or obsm with a ':' separator for awkward arrays."
        )
    return None


def _get_table_value_keys(
    table: AnnData,
    column: Union[str, list],
    var_column: Optional[Union[str, list]] = None,
    required: bool = True,
) -> list[str]:
    """
    Determine where requested values are stored in an AnnData table.

    Returns a list with one entry per requested column. Possible values
    include: 'obs', 'var', 'var_index', 'obsm', 'obsm_awkward'.
    """
    column = _as_list(column, allow_none=True)
    var_column = _as_list(var_column, allow_none=True)
    #
    if len(var_column) == 1:
        var_column = len(column) * var_column
    #
    if len(column) != len(var_column):
        raise ValueError(
            f"column and var_column must have the same length, got "
            f"{len(column)} and {len(var_column)} respectively."
        )
    #
    column_keys = []
    #
    if all(col is None for col in column) and all(
        vc is None for vc in var_column
    ):
        return column_keys
    #
    for i, col in enumerate(column):
        column_key = __get_table_value_key(table, col, var_column[i], required)
        if column_key is not None:
            column_keys.append(column_key)
    #
    if len(column_keys) != len(column):
        if not required:
            return []
        raise ValueError(
            f"Could not find all columns in any valid location in tables. "
            f"Checked for columns: {column} with var_columns: {var_column}."
        )
    #
    return column_keys


def _merge_vars(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    suffix: str = None,
    how: str = DCONST.OUTER_JOIN,
    on: list[str] = None,
) -> pd.DataFrame:
    """
    merge list of data frames on clone name

    Args:
        dfs: a list of data frames to join
        how: the join method
        on: columns to join the tables on
        index: the column to use as the index in the end
    """
    # if on is None:
    # on = ['']
    if len(df1) == 0:
        df2.rename(
            columns={
                c: f"{c}_{suffix}" for c in df2.columns if c not in df1.columns
            },
            inplace=True,
        )
    return df1.merge(df2, on=on, how=how, suffixes=(None, f"_{suffix}"))


# pylint: disable = inconsistent-return-statements
def concat_tables(
    sdata: SpatialData,
    datatype: str = None,
    sampleids: Optional[list[str]] = None,
    table_name: Optional[str] = None,
    vars_to_keep: Optional[list[str]] = None,
    inplace: bool = True,
    **concat_kwargs,
):
    """
    Merge the :class:`~spatialdata.SpatialData` tables with data from ``var``.

    This function enables merging :class:`~anndata.AnnData` tables from
    a :class:`~spatialdata.SpatialData` object while keeping some of
    the ``var`` columns.

    Args:
        sdata: The :class:`~spatialdata.SpatialData` to perform the merge
            on.
        datatype: The ``datatype_key`` group to merge. See
            ``update_sidus_attrs`` for details on the key.
        vars_to_keep: A list of columns in ``var`` that should be kept.
        **concat_kwargs: Keyword arguments for :func:`~anndata.concat`.
    """
    _, table_datatypes, datatype_samples = _get_table_groups(sdata)
    adatas = []
    #
    if sampleids is None:
        if datatype is None or datatype not in table_datatypes:
            raise ValueError(
                "Must provide either `sampleids` or `datatype` to merge tables"
                " and `datatype` must be in sdata_types.table_datatypes"
            )
        sampleids = datatype_samples[datatype]
    else:
        sampleids = [str(sample) for sample in sampleids]
    #
    for sid in sampleids:
        if sid not in sdata.tables:
            sid = lookup_element(sdata.tables, sampleid=sid, expected=1)[0]
        #
        adatas.append(sdata[sid])
        #
        if vars_to_keep is not None:
            vars_to_keep = _merge_vars(
                vars_to_keep,
                sdata[sid].var.reset_index(),
                suffix=sid,
            )
    #
    concat_kwargs.setdefault("uns_merge", AnndataCONST.UNS_MERGE_TYPE)
    concat_kwargs.setdefault("merge", AnndataCONST.MERGE_TYPE)
    concat_kwargs.setdefault("join", AnndataCONST.JOIN_TYPE)
    concat_kwargs.setdefault("fill_value", AnndataCONST.FILL_VALUE)
    #
    with warnings.catch_warnings():
        warnings.simplefilter(LOGDEFS.IGNORE)
        adata = anndata_concat(adatas, **concat_kwargs)
    #
    if vars_to_keep is not None:
        adata.var = vars_to_keep  # .set_index("thing")
    #
    # update spatial data attributes in uns
    #
    region_key = adata.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
    adata.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY] = list(
        adata.obs[region_key].cat.categories
    )
    if table_name is None:
        table_name = adata.uns[SIDUSCONST.ATTRS_KEY][SIDUSCONST.MERGED_KEY]
    #
    if "data_nunique" in adata.uns:
        del adata.uns["data_nunique"]
    #
    if inplace:
        sdata.tables[table_name] = adata
    else:
        return adata


def _bb_from_extent(element: SpatialElement, coordinate_system: str) -> list:
    """
    Get the bounding box (xmin, ymin, xmax, ymax) from the extent of an element

    Args:
        element: The element to get the bounding box for.
        coordinate_system: The coordinate system to get the bounding box in.
    """
    coordinate_system = _validate_coordinate_system(element, coordinate_system)
    shape = get_extent(element, coordinate_system)
    bb_x = shape["x"]
    bb_y = shape["y"]
    return [bb_x[0], bb_y[0], bb_x[1], bb_y[1]]


def _get_scaled_bb(
    element: SpatialElement,
    bb,
    coordinate_system: Optional[str] = None,
    transform: Optional[Union[BaseTransformation, np.ndarray]] = None,
):
    """
    Get the scaled bounding box (xmin, ymin, xmax, ymax) for an element and
    coordinate system.

    Args:
        element: The element to get the bounding box for.
        bb: The bounding box (xmin, ymin, xmax, ymax) to scale.
        coordinate_system: The coordinate system to get the bounding box in.
        transform: The transform to use for scaling the bounding box. If None,
            it will use the transform from the element to the coordinate system.
    """
    transform = _validate_transform(
        element, coordinate_system, transform, inverse=True
    )
    if isinstance(transform, Identity):
        return bb
    return get_transformed_aabb(transform, bb)


def __get_spatial_keys_from_dataframe(
    data: pd.DataFrame,
    sample_id: Optional[str] = SIDUSCONST.SAMPLE_LABEL,
    region_id: str = TableModel.REGION_KEY,
    label: Optional[str] = None,
):
    """
    Convert columns to correct types and find distinct regions.

    Args:
        data: A pandas DataFrame to get the keys from
        sampleid: The sampleid column (Defaults to "sampleid").
        instance_id: The instance key column (Defaults to "cellid").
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
            samples[0], MODALITYCONST.MIF_DATATYPE, True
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
    metadata_ids: list[str] = None,
    sample_id: Optional[str] = SIDUSCONST.SAMPLE_LABEL,
    region_id: Optional[str] = TableModel.REGION_KEY,
    instance_id: Optional[str] = AstroPathCONST.CELLID,
    coordinate_ids: Optional[list[str]] = None,
    label: Optional[str] = None,
    datatype_key: Optional[str] = "misc",
    modality_key: Optional[str] = "misc",
    merged_key: Optional[str] = None,
    uns: Optional[dict] = None,
):
    """
    Add a :class:`~pandas.DataFrame` to the tables element.

    The input is converted to a :class:`~anndata.AnnData` which
    is subsequently added to the :class:`~spatialdata.SpatialData`
    :attr:`~spatialdata.SpatialData.tables` with
    :meth:`spatialdata.models.TableModel.parse`.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
        cells: A :class:`~pandas.DataFrame` to add to the instance.
        expression_ids: A list of expression columns to use for the
            `var` elements of :class:`~anndata.AnnData`.
        sample_id: The sampleid column (Defaults to "sampleid").
        region_key: The region_key column (Defaults to "region")
            and is added filled with "sampleid_X_cells_boundaries"
            if not already present.
        instance_id: The column to use for the
            :class:`~spatialdata.SpatialData` instance key (Defaults
            to 'cellid').
        coordinate_ids: A list of coordinate columns to use
            (Defaults to 'px', 'py').
        label: The label for the element which will be used for the
            element (Defaults to "sampleid_X_mIF").
        datatype_key: for :term:`sidus attributes` (Defaults to "misc")
        modality_key: for :term:`sidus attributes` (Defaults to "misc")
        merged_key: for :term:`sidus attributes` (Defaults to "merged")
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
        obsm={SDCONST.SPATIAL: cells[coordinate_ids].to_numpy()},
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


def add_image(sdata: SpatialData, image, label: str, **kwargs):
    """
    Add an image to the `sdata` setting default coordinate systems and dims.

    This is useful for adding altered images to the object.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
        image: The image to add.
        label: The label to use for the image in the
            :class:`~spatialdata.SpatialData`.
        **kwargs: Keyword arguments passed to
            :meth:`spatialdata.models.Image2DModel.parse`.
    """
    #
    kwargs = dict(kwargs)
    kwargs.setdefault(
        "transformations",
        {
            SDCONST.SCALE0: Identity(),
            SDCONST.GLOBAL_CS: Identity(),
        },
    )
    if not isinstance(image, DataArray):
        kwargs.setdefault("dims", SDCONST.DEF_IMAGE_DIMS)
    #
    sdata.images[label] = Image2DModel.parse(image, **kwargs)


def add_shape(
    sdata: SpatialData,
    shape: GeoDataFrame,
    label: str,
    append: bool = False,
    **kwargs,
):
    """
    Add shapes with default coordinate systems.

    Runs :meth:`spatialdata.models.ShapesModel.parse` and assigns
    the shape to the :class:`~spatialdata.SpatialData` with the specified
    `label`. By default this will also add the 'global' and 'scale0'
    as
    :class:`~spatialdata.transformations.Identity`
    transformations for the shape.

    Args:
        sdata: A :class:`~spatialdata.SpatialData` object to
            load data into.
        shape: The :class:`~geopandas.GeoDataFrame` data to parse (see
            :meth:`spatialdata.models.ShapesModel.parse` for details
            on input).
        label: The label to use for the geometry in the
            :class:`~spatialdata.SpatialData`.
        append: Logical switch to append if an element already exists
            with the provided `label`.
        **kwargs: Keyword arguments passed to
            :meth:`spatialdata.models.ShapesModel.parse`.
    """
    kwargs = dict(kwargs)
    kwargs.setdefault(
        "transformations",
        {
            SDCONST.SCALE0: Identity(),
            SDCONST.GLOBAL_CS: Identity(),
        },
    )
    # if AstroPathCONST.CELLID in shape.columns:
    #    shape[AstroPathCONST.CELLID] = shape[AstroPathCONST.CELLID].astype(str)
    if append and label in sdata.shapes:
        anno = sdata.shapes[label].copy()
        del sdata.shapes[label]
        sdata.shapes[label] = ShapesModel.parse(
            pd.concat([anno, shape]).reset_index(drop=True),
            **kwargs,
        )
    else:
        sdata.shapes[label] = ShapesModel.parse(shape, **kwargs)
