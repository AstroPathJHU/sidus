"""Utilities for interacting with :class:`~spatialdata.SpatialData`."""

import warnings
from collections import defaultdict
from collections.abc import Mapping
from re import compile as re_compile
from typing import NamedTuple, Self

import numpy as np
import pandas as pd
from anndata import AnnData
from anndata import concat as anndata_concat
from dask import dataframe as dd
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata.models import TableModel
from spatialdata.transformations import (
    BaseTransformation,
    Identity,
    get_transformation,
)
from spatialdata.transformations._utils import (
    _get_transformations,
    _set_transformations,
)
from xarray import DataArray, DataTree

from sidus.logging import LOGDEFS
from sidus.logging.exceptions import CoordinateSystemError
from sidus.shared._constants import DCONST, SIDUSCONST, AnndataCONST
from sidus.shared.utils._math import get_transformed_aabb
from sidus.shared.utils._utils import (
    _as_2d,
    _as_list,
    _column_to_category,
    _join_list,
)


def sidus_element_label(
    sampleid: str | int | None,
    element_label: str,
    sample_label: str | None = None,
) -> str:
    """Generalize element label creation."""
    sampleid = str(sampleid) if sampleid is not None else None
    if sample_label is not None:
        if isinstance(sample_label, bool):
            return _join_list(SIDUSCONST.SAMPLE_LABEL, sampleid, element_label)
        return _join_list(sample_label, sampleid, element_label)
    return _join_list(sampleid, element_label)


def _set_sidus_attr(
    attrs: dict,
    key: str,
    default: str | None = None,
    input_value: str | None = None,
):
    """Set a sidus attribute key in the attrs dictionary."""
    if input_value:
        attrs[key] = input_value
    elif not attrs.get(key):
        if default is not None:
            attrs[key] = default
        else:
            raise ValueError(
                f"{key} must be supplied on initial attribute definition"
            )
    #
    return attrs


def update_sidus_attrs(
    sdata: SpatialData | AnnData,
    table_key: str | None = None,
    datatype_key: str | None = None,
    modality_key: str | None = None,
    merged_key: str | None = None,
    sampleid_key: str | None = None,
    sampleid: str | int | list | None = None,
) -> SpatialData:
    """Update or add the :term:`sidus attributes` in *tables* of `sdata`.

    Add the key input variables (defined in the parameters section below)
    to new named keys in the :term:`sidus attributes` of the
    :attr:`~anndata.AnnData.uns`.

    :term:`sidus attributes` keys:
        - :term:`datatype_key`
        - :term:`modality_key`
        - :term:`merged_key` (defaults to "merged")
        - :term:`sampleid_key`


    If a `sampleid` is added, rename the :attr:`~spatialdata.SpatialData.tables`
    `table_key` to ":term:`sampleid` _ `datatype_key`" if not already set.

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
        sampleid: If added will be appended with " _  ``datatype_key``" and
            prepended with "sampleid _ ". The table will be renamed to this
            if not already set to this or the name without "sampleid _ ".

    .. seealso::

        :ref:`loading_data` for an example of implementation.
    """
    table = sdata[table_key] if table_key is not None else sdata
    #
    if not isinstance(table, AnnData):
        raise TypeError(
            "input must be a SpatialData instance with a `table_key` or an"
            "AnnData instance to update sidus attrs"
        )
    attrs = table.uns.get(SIDUSCONST.ATTRS_KEY, {})
    #
    for key, default, input_value in zip(
        *SIDUSCONST.SIDUS_DEFAULT_ATTRS_LIST,
        (datatype_key, modality_key, merged_key, sampleid_key),
        strict=True,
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
                sampleid, attrs[SIDUSCONST.DATATYPE_KEY], sample_label=True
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
            ) != set(str(sampleid)):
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


def _validate_lookup_elements(
    output: list,
    element_name: str,
    label: str | None,
    sampleid: str | int | None,
    expected: int | None,
) -> list:
    """Validate the output of a lookup function for a given element type."""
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
    label: str | None = None,
    sampleid: str | int | None = None,
    expected: int | None = None,
    *,
    exclusive_label: bool = False,
) -> list:
    """Lookup element keys by full name, suffix-like label, and/or sampleid.

    Elements are assumed to follow a naming scheme like
    sampleid_<sampleid>_<label> (e.g., sampleid_1_image,
    sampleid_1_annotations, sampleid_1_cell_geoms)

    Args:
        element: The spatial data element to perform the lookup on
            (EX: 'images', 'shapes', 'tables') or a list of keys.
        label: Either a full key or the suffix-like label to search for.
        sampleid: A specific sampleid to lookup. This will be used to find
            as a prefix with or without a prepending "sampleid _ ".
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
    """Returns the sidus keys for a table.

    Returns a tuple as :term:`datatype_key`, :term:`merged_key`,
    :term:`sampleid_key`, :term:`modality_key`.
    """
    if not isinstance(table, AnnData):
        raise TypeError("input must be a AnnData instance to get keys")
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
    sdata: SpatialData | Mapping[str, AnnData],
    elements: list[str] | None = None,
) -> tuple[defaultdict, defaultdict, defaultdict]:
    """Fill the attributes from :attr:`~spatialdata.SpatialData.tables`.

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
        raise TypeError(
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


def _validate_transform_attrs(
    element: AnnData | DataArray | DataTree | GeoDataFrame | dd.DataFrame,
    default_transform: str | None = None,
):
    """Validate that the element has the necessary transforms attr."""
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
    element: DataArray | DataTree | GeoDataFrame | dd.DataFrame | None = None,
    coordinate_system: str | None = None,
):
    """Validate the coordinate system for a given element.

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
    elements: list[str] | None = None,
    *,
    coordinate_system: str | bool | None = None,
):
    """Validate that the coordinate system is consistent across the elements.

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
    element: DataArray | DataTree | GeoDataFrame | dd.DataFrame,
    coordinate_system: str | None = None,
    transform: BaseTransformation | np.ndarray | None = None,
    *,
    inverse: bool = False,
) -> np.ndarray:
    """Validates the transformation matrix.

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


# pylint: disable = too-many-return-statements
def _get_table_value_key(  # noqa: PLR0911
    table: AnnData,
    column: str | None,
    var_column: str | None = None,
    *,
    required: bool = True,
) -> str:
    """Determine where a requested value is stored in an AnnData table."""
    if column is None:
        if var_column is not None and var_column in table.var.columns:
            return "var"
        return None
    if column in table.obs.columns:
        return "obs"
    if var_column is not None and var_column in table.var.columns:
        if column in table.var[var_column].unique():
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
    column: str | list[str] | None = None,
    var_column: str | list[str] | None = None,
    *,
    required: bool = True,
) -> list[str]:
    """Determine where requested values are stored in an AnnData table.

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
        column_key = _get_table_value_key(
            table, col, var_column[i], required=required
        )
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
    suffix: str | None = None,
    how: str = DCONST.OUTER_JOIN,
    on: list[str] | None = None,
) -> pd.DataFrame:
    """Merge list of data frames on clone name.

    Args:
        df1: a list of data frames to join
        df2: a list of data frames to join
        suffix: the suffix to add to columns in df2 that are not in df1
        how: the join method
        on: columns to join the tables on
        index: the column to use as the index in the end
    """
    if len(df1) == 0:
        df2 = df2.rename(
            columns={
                c: f"{c}_{suffix}" for c in df2.columns if c not in df1.columns
            }
        )
    return df1.merge(df2, on=on, how=how, suffixes=(None, f"_{suffix}"))


# pylint: disable = inconsistent-return-statements
def concat_tables(  # noqa: RET503
    sdata: SpatialData,
    datatype: str | None = None,
    sampleids: list[str] | None = None,
    table_name: str | None = None,
    vars_to_keep: list[str] | None = None,
    *,
    inplace: bool = True,
    **concat_kwargs,
):
    """Merge the :class:`~spatialdata.SpatialData` tables data from ``var``.

    This function enables merging :class:`~anndata.AnnData` tables from
    a :class:`~spatialdata.SpatialData` object while keeping some of
    the ``var`` columns.

    Args:
        sdata: The :class:`~spatialdata.SpatialData` to perform the merge
            on.
        datatype: The ``datatype_key`` group to merge. See
            ``update_sidus_attrs`` for details on the key.
        sampleids: A list of sampleids to merge. If None, will merge all
            tables with the specified ``datatype``.
        table_name: The name of the merged table. If None, will be set to
            the value of the "merged_key" sidus attribute.
        vars_to_keep: A list of columns in ``var`` that should be kept.
        inplace: Whether to perform the merge in place or return a new
            :class:`~anndata.AnnData` with the merged table.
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
    for sampleid in sampleids:
        if sampleid not in sdata.tables:
            sid = lookup_element(sdata.tables, sampleid=sampleid, expected=1)[0]
        else:
            sid = sampleid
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


class BBox(NamedTuple):
    """Bounding box with optional min and max values for x, y, and z."""

    ymin: float | None = None
    ymax: float | None = None
    xmin: float | None = None
    xmax: float | None = None
    zmin: float | None = None
    zmax: float | None = None

    @classmethod
    def from_dict(cls, bbox: float | dict[str, tuple[float, float]]) -> Self:
        """Create a BBox from a dictionary input.

        Args:
            bbox: A dictionary with keys "x" and "y" (optionally "z")
                containing tuples of (min, max) or keys for "ymin", "ymax",
                "xmin", "xmax", "zmin", and "zmax".

        Returns:
            A BBox of (ymin, ymax, xmin, xmax, zmin, zmax).
        """
        if {"x", "y"} <= set(bbox):
            z = bbox.get("z", (None, None))
            return cls(*bbox["y"], *bbox["x"], *z)
        return cls(
            ymin=bbox.get("ymin"),
            ymax=bbox.get("ymax"),
            xmin=bbox.get("xmin"),
            xmax=bbox.get("xmax"),
            zmin=bbox.get("zmin"),
            zmax=bbox.get("zmax"),
        )

    @classmethod
    def from_sequence(
        cls,
        bbox: (
            tuple[float, float, float, float]
            | tuple[float, float, float, float, float, float]
        ),
    ) -> Self:
        """Create a BBox from a sequence input.

        Args:
            bbox: A sequence of (ymin, ymax, xmin, xmax) or
                (ymin, ymax, xmin, xmax, zmin, zmax).

        Returns:
            A BBox of (ymin, ymax, xmin, xmax, zmin, zmax).
        """
        if len(bbox) not in (4, 6):
            raise ValueError(
                f"Invalid bbox sequence: {bbox}. Must have 4 or 6 elements."
            )
        return cls(*bbox)

    @classmethod
    def from_input(
        cls,
        bbox: (
            dict[str, float | tuple[float, float]]
            | tuple[float, float, float, float]
            | tuple[float, float, float, float, float, float]
            | None
        ) = None,
    ) -> Self | None:
        """Normalize the bounding box input to a named tuple.

        Args:
            bbox: The bounding box input to normalize. This can be a dictionary
                with keys "x" and "y" (optionally "z") containing tuples of
                (min, max) or keys for "ymin", "ymax", "xmin", "xmax", "zmin",
                and "zmax". Could also be a tuple of
                (ymin, ymax, xmin, xmax, (zmin, zmax)).

        Returns:
            A BBox of (ymin, ymax, xmin, xmax, zmin, zmax) or
            None if the input is None.
        """
        if bbox is None:
            return None
        #
        if isinstance(bbox, cls):
            return bbox
        #
        if isinstance(bbox, dict):
            return cls.from_dict(bbox)
        #
        if isinstance(bbox, (tuple, list)):
            return cls.from_sequence(bbox)
        #
        raise ValueError(
            f"Invalid bbox input: {bbox}. Must be a dict with keys 'x' and "
            "'y' and optionally 'z' containing tuples of (min, max) or keys "
            "for 'ymin', 'ymax', 'xmin', 'xmax', (optionally 'zmin' and "
            "'zmax'), or a tuple of (ymin, ymax, xmin, xmax, (optionally "
            "'zmin', 'zmax'))."
        )

    @property
    def as_array(self) -> np.ndarray:
        """Return the bounding box as a numpy array of shape (3, 2).

        Rows corresponding to (ymin, ymax), (xmin, xmax), and (zmin, zmax).
        Removes dimensions that are None.
        """
        coords = []
        if self.ymin is not None and self.ymax is not None:
            coords.append([self.ymin, self.ymax])
        if self.xmin is not None and self.xmax is not None:
            coords.append([self.xmin, self.xmax])
        if self.zmin is not None and self.zmax is not None:
            coords.append([self.zmin, self.zmax])
        return np.array(coords)

    def to_output_domain(
        self, spacing: np.ndarray
    ) -> tuple[tuple[int, int], tuple[float, float]]:
        """Return the bounding box in the output domain.

        format of ((output_shape), (output_origin), (spacing)).
        """
        #
        physical_min = np.array([self.ymin, self.xmin])
        physical_max = np.array([self.ymax, self.xmax])
        #
        span = physical_max - physical_min
        out_shape = np.maximum(np.ceil(span / spacing).astype(np.int64), 1)
        out_origin = physical_min + spacing / 2.0
        #
        return tuple(out_shape.tolist()), _as_2d(out_origin, dtype=np.float64)


def _get_scaled_bb(
    element: DataArray | DataTree | GeoDataFrame | dd.DataFrame,
    bb,
    coordinate_system: str | None = None,
    transform: BaseTransformation | np.ndarray | None = None,
):
    """Get the scaled bounding box (xmin, ymin, xmax, ymax).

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
