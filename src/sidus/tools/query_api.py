"""Run queries on spatial data.

:func:`~sidus.tools.query` executes a query against a :class:`~spatialdata.SpatialData`
or a bare element and returns the selected data; :func:`~sidus.tools.query_mask` returns
the boolean mask of the table rows a filter keeps. Their clauses are written as raw
grammar or as nodes built with the factories :func:`~sidus.tools.col`,
:func:`~sidus.tools.where`, :func:`~sidus.tools.select`, and the others exported from
:mod:`sidus.tools`.

Every clause is written either as raw grammar -- strings, mappings, lists -- or as built
nodes, never a mix of the two in one entry. A built node combined with field inputs, a
built node nested inside a mapping, or a built aggregation given another reduction
raises. A built projection passed alone is used as given, and a built column may be
wrapped by a requested reduction.

Examples:
    .. code-block:: python

        from sidus.tools import query, select, where

        plan = select(column="leiden", where=where("total_counts", 10, ">"))
        query(sdata, "pt15", tables="rna", select=plan)
        query(sdata, "pt15", shapes="spots", select=plan)
"""

import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import awkward as ak
import dask.dataframe as dd
import numpy as np
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray, DataTree

from sidus.logging._log_constants import WARN
from sidus.logging.warnings import sidus_warning
from sidus.shared._constants import AnnDataCONST
from sidus.shared._docs import _docstring
from sidus.shared._types import BBoxInputType, ElementType, QueryResultType
from sidus.tools._query._expr import Join, Predicate, Projection, Select
from sidus.tools._query._types import JoinType
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._handler import get_element_handler
from sidus.tools.handlers._tables import TablesHandler


@_docstring.interpd
def query_mask(
    data: SpatialData | ElementType,
    sampleid: str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None = None,
    *,
    tables: str | list | Mapping[str, Any] | AnnData | None = None,
    where: (  # pylint: disable=redefined-outer-name
        str | Predicate | Mapping[str, Any] | list | tuple | None
    ) = None,
    select: Select | None = None,  # pylint: disable=redefined-outer-name
    axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    **kwargs,
) -> np.ndarray | ak.Array | dict[str, np.ndarray | ak.Array | None] | None:
    """Return the boolean mask of the table rows a filter keeps.

    The table is selected by ``sampleid`` and ``tables`` the same way as across the
    package, and only tables are selected. The filter is written as raw grammar or as a
    predicate built with the factories exported from :mod:`sidus.tools`, see
    :func:`~sidus.tools.query` for the selected data itself.

    A table holding several samples, such as a merged project table, masks only the rows
    of the requested sample when it carries that sample and the filter does not already
    constrain its sample column. A sample the table does not carry restricts nothing and logs
    a warning.

    Args:
        %{data}s
        %{sampleid}s
        %{tables}s
        %{where}s
        select: A built plan from :func:`~sidus.tools.select` whose filter is masked.
            Given with ``where``, the plan's filter comes first and ``where`` merges
            after it.
        axis: The table axis the mask aligns to, ``"obs"`` for observations or ``"var"``
            for features.
        **kwargs: Further element properties applied to the selected table, such as
            ``dtype``.

    Returns:
        The mask aligned to ``axis``: a plain boolean NumPy array with no missing entry,
        or an ``ak.Array`` for a ragged predicate, where a missing element stays missing.
        The mask has the shape of the table :func:`~sidus.tools.query` returns for the
        same filter, so a filter across both axes or on a multi-column store covers only
        the rows and features the sample or a filter on the other axis keeps. ``None``
        when nothing filters along ``axis``.

    Raises:
        QueryMaskError: If the selection resolves to no table.

    %{sample_elements_support}s

    Examples:
        .. code-block:: python

            from sidus.tools import query_mask, select, where

            mask = query_mask(sdata, "pt15", tables="rna", where={"leiden": "0"})
            hvg = query_mask(
                sdata, "pt15", tables="rna", where={"highly_variable": True}, axis="var"
            )
            plan = select(where=where("total_counts", 10, ">"))
            mask = query_mask(sdata, "pt15", tables="rna", select=plan)
    """
    return TablesHandler.from_inputs(
        data, sampleid, tables=tables, where=where, select=select, **kwargs
    ).query_mask(axis=axis)


@_docstring.interpd
# pylint: disable-next=too-many-arguments, too-many-locals
def query(  # noqa: PLR0913
    data: SpatialData | ElementType,
    sampleid: str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None = None,
    *,
    images: str | list | Mapping[str, Any] | DataArray | DataTree | None = None,
    labels: str | list | Mapping[str, Any] | DataArray | DataTree | None = None,
    shapes: str | list | Mapping[str, Any] | GeoDataFrame | None = None,
    points: str | list | Mapping[str, Any] | dd.DataFrame | None = None,
    tables: str | list | Mapping[str, Any] | AnnData | None = None,
    element_type: str | Sequence[str] | None = None,
    column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None = None,
    where: (  # pylint: disable=redefined-outer-name
        str | Predicate | Mapping[str, Any] | list | tuple | None
    ) = None,
    groupby: str | Projection | Mapping[str, Any] | list | tuple | None = None,
    how: str | JoinType | None = None,
    join: Join | Mapping[str, Any] | None = None,  # pylint: disable=redefined-outer-name
    select: Select | None = None,  # pylint: disable=redefined-outer-name
    coordinate_system: str | None = None,
    bbox: BBoxInputType | None = None,
    scale: str | int | None = None,
    axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    as_sdata: bool = False,
    **kwargs,
) -> QueryResultType | SpatialData:
    """Run a query and return the selected data.

    The elements to query are selected the same way as across the package, by
    ``sampleid`` and the element arguments. Naming one or more element kinds, such as
    ``tables="rna"``, queries only those kinds; ``element_type`` restricts the kinds
    without naming an element. Each element is queried by its kind:
    %{query_element_kinds}s
    The clauses are written as raw grammar or as nodes built with the factories exported
    from :mod:`sidus.tools`, see :mod:`~sidus.tools.query_api` for how the two forms
    combine. For the boolean mask of the table rows a filter keeps, see
    :func:`~sidus.tools.query_mask`.

    A table holding several samples, such as a merged project table, returns only the rows
    of the requested sample when it carries that sample and the query does not already
    filter its sample column. A sample the table does not carry restricts nothing and logs a
    warning.

    Args:
        %{data}s
        %{sampleid}s
        %{images}s
        %{labels}s
        %{shapes}s
        %{points}s
        %{tables}s
        %{element_type}s
        %{column}s
        %{where}s
        %{groupby}s
        %{how}s
        %{join}s
        %{select}s
        %{coordinate_system}s
        %{bbox}s
        scale: The scale level read from a multiscale image or label element.
        axis: The table axis a table result aligns to, ``"obs"`` for observations or
            ``"var"`` for features.
        as_sdata: Whether to return a :class:`~spatialdata.SpatialData` even when one
            element is selected.
        **kwargs: Further element properties applied to the selected elements, such as
            ``channels``.

    Returns:
        The selected element's result when one element is selected. When several are
        selected, or with ``as_sdata``, a :class:`~spatialdata.SpatialData` holding each
        element's result under its element id: shapes keep their instance index and
        transformations; points keep their attributes and their named index, and stay
        lazy; and each table is a copy subset to the rows its filter keeps, narrowed to
        the projected fields. A table whose annotated shapes or points are also
        selected, and filtered by a clause or a bounding box, holds only the rows of
        the instances that remain in them; for points only the key column the table
        annotates them by is computed. A table whose annotated labels are also selected
        and cropped by a bounding box holds only the rows of the label ids in the crop,
        read at the finest scale returned. An element selected with no clauses and no
        bounding box keeps every instance, so its table keeps the rows its filter keeps
        and nothing is computed for the element.

    Warns:
        UserWarning: When several elements are selected and ``as_sdata`` is not set.

    %{sample_elements_support}s

    Examples:
        .. code-block:: python

            from sidus.tools import col, query, select, where

            labels = query(sdata, "pt15", tables="rna", column="leiden")
            spots = query(sdata, "pt15", shapes="spots", column="leiden", how="left")
            plan = select(column=col("leiden"), where=where("leiden", ["0", "1"]))
            spots = query(sdata, "pt15", shapes="spots", select=plan)
            sample = query(sdata, "pt15", where={"leiden": "0"}, as_sdata=True)
    """
    if element_type is None:
        selectors = {
            DataElementType.IMAGES: images,
            DataElementType.LABELS: labels,
            DataElementType.SHAPES: shapes,
            DataElementType.POINTS: points,
            DataElementType.TABLES: tables,
        }
        element_type = [kind for kind, selector in selectors.items() if selector is not None]
    #
    handler = get_element_handler(
        data,
        sampleid,
        images=images,
        labels=labels,
        shapes=shapes,
        points=points,
        tables=tables,
        element_type=element_type or None,
        column=column,
        where=where,
        groupby=groupby,
        how=how,
        join=join,
        select=select,
        coordinate_system=coordinate_system,
        bbox=bbox,
        scale=scale,
        **kwargs,
    )
    #
    element_ids = handler.element_ids
    if len(element_ids) == 1 and not as_sdata:
        return handler.query(element_ids[0], axis=axis)
    #
    out = handler.query(axis=axis, as_sdata=True)
    if not as_sdata:
        with sidus_warning():
            warnings.warn(
                WARN.QUERY_MULTIPLE_ELEMENTS % (len(element_ids), element_ids),
                UserWarning,
                stacklevel=2,
            )
    return out
