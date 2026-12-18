"""Run queries on spatial data.

:func:`~.query` executes a query against a :class:`~spatialdata.SpatialData` or a bare
element and returns the selected data; :func:`~.query_mask` returns the boolean mask of
the table rows a filter keeps. Their clauses are written as raw grammar or as nodes built
with the factories :func:`~.col`, :func:`~.where`, :func:`~.select`.

Every clause is written either as raw grammar -- strings, mappings, lists -- or as built
nodes, never a mix of the two in one entry. A built node combined with field inputs, a
built node nested inside a mapping, or a built aggregation given another reduction
raises. A built projection passed alone is used as given, and a built column may be wrapped
by a requested reduction.

Examples:
    .. code-block:: python

        from sidus.tools import query, select, where

        plan = select(column="leiden", where=where("total_counts", 10, ">"))
        query(sdata, "pt15", tables="rna", select=plan)
        query(sdata, "pt15", shapes="spots", select=plan)

Grouped plans
-------------

A plan with a ``groupby`` returns a :class:`~pandas.DataFrame` whose columns are its
projection, each entry of ``column`` in order under its label. Each entry is a grouping key
or a reduction of a field that is not a key. A reduction is labeled by its field unless it
is aliased. A grouping key is a column of the result only where it is projected, under its
field or its alias, as ``col("leiden").alias("cluster")``. A field read through index
fields is labeled with them in brackets, as ``airr:locus[chain_indices:VJ]``, so its reads
through different index fields project side by side. A key projected under two labels is
returned twice.

The result holds one row per group of every key, so a key left out of the projection
still separates its groups. The ``groups``, ``order``, and ``pairing`` of :func:`~.groupby`
apply to any key.

The plan below returns the columns ``cluster`` and ``score``, with one row per pair of
``leiden`` and ``phenotype`` values.

.. code-block:: python

    from sidus.tools import agg, col, query, select

    plan = select(
        column=[col("leiden").alias("cluster"), agg("score", "mean")],
        groupby=["leiden", "phenotype"],
    )
    query(sdata, "pt15", tables="rna", select=plan)

A query over several elements whose plans group returns one :class:`~pandas.DataFrame`,
led by an ``element_id`` categorical naming each row's element and followed by each
element's projection; a column one element lacks is missing in its rows. A grouped plan
returns through :func:`~.query` alone. :class:`~.QueryFormRefusalError` is raised for a
grouped plan read with ``as_sdata`` or through :func:`~.query_mask`, and for a query that
names no element and mixes grouped and ungrouped elements.

A grouped plan is also refused in the cases below, and each refusal names every offender of
its kind at once.

- A plan that projects nothing raises :class:`~.CompileError` when :func:`~.query` runs.
  Project a grouping key or a reduction.
- A label on a grouping key, as ``groupby(col("leiden").alias("cluster"))``, raises
  :class:`~.QueryPlanShapeError` when :func:`~.groupby`, :func:`~.select`, or
  :func:`~.query` is given the key. Group by the bare column and label it in the projection.
- A projected label equal to the label of a grouping key the projection omits, as
  ``agg("score", "mean").alias("leiden")`` grouped by an unprojected ``leiden``, raises
  :class:`~.QueryPlanShapeError`, as a :class:`~pydantic.ValidationError`, when
  :func:`~.select` or :func:`~.query` builds the plan. Alias the projection to a label that
  names no grouping key, or project the key.
- A grouping key or a reduced field the element cannot serve raises :class:`~.CompileError`
  when :func:`~.query` runs. Such a key is a geometry, is floating-point, or holds more than
  one value or one list of values per row. Such a field is a geometry, a non-numeric field
  under ``min`` or ``max``, or a ragged field paired with one of another list structure. A
  value of ``groups`` outside a categorical key's categories is refused too. Across a join,
  a read from the annotating table that holds more than one value per row is refused as
  well, such as a whole matrix or layer, a multi-column ``obsm`` or ``varm`` store, or a
  ragged field.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import awkward as ak
import dask.dataframe as dd
import numpy as np
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from xarray import DataArray, DataTree

from sidus.shared._constants import AnnDataCONST
from sidus.shared._docs import _docstring
from sidus.shared._types import BBoxInputType, ElementType, QueryResultType
from sidus.tools._query._expr import GroupBy, Join, Predicate, Projection, Select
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
    where: str | Predicate | Mapping[str, Any] | list | tuple | None = None,
    select: Select | None = None,
    axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    **kwargs,
) -> np.ndarray | ak.Array | dict[str, np.ndarray | ak.Array | None] | None:
    """Return the boolean mask of the table rows a filter keeps.

    The table is selected by ``sampleid`` and ``tables`` the same way as across the
    package, and only tables are selected. The filter is written as raw grammar or as a
    predicate built with the dsl factories (:func:`~.col`, :func:`~.where`, :func:`~.select`).

    A table holding several samples, such as a merged project table, masks only the rows
    of the requested sample when it carries that sample and the filter does not already
    constrain its sample column. A sample the table does not carry restricts nothing.

    Args:
        %{data}s
        %{sampleid}s
        %{tables}s
        %{where}s
        select: A built plan from :func:`~.select` whose filter is masked.
            Given with ``where``, the plan's filter comes first and ``where`` merges
            after it.
        axis: The table axis the mask aligns to, ``"obs"`` for observations or ``"var"``
            for features.
        **kwargs: Further element properties applied to the selected table, such as ``dtype``.

    Returns:
        The mask aligned to ``axis``: a plain boolean NumPy array with no missing entry,
        or an ``ak.Array`` for a ragged predicate, where a missing element stays missing.
        The mask has the shape of the table :func:`~.query` returns for the
        same filter, so a filter across both axes or on a multi-column store covers only
        the rows and features the sample or a filter on the other axis keeps. ``None``
        when nothing filters along ``axis``.

    Raises:
        QueryMaskError: If the selection resolves to no table.
        QueryFormRefusalError: If ``select`` groups; a grouped plan returns its groups
            through :func:`~.query`, see the Grouped plans section of
            :mod:`~.query_api`.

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


    .. see also::

        :func:`~.query` for the selected data itself.
    """
    return TablesHandler.from_inputs(
        data, sampleid, tables=tables, where=where, select=select, **kwargs
    ).query_mask(axis=axis)


@_docstring.interpd
# pylint: disable-next=too-many-arguments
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
    where: str | Predicate | Mapping[str, Any] | list | tuple | None = None,
    groupby: str | Projection | GroupBy | Mapping[str, Any] | list | tuple | None = None,
    how: str | JoinType | None = None,
    join: Join | Mapping[str, Any] | None = None,
    select: Select | None = None,
    coordinate_system: str | None = None,
    bbox: BBoxInputType | None = None,
    scale: str | int | None = None,
    axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    as_sdata: bool = False,
    **kwargs,
) -> QueryResultType | dict[str, QueryResultType] | SpatialData:
    """Run a query and return the selected data.

    The elements to query are selected the same way as across the package, by
    ``sampleid`` and the element arguments. Naming one or more element kinds, such as
    ``tables="rna"``, queries only those kinds; ``element_type`` restricts the kinds
    without naming an element. Each element is queried by its kind:
    %{query_element_kinds}s
    The clauses are written as raw grammar or as nodes built with the dsl factories
    (:func:`~.col`, :func:`~.where`, :func:`~.select`).

    A table holding several samples, such as a merged project table, returns only the rows
    of the requested sample when it carries that sample and the query does not already
    filter its sample column. A sample the table does not carry restricts nothing.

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
        A grouped query returns one :class:`~pandas.DataFrame` of the elements' grouped
        relations, described in the Grouped plans section of :mod:`~.query_api`. Otherwise,
        the selected element's result when one element is selected; a dict of results keyed
        by element id when several are selected; or, with ``as_sdata``, a
        :class:`~spatialdata.SpatialData` holding each element's result under its element
        id. In that form shapes keep their instance index and transformations; points keep
        their attributes and their named index, and stay lazy; and each table is a copy
        subset to the rows its filter keeps, narrowed to the projected fields. A table
        whose annotated shapes or points are also selected, and filtered by a clause or a
        bounding box, holds only the rows of the instances that remain in them. A table
        whose annotated labels are also selected and cropped by a bounding box holds only
        the rows of the label ids in the crop. An element selected with no clauses and no
        bounding box keeps every instance.

    Raises:
        QueryPlanShapeError: If a grouping key carries a label or a condition, a key is
            repeated, a projected label duplicates another or names an omitted grouping key,
            or a key is paired with values. A repeated key, a duplicate label, or a label on
            an omitted key arrives as a :class:`~pydantic.ValidationError`.
        QueryFormRefusalError: If ``as_sdata`` is set and the query groups, or if no
            element is named and the query mixes grouped and ungrouped elements.
        CompileError: If a grouped query projects neither a grouping key nor a reduction,
            or an element's storage cannot serve a grouping key or a reduced field. The
            Grouped plans section of :mod:`~.query_api` lists each refusal.

    %{sample_elements_support}s

    Examples:
        .. code-block:: python

            from sidus.tools import col, query, select, where

            labels = query(sdata, "pt15", tables="rna", column="leiden")
            spots = query(sdata, "pt15", shapes="spots", column="leiden", how="left")
            plan = select(column=col("leiden"), where=where("leiden", ["0", "1"]))
            spots = query(sdata, "pt15", shapes="spots", select=plan)
            sample = query(sdata, "pt15", where={"leiden": "0"}, as_sdata=True)

    .. seealso::

        :func:`~.query_mask` for the boolean mask of the table rows a filter keeps.
    """
    if element_type is None:
        element_type = [
            kind
            for kind, selector in zip(
                DataElementType, [images, labels, shapes, points, tables], strict=True
            )
            if selector is not None
        ] or None
    #
    return get_element_handler(
        data,
        sampleid,
        images=images,
        labels=labels,
        shapes=shapes,
        points=points,
        tables=tables,
        element_type=element_type,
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
    ).query(axis=axis, as_sdata=as_sdata)
