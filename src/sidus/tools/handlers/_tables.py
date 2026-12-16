"""Methods for accessing elements in with :class:`~spatialdata.SpatialData`."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from types import MappingProxyType
from typing import Any, Literal

import awkward as ak
import numpy as np
from anndata import AnnData
from spatialdata import SpatialData

from sidus.shared._constants.pkgconst import SIDUSCONST, AnnDataCONST
from sidus.shared._docs import _docstring
from sidus.shared._types import QueryResultType
from sidus.tools._query._expr import Predicate, Projection
from sidus.tools._query._query import Query
from sidus.tools.elements._types import DataElementType, UpdateScope
from sidus.tools.handlers._handler_base import DataHandlerBase, concat_grouped
from sidus.utils._tables import _get_table_groups, get_sidus_keys
from sidus.utils.sdata_utils import lookup_element


class TablesHandler(DataHandlerBase):
    """General utilities for table access, filtering, and preprocessing.

    This class is used as an accessor for many of the methods that are applied
    to all samples of a particular datatype using the :term:`datatype_key`
    to group samples of a datatype. Also references a project table for the
    group using the :term:`merged_key`. By applying a `table_name` this
    can reference a single table instead of the entire group.
    """

    element_type = DataElementType.TABLES

    def __init__(self, *args, **kwargs) -> None:
        #
        super().__init__(*args, **kwargs)
        #
        self.table_name: str = None
        """
        The table name for the accessor.

        Adding an input `table_name`, specifies for that table vs an entire
        `datatype` or 'project'. Downstream methods will only run on
        this `table_name` if provided.
        """
        #
        self.sidus_key_groups = _get_table_groups(
            self.sdata.tables, elements=self.element_ids()
        )
        #
        key_table_name = self._find_table_for_keys_inference()
        if key_table_name is not None:
            keys = get_sidus_keys(self.sdata[key_table_name])
        else:
            keys = [None, None]
        #
        self.dtype: str = keys[0]
        """
        The :term:`datatype_key` for the accessor.

        By default will be inferred from the input `table_name` or the
        `project_table_name` :term:`datatype_key`.
        """
        self.project_table_name: str = keys[1]
        """
        The primary `project_table_name` for datatype to access.

        Inferred from the input `table_name` or the `project_table_name`
        :term:`datatype_key` for the group. Used for grouping operations
        across tables.
        """

    @property
    def project_table(self) -> AnnData:
        """The primary `project_table` for datatype access."""
        if self.project_table_name is None:
            return None
        return self.sdata[self.project_table_name]

    @property
    def has_project_table(self) -> bool:
        """Check if the current instance has a project table."""
        return self.project_table_name in self.sdata

    @property
    def sample_keys(self) -> list:
        """The :term:`sampleid` values for the :attr:`~.TablesHandler.dtype`."""
        return self.__get_dtype_keys(self.sidus_key_groups[2])

    @property
    def table_keys(self) -> list:
        """Tables with :term:`datatype_key` for current ``dtype``."""
        return self.__get_dtype_keys(self.sidus_key_groups[1])

    def __get_dtype_keys(self, datatype_group: Mapping[str, Any]) -> list[str]:
        """Get the keys for the specified groups."""
        if self.dtype is None:
            dtype_elements = set()
            for samples in datatype_group.values():
                dtype_elements.update(samples)
            return list(dtype_elements)
        #
        return datatype_group[self.dtype]

    def _find_table_for_keys_inference(self) -> str:
        """Infers a table to get the ``project_table_name`` and ``dtype``.

        If there is only one table in the instance the project table name is inferred
        from that. If there is only one datatype in the instance the project table name
        is inferred from one of its tables. Otherwise the first "merged" table is used
        to infer the project name.
        """
        tables = self.element_ids()
        #
        if len(tables) == 1:
            self.table_name = tables[0]
            return tables[0]
        #
        if len(self.sidus_key_groups[1]) != 1:
            merged_tables = lookup_element(
                tables, sampleid=SIDUSCONST.MERGED_KEY_ID, expected=False
            )
            #
            if len(merged_tables) == 0:
                return None
            # infered from merged table 0 warning
            return merged_tables[0]
        #
        dtype = next(iter(self.sidus_key_groups[1]))
        dtype_tables = self.sidus_key_groups[1][dtype]
        #
        _elements = {e.element_id for e in self.elements if e.element_id in dtype_tables}
        if _elements:
            valid_tables = []
            for element in _elements:
                valid_tables.extend(lookup_element(dtype_tables, element))
            dtype_tables = valid_tables
        #
        if len(dtype_tables) == 0:
            msg = (
                f"No tables found for datatype {dtype} and sampleid "
                f"{self.samples!r}. Available tables: {dtype_tables}. "
                "Tables resolved from dtype keys: "
                f"{self.sidus_key_groups[1][dtype]}. Elements: "
                f"{self.elements}"
            )
            raise ValueError(msg)
        if len(dtype_tables) == 1:
            self.table_name = dtype_tables[0]
        return dtype_tables[0]

    def _is_unresolved_project_table(self, table_name: str | None) -> bool:
        """Whether ``table_name`` is the project table, present but outside the elements."""
        return (
            table_name is not None
            and table_name == self.project_table_name
            and self.has_project_table
            and table_name not in self.element_ids()
        )

    def get_attr(
        self,
        attr_name: str,
        attr: Any | None = None,
        element_id: str | None = None,
        scope: UpdateScope | str | None = None,
    ) -> Any | None:
        """Get an attribute for the table.

        A project table outside the handler's elements holds no settings, so it returns
        the input ``attr``.
        """
        if self._is_unresolved_project_table(element_id):
            return attr
        return super().get_attr(attr_name, attr, element_id, scope)

    def layer_name(self, table_name: str) -> str | None:
        """Return the layer a table was selected with.

        Args:
            table_name: The table to read the selection of, by name.

        Returns:
            The layer the table's query projects, such as ``"normalized"`` for a table
            selected with ``layer_name="normalized"``. ``None`` when the table was selected
            with no layer or with ``"X"``, so it reads :attr:`~anndata.AnnData.X`.
        """
        columns = self._plan(table_name).root.column
        layer = columns[0].base_column.layer_name if columns else None
        return None if layer == AnnDataCONST.X else layer

    def search_tables(
        self, table_name: str | None = None, sampleid: str | int | None = None
    ) -> list[str]:
        """Search for tables matching the input `table_name` and `sampleid`.

        Args:
            table_name: The table name to search for.
            sampleid: The sampleid to search for.
        """
        if sampleid is None and table_name is None:
            #
            table_name = self.table_name
            #
            if table_name is None:
                sampleid = self.sampleid
            #
            if sampleid is None and table_name is None:
                table_name = self.table_keys[0]
        #
        if self._is_unresolved_project_table(table_name):
            return [table_name]
        #
        return lookup_element(self.element_ids(), table_name, sampleid, expected=True)

    def _resolve_table_name(
        self,
        table_name: str | list[str] | None = None,
        sampleid: str | int | None = None,
    ) -> str:
        """Resolve the table name from the input `table_name` or `sampleid`.

        Args:
            table_name: The table name to search for.
            sampleid: The sampleid to search for.
        """
        if isinstance(table_name, list):
            tables = table_name
        elif table_name is None or isinstance(table_name, str):
            tables = self.search_tables(table_name, sampleid)
        else:
            msg = (
                f"table_name must be a list of table names or a string. Got {type(table_name)}"
            )
            raise TypeError(msg)
        if len(tables) > 1:
            msg = (
                f"Multiple tables found for table_name {table_name} and "
                f"sampleid {sampleid}: {tables}. Please specify a more "
                "specific table_name or sampleid to disambiguate."
            )
            raise ValueError(msg)
        return tables[0]

    def table(
        self,
        table_name: str | list[str] | None = None,
        sampleid: str | int | None = None,
    ) -> AnnData:
        """Get one table (defaults to :attr:`~.TablesHandler.table_name`)."""
        return self.sdata[self._resolve_table_name(table_name, sampleid)]

    def get_tables_to_iter(self, *, on_project: bool = True, on_samples: bool = True) -> list:
        """Builds a list of tables to iter on based on the input."""
        if self.table_name is not None:
            return [self.table_name]
        #
        table_names = set()
        #
        if on_samples and len(self.element_ids()) == len(self.sdata.tables):
            table_names |= set(self.table_keys)
        elif on_samples and (table_names := self.element_ids()):
            table_names = {sample for sample in table_names if sample is not None}
        #
        if on_project and self.has_project_table:
            # and self.project_table_name not in table_names
            table_names.add(self.project_table_name)
        #
        return list(table_names)

    def get_samples_to_iter(self, *, on_project: bool = True, on_samples: bool = True) -> list:
        """Builds a list of sampleids to iter on based on the input."""
        if self.sampleid is not None:
            return [self.sampleid]
        #
        samples = set()
        if on_samples and (samples := self.samples):
            samples = {sample for sample in samples if sample is not None}
        #
        if on_samples and not samples:
            samples |= set(self.sample_keys)
        #
        if on_project and self.has_project_table:
            samples.add(self.project_table_name)
        #
        return list(samples)

    @_docstring.interpd
    def apply_method_to_tables(
        self,
        func: Callable[..., None],
        *args,
        on_project: bool = True,
        on_samples: bool = True,
        **kwargs,
    ) -> None:
        """Apply a function to tables.

        `on_samples` and `on_project` arguments are resolved by
        :meth:`~.TablesHandler.get_tables_to_iter`.

        Args:
            func: The function to apply to each table.
            %{on_project}s
            %{on_samples}s
            *args: Positional arguments to pass to func.
            **kwargs: Keyword arguments to pass to func.
        """
        table_names = self.get_tables_to_iter(on_project=on_project, on_samples=on_samples)
        for c_table_name in table_names:
            #
            try:
                func(c_table_name, *args, **kwargs)
            except Exception as e:
                msg = f"Error applying {func} to table {c_table_name}: {e}"
                raise RuntimeError(msg) from e

    # pylint: disable=keyword-arg-before-vararg
    @_docstring.interpd
    def apply_method_from_class_to_tables(
        self,
        cls: type,
        method: str | None = None,
        *args,
        on_project: bool = True,
        on_samples: bool = True,
        cls_kwargs: Mapping[Any, Any] = MappingProxyType({}),
        **kwargs,
    ) -> None:
        """Apply a function to tables.

        `on_samples` and `on_project` arguments are resolved by
        :meth:`~.TablesHandler.get_tables_to_iter`.

        Args:
            cls: The class to apply the method from.
            method: The method to apply.
            cls_kwargs: Keyword arguments to pass to the class constructor.
            %{on_project}s
            %{on_samples}s
            *args: Positional arguments to pass to func.
            **kwargs: Keyword arguments to pass to func.
        """
        table_names = self.get_tables_to_iter(on_project=on_project, on_samples=on_samples)
        for c_table_name in table_names:
            #
            instance = cls(
                table=self.table(c_table_name), table_name=c_table_name, **cls_kwargs
            )
            func = getattr(instance, method.__name__)
            try:
                func(*args, **kwargs)
            except Exception as e:
                msg = (
                    f"Error applying {cls.__name__}.{method.__name__} "
                    f"to table {c_table_name}: {e}"
                )
                raise RuntimeError(msg) from e

    def apply_method_to_tables_from_dict(
        self,
        method_kwargs: Mapping[str, Any],
        input_kwargs: Mapping[str, Any],
        table_name: str,
    ) -> None:
        """Apply method configs from a dictionary to a selected table.

        Args:
            method_kwargs: A dictionary of methods to apply to each table
                with the key "name" specifying the method to apply and other
                keys specifying default keyword arguments to pass to the
                method.
            input_kwargs: A dictionary of keyword arguments to pass to the
                method that will override the default keyword arguments in
                method_kwargs.
            table_name: The table name to apply the method to.
        """
        #
        if not input_kwargs:
            return
        if isinstance(input_kwargs, bool):
            input_kwargs = {}
        input_kwargs = dict(input_kwargs)
        #
        method_kwargs = deepcopy(method_kwargs)
        method: Callable = method_kwargs.pop("name", None)
        #
        if method is None:
            msg = (
                "`name` key not found in methods dictionary "
                "This is likely an internal error, please report "
                "this to the developers."
            )
            raise ValueError(msg)
        #
        combined_kwargs = {**method_kwargs, **input_kwargs}
        # values with "<>" name a handler accessor of the table, such as "<layer_name>"
        for key, value in combined_kwargs.items():
            if isinstance(value, str) and value.startswith("<") and value.endswith(">"):
                combined_kwargs[key] = getattr(self, value[1:-1])(table_name)
        #
        method(self.table(table_name), **combined_kwargs)

    def _apply_query_to_tables(
        self,
        method: str,
        element_id: str | list[str] | None,
        sampleid: str | None,
        *args,
        **kwargs,
    ) -> None:
        """Apply a method to a table.

        Args:
            method: The method to apply.
            element_id: The table or tables to apply the method to, by name.
            sampleid: The ID of the sample to apply the method to.
            *args: Positional arguments to pass to the method.
            **kwargs: Keyword arguments to pass to the method.
        """
        method_func = getattr(self, method)
        element_ids = self.element_ids(element_id=element_id, sampleid=sampleid)
        if len(element_ids) == 1:
            return method_func(element_ids[0], sampleid, *args, **kwargs)
        return {
            table_name: method_func(table_name, sampleid, *args, **kwargs)
            for table_name in element_ids
        }

    def _plan(
        self,
        table_name: str,
        column: str | Projection | None = None,
        where: str | Predicate | Mapping[str, Any] | list | tuple | None = None,
    ) -> Query:
        """Return the query a read of ``table_name`` runs.

        A ``column`` or ``where`` given by the call is the whole query; otherwise the
        query attached to the table is, empty for a table the resolver attached none to.
        """
        if column is not None or where is not None:
            return Query(column=column, where=where)
        return Query(self.get_attr("query", element_id=table_name))

    def query_mask(
        self,
        element_id: str | list[str] | None = None,
        sampleid: str | None = None,
        where: str | Predicate | Mapping[str, Any] | list | tuple | None = None,
        axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    ) -> np.ndarray | ak.Array | dict[str, np.ndarray | ak.Array | None] | None:
        """Return the boolean mask of the rows the tables' query filters keep.

        This method serves a handler built from resolved elements. The filter is the one
        the resolver attached to each table. A ``where`` passed here replaces the table's
        whole attached query for this call.

        Args:
            element_id: The table to mask, by name. The name is used with ``sampleid`` to
                determine the specific table. When omitted, every table the handler was
                resolved to is masked.
            sampleid: The ID of the sample to mask. With a table named, this may select
                the table along with the name. Without a table named, only this sample's
                tables are masked. The mask keeps only this sample's rows when the table
                carries the sample and the query does not already constrain it; a sample
                the table does not carry restricts nothing.
            where: A filter to mask in place of the attached query, as raw grammar or a
                built predicate. A bare string names a field with no condition and keeps
                every row.
            axis: The axis the mask aligns to.

        Returns:
            The mask for ``element_id``, or a dict of masks keyed by table name when no
            table is named. A mask is a plain boolean NumPy array with no missing entry,
            or an :class:`~awkward.Array` for a ragged predicate, where a missing element stays
            missing. A mask has the shape of the table the same query returns: aligned to
            ``axis``, and a filter across both axes or on a multi-column store covers only
            the rows and features the sample or a filter on the other axis keeps. The mask
            is ``None`` when nothing filters along ``axis``.

        Raises:
            QueryFormRefusalError: If the query groups; a grouped query returns its groups
                through :meth:`~.TablesHandler.query`, see the Grouped plans section of
                :mod:`~.query_api`.
            ValueError: If ``element_id`` and ``sampleid`` match none, or several, of the
                handler's tables.

        Examples:
            .. code-block:: python

                handler = TablesHandler.from_inputs(sdata, "pt15", tables="rna")
                mask = handler.query_mask(where={"leiden": "0"})
        """
        if element_id is None or (isinstance(element_id, list) and len(element_id) > 1):
            return self._apply_query_to_tables("query_mask", element_id, sampleid, where, axis)
        #
        table_name = self._resolve_table_name(element_id, sampleid)
        return self._plan(table_name, where=where).masks_from_query(
            table=self.table(table_name), sampleid=sampleid, axis=axis
        )

    def query(
        self,
        element_id: str | list[str] | None = None,
        sampleid: str | None = None,
        column: str | Projection | None = None,
        axis: Literal["obs", "var"] = AnnDataCONST.OBS,
        *,
        as_table: bool = False,
    ) -> QueryResultType | dict[str, QueryResultType]:
        """Select data from the handler's tables by their queries.

        This method serves a handler built from resolved elements. Each table is read by
        the query the resolver attached to it, so a table selected with
        ``layer_name="normalized"`` returns that layer. A ``column`` passed here replaces
        the table's whole attached query for this call, filter and grouping included, such
        as ``col(layer_name="X")`` to read the primary matrix of a table selected with a
        layer. For the boolean mask of the rows the query's filter keeps, see
        :meth:`~.TablesHandler.query_mask`.

        Args:
            element_id: The table to query, by name. The name is used with ``sampleid`` to
                determine the specific table to query. When omitted, every table the handler
                was resolved to is queried.
            sampleid: The ID of the sample to query. With a table named, this may select
                the table along with the name. Without a table named, only this sample's
                tables are queried. Every result form is restricted to this sample's rows
                when the table carries the sample and the query does not already
                constrain it; a sample the table does not carry restricts nothing.
            column: A projection to read in place of the attached query, as a field name
                or a built projection.
            axis: The axis the result aligns to.
            as_table: Whether to return a copy of the table subset by the query.

        Returns:
            The result for ``element_id``. With no table named, a dict of results keyed
            by table name, or one frame when the query groups. The result takes one of four
            forms.

            - With a projection, the projected values aligned to ``axis``, restricted by
              the filter.
            - With nothing projected, the primary matrix, cut to the rows the filter keeps
              on ``obs`` or the columns it keeps on ``var``; a filter spanning both axes
              returns the whole matrix as a masked array with the failing entries masked.
            - With ``as_table``, a copy of the table holding the rows the filter keeps on
              ``axis``. Projected features of ``var`` narrow the variables and projected
              ``obs`` columns narrow the observation columns; an axis with nothing projected
              on it is kept whole, so a query with no filter and no projection
              copies the whole table. The region, instance, and sampleid key columns and
              ``uns`` are always kept, so the copy still annotates its element.
            - With a grouping, the grouped relation, a :class:`~pandas.DataFrame` with one
              row per group of the rows the filter keeps, its columns the projection. With
              no table named, the tables' relations are one frame led by an ``element_id``
              categorical of the table names. See the Grouped plans section of
              :mod:`~.query_api`.

        Raises:
            CompileError: If a ragged, spanning, or wide filter is applied to a projection
                it does not match; if the table's storage cannot serve a grouping key or a
                reduced field, as the Grouped plans section of :mod:`~.query_api` lists;
                or if a grouped query projects nothing.
            QueryFormRefusalError: If ``as_table`` is set and the query groups.
            QueryMaskShapeError: If ``as_table`` is set and the mask was read from a
                multi-column ``obsm`` or ``varm`` store that no projection reads.
            ValueError: If ``element_id`` and ``sampleid`` match none, or several, of the
                handler's tables.

        Examples:
            .. code-block:: python

                handler = TablesHandler.from_inputs(sdata, "pt15", tables="rna")
                leiden = handler.query(column="leiden")
                subset = handler.query(as_table=True)
        """
        if element_id is None or (isinstance(element_id, list) and len(element_id) > 1):
            table_names = self.element_ids(element_id=element_id, sampleid=sampleid)
            groupbys = [self._plan(name, column).root.groupby for name in table_names]
            groupby = next((groupby for groupby in groupbys if groupby is not None), None)
            if groupby is None or as_table:
                return self._apply_query_to_tables(
                    "query", element_id, sampleid, column, axis, as_table=as_table
                )
            relations = {
                name: self.query(name, sampleid, column, axis) for name in table_names
            }
            return concat_grouped(relations, groupby.order)
        #
        table_name = self._resolve_table_name(element_id, sampleid)
        query = self._plan(table_name, column)
        form = query.table_from_query if as_table else query.data_from_query
        return form(table=self.table(table_name), sampleid=sampleid, axis=axis)


@_docstring.interpd
class TablesAnalyzer:
    """Mixin class for analyzing tables.

    Args:
        data: The :class:`~spatialdata.SpatialData` instance or an
            :class:`~anndata.AnnData` instance containing the table of
            interest.
        %{sampleid}s
        %{tables}s
        dtype: The :term:`datatype_key` of the tables to analyze, leaving out the tables of
            any other datatype. Applies to every table unless a mapping gives a table its
            own.
        layer_name: The table layer the analysis reads, :attr:`~anndata.AnnData.X` when
            omitted. Applies to every table holding the layer unless a mapping gives a
            table its own.
        **kwargs: Further selection keywords for :func:`~.resolve_elements`, such as
            ``allow_extras`` and the configuration keys it permits.
    """

    def __init__(
        self,
        data: SpatialData | AnnData,
        sampleid: str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None = None,
        *,
        tables: str | list | Mapping[str, Any] | AnnData | None = None,
        dtype: str | None = None,
        **kwargs,
    ) -> None:
        #
        kwargs.setdefault("strict", False)
        self.tables = TablesHandler.from_inputs(
            data, sampleid, tables=tables, dtype=dtype, **kwargs
        )


def _unique_adata_obs_var(adata: AnnData, element: str) -> dict:
    """Get the unique values for a specific element in obs and var.

    Args:
        adata: AnnData object to get the unique values from.
        element: The element to get unique values for. Can be "obs" or "var".
    """
    if element == "obs":
        unique = adata.obs.nunique()
    elif element == "var":
        unique = adata.var.nunique()
    else:
        msg = f"Unknown element: {element}"
        raise ValueError(msg)

    return {"inds": unique.index.to_numpy(), "vals": unique.to_numpy()}


def set_adata_nunique(adata: AnnData, unique_key: str = "data_nunique") -> None:
    """Set the nunique for obs and var in adata."""
    if unique_key not in adata.uns:
        adata.uns[unique_key] = {}
    #
    if "obs" not in adata.uns[unique_key] or len(adata.uns[unique_key]["obs"]["inds"]) != len(
        adata.obs.columns
    ):
        adata.uns[unique_key]["obs"] = _unique_adata_obs_var(adata, "obs")
    if "var" not in adata.uns[unique_key] or len(adata.uns[unique_key]["var"]["inds"]) != len(
        adata.var.columns
    ):
        adata.uns[unique_key]["var"] = _unique_adata_obs_var(adata, "var")


def _select_adata_elements_by_nunique(
    adata: AnnData,
    element: str,
    min_nunique: int | None = None,
    max_nunique: int | None = None,
    unique_key: str = AnnDataCONST.DATA_N_UNIQUE,
) -> AnnData:
    """Select elements in obs or var by their nunique values.

    Args:
        adata: AnnData object to select elements from.
        element: The element to select from. Can be "obs" or "var".
        min_nunique: Minimum nunique value to select.
        max_nunique: Maximum nunique value to select.
        unique_key: The key in adata.uns to store the nunique values.

    Returns:
        The filtered AnnData object.
    """
    if unique_key not in adata.uns:
        set_adata_nunique(adata, unique_key=unique_key)
    #
    unique_elements = adata.uns[unique_key][element]
    #
    if max_nunique is not None and min_nunique is not None:
        return unique_elements["inds"][
            (unique_elements["vals"] < max_nunique) & (unique_elements["vals"] > min_nunique)
        ].tolist()
    #
    if min_nunique is not None:
        return unique_elements["inds"][unique_elements["vals"] > min_nunique].tolist()
    #
    if max_nunique is not None:
        return unique_elements["inds"][unique_elements["vals"] < max_nunique].tolist()
    #
    return unique_elements["inds"].tolist()
