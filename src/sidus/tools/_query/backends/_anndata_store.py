"""The AnnData store: resolves where a column lives, reads it, and copies a selection.

Everything that knows about AnnData's storage layout lives here, so the IR in
:mod:`~._expr` stays neutral and :mod:`~._anndata` can lower the IR without addressing
accessors itself. :class:`~._TableSelector` applies a compiled plan to a copy of the table,
masking or filtering each store in the shape it was read in.

The missing-value rule also lives here. A dense read marks a missing entry with a mask
and a ragged read with a ``None`` element; a stored null or ``NaN`` is missing in either.
:func:`~.is_missing` finds missing entries in either form, :func:`~.fill_missing` fills
each ``None`` or masked one and keeps a stored ``NaN``, :func:`~.mask_missing` makes
chosen entries missing, and :func:`~.fill_mask` turns a mask into the plain selection
every consumer reads, each missing entry ``False``.

Columns resolve against a table's schema when a plan is compiled, and the resulting
:class:`~._AnnDataExpr` runs against data afterwards. Resolution fixes a column's axis and
read shape, so operands on different axes, or a ragged read beside a wide one, are refused
at compile time; whether the evaluated reads align is checked when the plan runs.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Self

import awkward as ak
import dask.array as da
import numpy as np
import pandas as pd
from anndata import AnnData
from anndata import acc as ad
from scipy.sparse import issparse, sparray, spmatrix
from spatialdata.models import TableModel

from sidus.logging.exceptions import CompileLookUpError, InvalidDtypeError, QueryMaskShapeError
from sidus.logging.exceptions._query import CompileError
from sidus.shared._constants import AnnDataCONST
from sidus.shared._constants.dataconst import QueryCONST
from sidus.tools._query._compiler import CompiledExpr
from sidus.tools._query._expr import Column
from sidus.tools._query._types import ReadShape
from sidus.utils._tables import (
    _get_awkward_field_from_iter,
    _verify_table_key,
    get_sidus_keys,
    is_table_dtype,
)
from sidus.utils._utils import _as_list


def get_query_keys(
    column: Column,
    table: AnnData,
    element_id: str | None = None,
    *,
    strict: bool = False,
) -> ad.MetaAcc | ad.MultiMapAcc | ad.GraphMapAcc | ad.LayerAcc | ad.LayerMapAcc | None:
    """Resolve the AnnData location holding ``column``'s field.

    The column applies to ``table`` when its ``table_name`` matches ``element_id`` and its
    ``dtype`` matches the table's :term:`datatype_key`; an unset side matches anything.

    Args:
        column: The column to resolve.
        table: The table searched for the column's ``field``.
        element_id: The key of ``table``'s element, matched to the column's ``table_name``.
        strict: Whether a column that does not apply, or a field with no single location,
            raises instead of returning ``None``.

    Returns:
        The accessor of the store holding the field, such as ``A.obs`` or ``A.var``.
        ``None`` when not ``strict`` and the column does not apply to the table or the
        field has no single location.

    Raises:
        InvalidDtypeError: If ``strict`` and the column does not apply to the table.
        KeyError: If ``strict`` and the field resolves to no location, or to several.
    """
    if (
        None in (element_id, column.table_name) or element_id == column.table_name
    ) and is_table_dtype(table, column.dtype):
        return _verify_table_key(table, column.column_key, column.table_key, required=strict)
    if strict:
        raise InvalidDtypeError(
            column.column_key, column.table_key, column.table_name, column.dtype
        )
    return None


def _read_shape(
    table_key: ad.MetaAcc | ad.MultiMapAcc | ad.LayerMapAcc, column_key: str | None
) -> ReadShape:
    """Return the shape of a read of ``column_key`` from the store ``table_key`` resolves."""
    if (
        table_key == ad.A.obsm
        and column_key is not None
        and AnnDataCONST.AWKWARD_ARRAY_ID_SEP in column_key
    ):
        return ReadShape.RAGGED
    if table_key in (ad.A.obsm, ad.A.varm):
        return ReadShape.WIDE
    return ReadShape.SPANNING if table_key == ad.A.layers else ReadShape.FLAT


def is_missing(data: Any) -> np.ndarray | ak.Array:
    """Return where ``data`` is missing: a null or ``NaN`` value, or a masked entry.

    A ragged read is missing at each ``None`` or ``NaN`` element.
    """
    if isinstance(data, ak.Array):
        return ak.is_none(ak.nan_to_none(data), axis=-1)
    if isinstance(data, pd.api.extensions.ExtensionArray):
        return np.asarray(pd.isna(data))
    return np.ma.getmaskarray(data) | pd.isna(np.ma.getdata(data))


def fill_missing(data: Any, value: Any) -> np.ndarray | ak.Array:
    """Return ``data`` with ``value`` at each ``None`` element or masked entry.

    A stored ``NaN`` is kept, so a plain array passes through unchanged.
    """
    if isinstance(data, ak.Array):
        return ak.fill_none(data, value)
    return np.ma.filled(data, value)


def mask_missing(data: Any, missing: Any) -> np.ma.MaskedArray | ak.Array:
    """Return ``data`` made missing where ``missing`` is ``True``.

    A ragged read takes ``None`` there; a dense read is masked there.
    """
    if isinstance(data, ak.Array):
        return ak.mask(data, ~missing)
    return np.ma.masked_array(data, mask=missing)


def fill_mask(mask: Any) -> np.ndarray | ak.Array:
    """Return ``mask`` as the plain boolean selection it makes, each missing entry ``False``.

    Every place a mask is consumed, to keep rows, cut a table, or select elements, reads it
    through this rule, so a missing entry selects nothing.

    Args:
        mask: A mask in the shape it was read in: a boolean :class:`~numpy.ndarray`, a
            boolean :class:`~numpy.ma.MaskedArray` whose masked entries are missing, or an
            :class:`~awkward.Array` that may carry ``None`` elements.

    Returns:
        A boolean :class:`~awkward.Array` for a ragged mask, otherwise a boolean
        :class:`~numpy.ndarray`.
    """
    return (
        ak.fill_none(mask, value=False)
        if isinstance(mask, ak.Array)
        else np.asarray(np.ma.filled(mask, fill_value=False), dtype=bool)
    )


@dataclass(frozen=True)
class _AnnDataExpr(CompiledExpr):
    """A compiled AnnData artifact, carrying the position, shape, and storage of its read.

    Args:
        index: The position pinned on the column's axis, or ``None`` when the read is a
            whole layer, an ``obsm`` or ``varm`` store, or aligned to the query axis.
        shape: The shape of the read; see :class:`~.ReadShape` for each member.
        sparse: Whether the read returns a sparse store as stored; every other read is
            dense.
    """

    index: int | None = None
    shape: ReadShape = ReadShape.FLAT
    sparse: bool = False

    @classmethod
    def from_table(
        cls, table: AnnData, expr: Column, query_axis: Literal["obs", "var"] = AnnDataCONST.OBS
    ) -> Self:
        """Resolve and check the storage location a column addresses.

        Args:
            table: The table to resolve against.
            expr: The column being read.
            query_axis: The axis the result aligns to; see :class:`~.CompiledExpr` for how
                axes resolve.

        Returns:
            An instance holding the resolved location, with an identity ``fn`` the caller
            replaces with the read.

        Raises:
            NotImplementedError: If the column resolves to ``obsp`` or ``varp``.
            InvalidDtypeError: If the column addresses a different table.
            KeyError: If the field resolves to no single store.
            CompileLookUpError: If the field is missing from its axis, repeats in its id
                column, names a metadata column of the other axis, or names an index value
                of the query axis.
        """
        table_key = get_query_keys(expr, table, strict=True)
        #
        if table_key in (ad.A.obsp, ad.A.varp):
            msg = f"Table key {table_key} is not supported for selection."
            raise NotImplementedError(msg)
        #
        column_key = expr.column_key
        axis = table_key.dim if table_key != ad.A.layers else None
        shape = _read_shape(table_key, column_key)
        #
        if table_key in (ad.A.layers, ad.A.varm, ad.A.obsm) or axis == query_axis:
            if table_key in (ad.A.obs, ad.A.var):
                column_key = cls._metadata_key(table, table_key, column_key, query_axis)
            elif shape is not ReadShape.RAGGED:
                column_key = table_key[column_key]
            index = None
        else:
            index, column_key = cls._get_valid_axis_index(
                table, expr, table_key, query_axis, axis
            )
        #
        return cls(
            fn=lambda x: x,
            table_key=table_key,
            column_key=column_key,
            axis=axis,
            query_axis=query_axis,
            index=index,
            instance_key=expr.instance_key,
            field=expr.field,
            shape=shape,
        )

    @staticmethod
    def _metadata_key(
        table: AnnData,
        table_key: ad.MetaAcc,
        column_key: str,
        query_axis: Literal["obs", "var"],
    ) -> ad.AdRef:
        """Address a column of the ``obs`` or ``var`` frame, or its index by name.

        Raises:
            CompileLookUpError: If ``column_key`` names neither a column nor the index.
        """
        frame = table[table_key]
        if column_key in frame:
            return table_key[column_key]
        if column_key == frame.index.name:
            return table_key.index
        raise CompileLookUpError(column_key, table_key, query_axis, table_key.dim)

    @staticmethod
    def _get_valid_axis_index(
        table: AnnData,
        expr: Column,
        table_key: ad.MetaAcc,
        query_axis: Literal["obs", "var"],
        axis: Literal["obs", "var"],
    ) -> tuple[int, ad.LayerAcc]:
        """Return the position ``expr`` pins on ``axis`` and the layer it reads.

        Raises:
            CompileLookUpError: If the field is absent from, or repeats in, its id column.
        """
        lookup = table_key[None] if expr.id_column is None else table_key[expr.id_column]
        ids = pd.Index(table[lookup])
        #
        if expr.field not in ids or not ids.is_unique:
            field = expr.field in table[lookup]
            raise CompileLookUpError(
                expr.field, table_key, query_axis, axis, is_unique=ids.is_unique, exists=field
            )
        #
        index = int(ids.get_indexer(_as_list(expr.field, allow_none=True))[0])
        layer_name = None if expr.layer_name == AnnDataCONST.X else expr.layer_name
        table_key = ad.A.layers[layer_name]
        #
        return index, table_key

    @property
    def display_name(self) -> str | ad.AdRef:
        """Return the name a message gives this read, its field if set and else its store.

        The name ignores aliases, and the primary matrix is named ``X``.
        """
        if self.field is not None:
            return self.field
        if self.column_key is None or self.column_key == ad.A.X:
            return AnnDataCONST.X
        return self.column_key


class CompiledValidator:
    """Checks and derivations shared by the compilers of nodes that combine operands."""

    @staticmethod
    def check_mixed_axis(operands: tuple[_AnnDataExpr, ...]) -> None:
        """Raise :class:`~.CompileError` if ``operands`` align to more than one axis.

        A flat operand aligns to its query axis and any other to its store's axis; a whole
        layer aligns to neither.
        """
        axes = {o.query_axis if o.shape is ReadShape.FLAT else o.axis for o in operands}
        if len(axes - {None}) > 1:
            raise CompileError(CompileError.MIXED_AXIS, *tuple(sorted(axes - {None})))

    @staticmethod
    def compiled_return_type(
        operands: tuple[_AnnDataExpr, ...],
    ) -> Literal["values", "scalar"]:
        """Return ``scalar`` when every operand is a scalar, otherwise ``values``."""
        return (
            QueryCONST.SCALAR
            if all(o.return_type == QueryCONST.SCALAR for o in operands)
            else QueryCONST.VALUES
        )

    @staticmethod
    def get_broadcast_axis(o: _AnnDataExpr, shape: ReadShape) -> int:
        """Return the axis a flat read of ``o`` gains to broadcast against a ``shape`` read.

        The read becomes a column, except along ``var`` beside a spanning read, where it
        becomes a row.
        """
        return 1 if shape is ReadShape.WIDE or o.query_axis == AnnDataCONST.OBS else 0


def broadcast_operands(
    operands: tuple[_AnnDataExpr, ...], datas: Sequence[Any]
) -> list[np.ndarray | ak.Array]:
    """Return ``datas``, the reads of ``operands``, aligned to combine element-wise.

    A pandas read lifts to a :class:`~numpy.ma.MaskedArray`. When the operands combine to
    a spanning or wide shape, a flat read gains the axis it broadcasts along. A ragged
    operand makes the combination ragged, so then every read keeps its shape.
    """
    ds = [d if isinstance(d, (ak.Array, np.ndarray)) else np.ma.asanyarray(d) for d in datas]
    shape = max(operand.shape for operand in operands)
    if shape not in (ReadShape.SPANNING, ReadShape.WIDE):
        return ds
    return [
        (
            np.expand_dims(d, CompiledValidator.get_broadcast_axis(o, shape))
            if np.ndim(d) == 1
            else d
        )
        for o, d in zip(operands, ds, strict=True)
    ]


@dataclass(frozen=True)
class _KeptRows:
    """A table paired with the positions a flat filter keeps along the query axis."""

    table: AnnData
    positions: np.ndarray

    @classmethod
    def from_mask(cls, table: AnnData, mask: _AnnDataExpr) -> Self:
        """Pair ``table`` with the positions the flat ``mask``, read on all of it, keeps.

        A missing mask entry keeps nothing.
        """
        return cls(table, np.flatnonzero(fill_mask(mask(table))))


class _AnnDataSelector:
    """Reads the data a compiled column addresses, at the kept positions when given."""

    N_AXES: ClassVar[int] = 2
    """A table spans two axes, so a read is at most two-dimensional."""

    @staticmethod
    def _to_dense(
        _x: np.ndarray | np.ma.MaskedArray | spmatrix | sparray | da.Array,
    ) -> np.ndarray | np.ma.MaskedArray | da.Array:
        """Densify a sparse read; every other read passes through uncopied."""
        if np.ma.isMaskedArray(_x):
            return np.ma.asanyarray(_x)  # keeps both the mask and the buffer
        if isinstance(_x, np.ndarray):
            return np.asarray(_x)  # strips ArrayView; shares the buffer
        if issparse(_x):
            return np.asarray(_x.toarray())
        return _x

    @staticmethod
    def _ragged_dtype(values: ak.Array) -> np.dtype | None:
        """Return the dtype of a ragged field's primitive, ``str`` for a string field.

        ``None`` when the field is a record or union, which has no single primitive.
        """
        node = values.type.content
        while not isinstance(node, ak.types.NumpyType):
            if node.parameter("__array__") in ("string", "bytestring"):
                return np.dtype(str)
            if not hasattr(node, "content"):  # a record or union has no single primitive
                return None
            node = node.content
        return np.dtype(node.primitive)

    @staticmethod
    def data_from_table(
        table: AnnData | _KeptRows,
        column_key: str | ad.AdRef,
        axis: Literal["obs", "var"] | None,
        index: int | None,
        *,
        shape: ReadShape = ReadShape.FLAT,
        query_axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    ) -> pd.api.extensions.ExtensionArray | pd.Series | np.ndarray | ak.Array:
        """Return the values a compiled column addresses in ``table``.

        Args:
            table: The table to read, optionally paired with the positions a flat filter
                keeps along ``query_axis``. A read bound to the other axis reads whole.
            column_key: The resolved location to read, or the ragged field name.
            axis: The axis the read resolves on, ``None`` for a layer.
            index: The position pinned on ``axis``, ``None`` when nothing is pinned.
            shape: The shape of the read.
            query_axis: The axis the kept positions index.

        Returns:
            A pandas extension array for metadata; a :class:`~pandas.Series` for an axis
            index addressed by name, indexed by the kept positions when given; an array
            for a matrix read, densified when sparse and raveled for a pinned position;
            an ``obsm`` or ``varm`` store as stored; or an :class:`~awkward.Array` for a
            ragged ``obsm`` field.
        """
        table, positions = (
            (table.table, table.positions) if isinstance(table, _KeptRows) else (table, None)
        )
        along = slice(None) if positions is None else positions
        if shape is ReadShape.RAGGED:
            values = _get_awkward_field_from_iter(column_key, table=table)
            return values if positions is None or axis != query_axis else values[positions]
        if column_key in (ad.A.obs.index, ad.A.var.index):
            values = table[column_key.acc].index
            return pd.Series(
                values if positions is None else values[positions], index=positions
            )
        if index is None and positions is None:
            return _AnnDataSelector._to_dense(table[column_key])
        #
        values = table[column_key]
        dims = AnnDataCONST.AXES if axis is None or index is not None else (axis,)
        picks = {query_axis: along} if index is None else {query_axis: along, axis: index}
        indexer = tuple(picks.get(dim, slice(None)) for dim in dims)
        out = _AnnDataSelector._to_dense(values[indexer if len(indexer) > 1 else indexer[0]])
        return np.ravel(out) if index is not None and out.ndim > 1 else out

    @staticmethod
    def block_from_table(
        table: AnnData | _KeptRows,
        column_key: ad.AdRef,
        *,
        shape: ReadShape,
        query_axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    ) -> np.ndarray | spmatrix | sparray:
        """Return the spanning or wide store ``column_key`` addresses, as stored.

        A sparse matrix stays sparse, and a frame-valued store gives its values. Only the
        kept positions are read along ``query_axis`` when given.
        """
        table, positions = (
            (table.table, table.positions) if isinstance(table, _KeptRows) else (table, None)
        )
        values = table[column_key]
        if isinstance(values, pd.DataFrame):
            values = values.to_numpy()
        if positions is None:
            return values
        dims = AnnDataCONST.AXES if shape is ReadShape.SPANNING else (query_axis,)
        return values[tuple(positions if dim == query_axis else slice(None) for dim in dims)]

    @staticmethod
    def block_names(
        table: AnnData,
        column_key: ad.AdRef,
        *,
        shape: ReadShape,
        query_axis: Literal["obs", "var"] = AnnDataCONST.OBS,
    ) -> list[Any]:
        """Return the column names of a spanning or wide store's block.

        A spanning read takes the opposite axis's names, a frame-valued store its columns,
        and an array-valued store ``<store>_<i>`` by position.
        """
        if shape is ReadShape.SPANNING:
            return list(table.var_names if query_axis == AnnDataCONST.OBS else table.obs_names)
        values = table[column_key]
        if isinstance(values, pd.DataFrame):
            return list(values.columns)
        return [f"{column_key.k}_{at}" for at in range(values.shape[1])]

    @staticmethod
    def dtype_from_table(
        table: AnnData, column_key: str | ad.AdRef, *, shape: ReadShape = ReadShape.FLAT
    ) -> np.dtype | pd.api.extensions.ExtensionDtype | None:
        """Return the dtype of the data a compiled column addresses, without densifying it.

        Args:
            table: The table to read.
            column_key: The resolved location to read, or the ragged field name.
            shape: The shape of the read.

        Returns:
            The read's numpy or pandas dtype; for a ragged field, the numpy dtype of its
            primitive, ``str`` for a string field. ``None`` when the read has no single
            dtype, such as a ragged record or a frame stored in ``obsm``.
        """
        if shape is ReadShape.RAGGED:
            return _AnnDataSelector._ragged_dtype(
                _get_awkward_field_from_iter(column_key, table=table)
            )
        if column_key in (ad.A.obs.index, ad.A.var.index):
            return table[column_key.acc].index.dtype
        return getattr(table[column_key], "dtype", None)


class _TableSelector:
    """Copies a table restricted to the rows, elements, and fields a compiled plan selects."""

    @staticmethod
    def _narrowing(
        columns: tuple[_AnnDataExpr, ...], table: AnnData
    ) -> tuple[set[str], set[str]]:
        """Return the variables and ``obs`` columns the compiled projections read.

        Args:
            columns: The compiled projections.
            table: The table the projections were compiled against.

        Returns:
            The ``var_names`` and the ``obs`` column names read, each empty when no
            projection reads one.
        """
        var_names = {
            table.var_names[column.index]
            for column in columns
            if column.table_key == ad.A.var and column.index is not None
        }
        obs_columns = {
            column.column_key.idx
            for column in columns
            if column.table_key == ad.A.obs
            and column.index is None
            and column.column_key != ad.A.obs.index
        }
        return var_names, obs_columns

    @staticmethod
    def _mask_matrices(table: AnnData, mask: np.ndarray) -> None:
        """Mask the primary matrix and every layer of ``table`` where ``mask`` is ``False``.

        A sparse matrix or layer is densified first.
        """
        if table.X is not None:
            table.X = np.ma.masked_array(
                table.X.toarray() if issparse(table.X) else table.X, mask=~mask
            )
        for name in list(table.layers):
            data = table.layers[name]
            table.layers[name] = np.ma.masked_array(
                data.toarray() if issparse(data) else data, mask=~mask
            )

    @staticmethod
    def _keep_ragged(table: AnnData, mask: ak.Array, column_key: str) -> None:
        """Keep in the ragged store ``column_key`` reads only the elements ``mask`` keeps."""
        store = column_key.split(AnnDataCONST.AWKWARD_ARRAY_ID_SEP, maxsplit=1)[0]
        table.obsm[store] = table.obsm[store][mask]

    @staticmethod
    def _mask_store(table: AnnData, mask: np.ndarray, store: ad.MultiAcc) -> None:
        """Mask the wide ``store`` of ``table`` where ``mask`` is ``False``."""
        stores = table.obsm if store.dim == AnnDataCONST.OBS else table.varm
        stores[store.k] = np.ma.masked_array(stores[store.k], mask=~mask)

    @staticmethod
    def _apply_mask(
        table: AnnData,
        mask_expr: _AnnDataExpr | None,
        mask: np.ndarray | ak.Array | None,
        var_kept: np.ndarray | slice,
        axis: Literal["obs", "var"],
    ) -> AnnData:
        """Return a copy of ``table`` with the filled ``mask`` applied in its read shape.

        ``mask`` is read on the table before its ``var`` narrowing, so ``var_kept``, the
        narrowing already applied to ``table``, cuts it to match.
        """
        if mask_expr is None:
            return table.copy()
        if mask_expr.shape is ReadShape.FLAT:
            return (table[mask] if axis == AnnDataCONST.OBS else table[:, mask]).copy()
        #
        subset = table.copy()
        if mask_expr.shape is ReadShape.SPANNING:
            _TableSelector._mask_matrices(subset, mask[:, var_kept])
            return subset
        if mask_expr.shape is ReadShape.RAGGED:
            _TableSelector._keep_ragged(subset, mask, mask_expr.column_key)
            return subset
        store = mask_expr.column_key
        kept = mask if store.dim == AnnDataCONST.OBS else mask[var_kept]
        _TableSelector._mask_store(subset, kept, store)
        return subset

    @staticmethod
    def select_table(
        table: AnnData,
        columns: tuple[_AnnDataExpr, ...],
        mask_expr: _AnnDataExpr | None,
        axis: Literal["obs", "var"],
    ) -> AnnData:
        """Return a copy of ``table`` restricted to the rows and fields the clauses select.

        A flat mask subsets ``table`` along ``axis``, and a store bound to the other axis
        is not filtered by it. A ragged mask keeps the elements it selects in its store; a
        spanning mask masks the primary matrix and every layer, densified, and a wide mask
        masks its own store. A missing mask entry selects nothing. Fields narrow to the
        ``var`` features and ``obs`` columns the projections read, which also narrows a
        ``varm`` store; when ``obs`` columns narrow, the region, instance, and sampleid key
        columns are kept too, and ``uns`` is always kept.

        Args:
            table: The relation the clauses were compiled against.
            columns: The compiled projections, which narrow the copy's fields.
            mask_expr: The compiled filter, or ``None`` when the plan has none.
            axis: The axis the plan selects along.

        Raises:
            QueryMaskShapeError: If the mask is wide and no projection reads its store.
        """
        mask = None if mask_expr is None else fill_mask(mask_expr(table))
        #
        if (
            mask_expr is not None
            and mask_expr.shape is ReadShape.WIDE
            and not any(
                column.shape is ReadShape.WIDE and column.column_key == mask_expr.column_key
                for column in columns
            )
        ):
            raise QueryMaskShapeError(axis, str(mask_expr.column_key))
        var_names, obs_columns = _TableSelector._narrowing(columns, table)
        var_kept = table.var_names.isin(var_names) if var_names else slice(None)
        #
        subset = _TableSelector._apply_mask(
            table[:, var_kept] if var_names else table, mask_expr, mask, var_kept, axis
        )
        if obs_columns:
            attrs = subset.uns.get(TableModel.ATTRS_KEY) or {}
            keys = {
                attrs.get(TableModel.REGION_KEY_KEY),
                attrs.get(TableModel.INSTANCE_KEY),
                get_sidus_keys(subset)[2],
            }
            subset.obs = subset.obs.loc[:, subset.obs.columns.isin(obs_columns | keys)]
        return subset
