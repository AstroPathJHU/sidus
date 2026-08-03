"""The AnnData backend: resolves and evaluates the query IR against AnnData.

Everything that knows about AnnData's storage layout lives here, so the IR in
:mod:`sidus.tools.query._expr` stays neutral.

Columns are resolved against a *schema* when the plan is compiled, and the
resulting :class:`~sidus.tools.query._compiler.CompiledExpr` is executed against
data afterwards -- the same split a SQL compiler makes between catalog lookup
and query execution. Resolution is what determines a column's axis and whether
it is ragged, so it cannot be deferred to execution without losing the
compile-time checks that make ragged combination safe.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from functools import reduce
from numbers import Number
from typing import Any, ClassVar, Literal

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData
from anndata import acc as ad
from scipy.sparse import csr_matrix, issparse, isspmatrix_coo

from sidus.tools.query._compiler import BaseCompiler, CompiledExpr, CompileError
from sidus.tools.query._expr import (
    Agg,
    Alias,
    Column,
    Join,
    Select,
    Where,
)
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.utils._tables import (
    _get_one_table_value_key,
    _validate_table_key_lookup_value,
    get_sidus_keys,
)
from sidus.utils._utils import _as_list

TableKey = ad.MetaAcc | ad.MultiMapAcc | ad.GraphMapAcc | ad.LayerAcc | ad.LayerMapAcc | None


def is_awkfield(column: Column, table_key: TableKey = None) -> bool:
    """Whether ``column`` addresses a ragged (awkward) obsm field.

    A ``':'`` in the field name denotes ragged access, but only for obsm --
    the same character is unremarkable elsewhere.
    """
    is_table_key_obsm = (table_key or column.table_key) in (None, ad.A.obsm, "obsm")
    return column.field is not None and ":" in column.field and is_table_key_obsm


def awkward_source(column: Column) -> str | None:
    """Return the obsm key a ragged column reads from, or ``None``.

    Two ragged columns share an element-wise layout only when this matches.
    """
    if column.field is None or ":" not in column.field:
        return None
    return column.field.split(":")[0]


def get_query_keys(
    column: Column,
    table: AnnData,
    element_id: str | None = None,
    *,
    strict: bool = False,
) -> TableKey:
    """Resolve the AnnData location holding ``column``'s field.

    Args:
        column: The column to resolve.
        table: Table to search for the column's ``field``.
        element_id: Table element key being evaluated. When both this and the
            column's ``table_name`` are set, a mismatch means the column does
            not apply to this table.
        strict: Whether a missing field raises instead of returning ``None``.

    Returns:
        The resolved table value location, such as ``A.obs`` or ``A.var``, or
        ``None`` when this column does not apply to the table.

    Examples:
        >>> get_query_keys(Column(field="phenotype"), adata, "cell_table")
        'obs'
        >>> get_query_keys(Column(field="gene_name", table_key="var"), adata)
        'var'
    """
    if (None in (element_id, column.table_name) or column.table_name == element_id) and (
        None in (column.dtype, get_sidus_keys(table)[0])
        or column.dtype == get_sidus_keys(table)[0]
    ):
        args = (table, column.field, column.var_column, column.layer_name, column.table_key)
        return _get_one_table_value_key(*args, required=strict)
    return None


def awkward_field(array: ak.Array, path: list[str]) -> ak.Array:
    """Walk ``path`` into a ragged record array.

    ``sidus.utils._tables._get_awkward_field_from_iter`` does the same walk but
    dereferences ``table.obsm`` unconditionally, so its ``array=`` branch raises
    on a ``None`` table. It is only reachable from dead code, so it is left
    alone rather than changed from here.
    """
    for group in path:
        if group not in ak.fields(array):
            msg = f"Invalid Awkward field {group!r}. Expected one of {ak.fields(array)!r}."
            raise ValueError(msg)
        array = array[group]
    return array


def to_dense(_x: np.ndarray | csr_matrix) -> np.ndarray:
    """Return a dense, owned array, ravelling a trailing singleton dimension."""
    if isinstance(_x, np.ndarray) and _x.base is not None:
        _x = _x.copy()
    #
    if isspmatrix_coo(_x):
        _x = csr_matrix(_x)  # COO is not subscriptable
    #
    if issparse(_x):
        _x.eliminate_zeros()
        # ``todense`` returns np.matrix, which is always 2-D and breaks the
        # isinstance dispatch below; asarray keeps it a plain ndarray.
        _x = np.asarray(_x.todense())
    #
    if _x.ndim >= 1 and _x.shape[-1] == 1:
        return np.ravel(_x)
    #
    return _x


class _AnnDataSelector:
    """Reads the data a column addresses. Applies no filtering."""

    @classmethod
    def get_layer(
        cls,
        table: AnnData,
        axis: str = "obs",
        layer: ad.LayerAcc | None = None,
        column: Column | None = None,
        idx: np.ndarray | None = None,
    ) -> np.ndarray:
        """Read a layer, optionally restricted to ``idx`` along the other axis."""
        if layer is None:
            layer = (
                ad.A.layers[None]
                if column.layer_name == "X"
                else ad.A.layers[column.layer_name]
            )
        if idx is None:
            return table[layer]
        return table[layer][idx] if axis == "var" else table[layer][:, idx]

    @classmethod
    def validate_lookup_keys(
        cls, table: AnnData, column: Column, table_key: TableKey = None
    ) -> tuple[TableKey, str | None]:
        """Resolve and check the storage location a column addresses."""
        verified = _validate_table_key_lookup_value(
            column.field, column.var_column, column.layer_name, table_key
        )
        if table_key is None:
            table_key = get_query_keys(column, table, strict=True)
        if table_key in (ad.A.obsp, ad.A.varp):
            msg = f"Table key {table_key} is not supported for selection."
            raise NotImplementedError(msg)
        return table_key, verified

    @classmethod
    def select_data(
        cls,
        table: AnnData,
        column: Column,
        axis: str = "obs",
        table_key: TableKey = None,
    ) -> pd.Series | np.ndarray | ak.Array:
        """Return the data ``column`` addresses in ``table``."""
        table_key, verified = cls.validate_lookup_keys(table, column, table_key)
        #
        if is_awkfield(column, table_key):
            source = awkward_source(column)
            return awkward_field(table[table_key[source]], column.field.split(":")[1:])
        #
        if table_key in (ad.A.layers, ad.A.varm, ad.A.obsm) or table_key.dim == axis:
            return to_dense(table[table_key[verified]])
        #
        lookup = table_key[None] if column.var_column is None else table_key[column.var_column]
        var_index = pd.Index(table[lookup]).get_indexer(_as_list(column.field))
        return to_dense(cls.get_layer(table, axis, column=column, idx=var_index))


class _Evaluator:
    """Applies a comparison operator to selected data.

    Dispatch is by container type: pandas, awkward, and numpy each need a
    different spelling of the same comparison.
    """

    NUMPY_OPERATORS: ClassVar[dict[Operator, Callable[..., Any]]] = {
        Operator.EQ: np.equal,
        Operator.NE: np.not_equal,
        Operator.GT: np.greater,
        Operator.LT: np.less,
        Operator.GE: np.greater_equal,
        Operator.LE: np.less_equal,
        Operator.IN: np.isin,
        Operator.NOT_IN: lambda x, y: ~np.isin(x, y),
        Operator.BETWEEN: lambda x, y: np.logical_and(
            np.greater_equal(x, y[0]), np.less_equal(x, y[1])
        ),
        Operator.BITWISE_AND: np.bitwise_and,
        Operator.BITWISE_OR: np.bitwise_or,
    }

    @staticmethod
    def _eval_numpy(array: np.ndarray, op: Operator, value: Any) -> np.ndarray:
        """Apply the operator with NumPy semantics."""
        return _Evaluator.NUMPY_OPERATORS[op](array, value)

    @staticmethod
    def _eval_pandas(array: pd.Series, op: Operator, value: Any) -> pd.Series:
        """Apply the operator to a labeled Series."""
        if op == Operator.IN:
            return array.isin(value)
        if op == Operator.NOT_IN:
            return ~array.isin(value)
        if op == Operator.BETWEEN:
            # Model validation guarantees a two-item numeric sequence.
            lower, upper = value
            return array.between(lower, upper, inclusive="both")
        return getattr(array, op.value)(value)

    @staticmethod
    def _awk_is_in(values: ak.Array, value: list[str | Number]) -> ak.Array:
        """Apply the ``in`` filter to a ragged array."""
        if isinstance(value[0], str):
            return ak.str.is_in(values, value)  # pylint: disable=no-member
        # A regular array can go through NumPy directly.
        if isinstance(value[0], Number) and len(np.unique_values(ak.num(values))) == 1:
            return ak.from_regular(np.isin(values, value))
        mask = ak.zeros_like(values, dtype=bool)
        for val in value:
            mask = mask | (values == val)
        return mask

    @staticmethod
    def _eval_awkward(array: ak.Array, op: Operator, value: Any) -> ak.Array:
        """Apply the operator to a ragged array, treating missing as False."""
        if op == Operator.IN:
            awk = _Evaluator._awk_is_in(array, value)
        elif op == Operator.NOT_IN:
            awk = ~_Evaluator._awk_is_in(array, value)
        else:
            awk = _Evaluator._eval_numpy(array, op, value)
        return ak.fill_none(awk, value=False)

    @staticmethod
    def evaluate(data: Any, op: Operator, value: Any) -> Any:
        """Apply ``op`` to ``data``, dispatching on the container type."""
        if isinstance(data, pd.Series):
            return _Evaluator._eval_pandas(data, op, value)
        if isinstance(data, ak.Array):
            return _Evaluator._eval_awkward(data, op, value)
        return _Evaluator._eval_numpy(data, op, value)

    @staticmethod
    def all_true(data: Any) -> Any:
        """Return an all-True mask shaped like ``data``."""
        if isinstance(data, ak.Array):
            return ak.ones_like(data, dtype=bool)
        if isinstance(data, pd.Series):
            return pd.Series(data=True, index=data.index)
        return np.ones(np.shape(data), dtype=bool)


class AnnDataCompiler(BaseCompiler):
    """Lowers the query IR into callables over an :class:`~anndata.AnnData`.

    Columns are resolved against ``schema`` at compile time, which is what
    determines each node's axis and raggedness. The resulting artifact is then
    reusable against any table sharing that schema.

    Args:
        schema: A representative table used to resolve columns.
        axis: The axis being selected along.
        strict: Whether an unresolvable column raises during compilation.

    Examples:
        >>> compiled = select(field="group", value=["A"]).compile(
        ...     AnnDataCompiler(adata)
        ... )
        >>> compiled(adata)
        array(['A', 'A'], dtype=object)
    """

    MIXED_AXIS: ClassVar[str] = (
        "Cannot combine predicates on different axes (%s and %s). Reduce one "
        "to the other's axis first."
    )
    MIXED_SOURCE: ClassVar[str] = (
        "Cannot combine ragged predicates from different sources (%r and %r); "
        "they have incompatible layouts. Reduce one with an 'any'/'all' "
        "aggregation first."
    )
    RAGGED_FILTER: ClassVar[str] = (
        "Cannot filter the flat column %r with a ragged predicate from %r. "
        "Wrap the predicate in an 'any' or 'all' aggregation to reduce it to "
        "the %r axis first."
    )
    NOT_A_MASK: ClassVar[str] = "A %r expression produces %r, not a boolean mask."
    UNSUPPORTED_AGG: ClassVar[str] = "Unsupported aggregation: %s."
    UNSUPPORTED_JOIN: ClassVar[str] = "Unsupported logical operator: %s."

    def __init__(
        self,
        schema: AnnData,
        axis: Literal["obs", "var"] = "obs",
        *,
        strict: bool = True,
    ):
        self.schema = schema
        self.axis = axis
        self.strict = strict

    def compile_column(self, expr: Column) -> CompiledExpr:
        """Read the data a column addresses, resolving it against the schema."""
        table_key, _ = _AnnDataSelector.validate_lookup_keys(self.schema, expr)
        ragged = is_awkfield(expr, table_key)
        return CompiledExpr(
            fn=lambda data: _AnnDataSelector.select_data(data, expr, self.axis, table_key),
            axis=getattr(table_key, "dim", None),
            jagged=ragged,
            source=awkward_source(expr) if ragged else None,
            kind="values",
        )

    def compile_alias(self, expr: Alias) -> CompiledExpr:
        """Names are metadata in memory, so this is the aliased expression."""
        return expr.expression.compile(self)

    def compile_where(self, expr: Where) -> CompiledExpr:
        """Apply a comparison, or an all-True mask when the value is a no-op."""
        column = expr.column.compile(self)
        if expr.is_noop():
            return column.replace(
                fn=lambda data: _Evaluator.all_true(column(data)), kind="mask"
            )
        operator_, value = expr.operator, expr.value
        return column.replace(
            fn=lambda data: _Evaluator.evaluate(column(data), operator_, value),
            kind="mask",
        )

    def _combined_shape(self, operands: tuple[CompiledExpr, ...]) -> dict[str, Any]:
        """Resolve the result shape of a join, rejecting incompatible operands.

        Raggedness wins: combining a ragged operand with a flat one broadcasts
        the flat values across each ragged row rather than reducing the ragged
        one, which would answer "some element matched each" instead of "the
        same element matched both".
        """
        axes = {operand.axis for operand in operands if operand.axis is not None}
        if len(axes) > 1:
            raise CompileError(self.MIXED_AXIS % tuple(sorted(axes)))
        #
        sources = {operand.source for operand in operands if operand.jagged}
        if len(sources) > 1:
            raise CompileError(self.MIXED_SOURCE % tuple(sorted(sources)))
        #
        return {
            "axis": next(iter(axes), None),
            "jagged": any(operand.jagged for operand in operands),
            "source": next(iter(sources), None),
            "kind": "mask",
        }

    def compile_join(self, expr: Join) -> CompiledExpr:
        """Combine predicates, broadcasting flat operands into ragged ones."""
        operands = tuple(operand.compile(self) for operand in expr.operands)
        shape = self._combined_shape(operands)
        #
        binary = {
            LogicalOperator.AND: operator.and_,
            LogicalOperator.OR: operator.or_,
            LogicalOperator.XOR: operator.xor,
        }
        if expr.operator == LogicalOperator.NOT:
            return CompiledExpr(fn=lambda data: ~operands[0](data), **shape)
        if expr.operator not in binary:
            raise CompileError(self.UNSUPPORTED_JOIN % expr.operator)
        #
        op = binary[expr.operator]
        return CompiledExpr(
            fn=lambda data: reduce(op, (operand(data) for operand in operands)),
            **shape,
        )

    def compile_agg(self, expr: Agg) -> CompiledExpr:
        """Reduce an expression by one dimension.

        Three cases, distinguished by what the operand is aligned to:

        - **ragged** -- collapse the ragged dimension, leaving a flat result on
          the same axis. This is the explicit ragged-to-flat boundary.
        - **unaligned** (``axis=None``, a layer or other 2-D representation) --
          collapse the *other* axis, leaving one value per entity on this
          compiler's join axis.
        - **flat** -- already one value per entity, so reduce to a scalar.
        """
        child = expr.column.compile(self)
        ragged, flat = self._reducers(expr.operator)
        reduces_to_mask = expr.operator in (AggregateOperator.ANY, AggregateOperator.ALL)
        kind = "mask" if reduces_to_mask else "values"
        #
        if child.jagged:
            return child.replace(
                fn=lambda data: ragged(child(data), axis=1),
                jagged=False,
                source=None,
                kind=kind,
            )
        if child.axis is None and child.kind == "values":
            # A representation spans both axes; reduce away the one we are not
            # selecting along so the result lines up with the join axis.
            over = 1 if self.axis == "obs" else 0
            return child.replace(
                fn=lambda data: flat(child(data), axis=over), axis=self.axis, kind=kind
            )
        return child.replace(fn=lambda data: flat(child(data)), axis=None, kind="scalar")

    def _reducers(self, op: AggregateOperator) -> tuple[Callable, Callable]:
        """Return the ragged and flat reducers for an aggregation operator."""
        reducers = {
            AggregateOperator.ANY: (ak.any, np.any),
            AggregateOperator.ALL: (ak.all, np.all),
            AggregateOperator.MEAN: (ak.mean, np.mean),
        }
        if op not in reducers:
            raise CompileError(self.UNSUPPORTED_AGG % op)
        return reducers[op]

    def compile_select(self, expr: Select) -> CompiledExpr:
        """Project columns, applying the filter when one is present."""
        columns = tuple(column.compile(self) for column in expr.columns)
        if expr.where is None:
            return self._project(columns)
        #
        mask = expr.where.compile(self)
        if mask.kind != "mask":
            raise CompileError(self.NOT_A_MASK % (expr.where.kind, mask.kind))
        #
        for node, column in zip(expr.columns, columns, strict=True):
            if mask.jagged and not column.jagged:
                name = getattr(node, "field", None) or node.kind
                raise CompileError(self.RAGGED_FILTER % (name, mask.source, mask.axis))
        #
        if not columns:
            return mask
        projected = self._project(columns)
        return projected.replace(fn=lambda data: projected(data)[mask(data)])

    @staticmethod
    def _project(columns: tuple[CompiledExpr, ...]) -> CompiledExpr:
        """Return the single projected column, or a tuple of them."""
        if len(columns) == 1:
            return columns[0]
        return CompiledExpr(
            fn=lambda data: tuple(column(data) for column in columns),
            axis=next((c.axis for c in columns if c.axis), None),
            kind="values",
        )
