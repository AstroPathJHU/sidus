"""What both engines share when they lower a grouped plan.

An engine's group step forms the groups and reduces each operand its own way; what the
engines share is what the plan's grouping clause means for the result: which key values
can name a group, the grouped relation's layout (its keys and then each reduction's columns,
by position), the order, membership, and identities it is finished with, the columns it
projects, and the one read of every key the clause lowers to. Those live here, beside
the engines, so the engines agree on the clause's meaning and differ only in their
reduction routes.
"""

from collections.abc import Callable, Hashable, Mapping, Sequence
from enum import Enum
from itertools import product, zip_longest
from typing import Any

import numpy as np
import pandas as pd

from sidus.logging.exceptions import CompileError
from sidus.tools._query._compiler import CompiledExpr
from sidus.tools._query._expr import Column, GroupBy, Projection, Select
from sidus.tools._query._types import AggregateOperator, GroupOrder, GroupPairing


class KeyRefusal(Enum):
    """A condition refusing a grouping key, valued by its :class:`~.CompileError` format.

    Members are declared in the order :func:`~.compile_keys` raises them.
    """

    SHAPE = CompileError.KEY_SHAPE
    GEOMETRY = CompileError.GEOMETRY_VALUE
    FOREIGN = CompileError.FOREIGN_GROUP


def refuse_key(
    name: str | None, dtype: Any, listed: Sequence[Any], *, shaped: bool = True
) -> dict[KeyRefusal, Any]:
    """Return each condition refusing a key, read as ``dtype``, with the offender it names.

    A key is accepted when it is ``shaped``, a column of the plan's axis holding one value or
    one list of values per row, and is not floating-point. The values among ``listed``, those
    the explicit sequence lists for this key, outside a categorical key's categories are
    refused too.
    """
    refusals = {}
    if not shaped or pd.api.types.is_float_dtype(dtype):
        refusals[KeyRefusal.SHAPE] = name
    if isinstance(dtype, pd.CategoricalDtype):
        foreign = [value for value in listed if value not in dtype.categories]
        if foreign:
            refusals[KeyRefusal.FOREIGN] = (name, foreign, list(dtype.categories))
    return refusals


def compile_keys(
    expr: GroupBy,
    compile_key: Callable[
        [Column, list[Any]], tuple[CompiledExpr | None, Mapping[KeyRefusal, Any]]
    ],
) -> dict[Column, CompiledExpr]:
    """Return each key of ``expr`` compiled by ``compile_key``, by key node, in key order.

    ``compile_key`` is given the key and the values the explicit group sequence lists for it,
    and returns its read, ``None`` for a key refused before it compiles, with its refusals
    as :func:`~.refuse_key` gives them. Every key is compiled first, then the first
    :class:`~.KeyRefusal` any key meets raises once, naming each of its offenders.
    """
    reads, offenders = {}, {}
    for key, listed in zip_longest(expr.keys, expr.groups or (), fillvalue=()):
        read, refusals = compile_key(key, list(listed))
        for condition, offender in refusals.items():
            offenders.setdefault(condition, []).append(offender)
        if read is not None:
            reads[key] = read
    refused = next((condition for condition in KeyRefusal if condition in offenders), None)
    if refused is not None:
        raise CompileError(refused.value, offenders[refused])
    return reads


def compile_projection(
    expr: Select,
    compile_entry: Callable[[Projection], CompiledExpr],
    compile_operand: Callable[[Projection], tuple[CompiledExpr, Sequence[Hashable]]],
) -> tuple[tuple[CompiledExpr, ...], tuple[Sequence[Hashable], ...]]:
    """Return the reductions of ``expr`` compiled, in projection order, and each entry's names.

    A key entry is named by its read from ``compile_entry``; ``compile_operand`` returns a
    reduction's operand read with its output column names.
    """
    operands, names = [], []
    for entry, source in zip(expr.column, expr.grouped_sources(), strict=True):
        if source in expr.groupby.keys:
            names.append([compile_entry(entry).output_label])
            continue
        read, labels = compile_operand(source)
        operands.append(read)
        names.append(labels)
    return tuple(operands), tuple(names)


def finish_groups(
    relation: pd.DataFrame, groupby: GroupBy, reducers: Mapping[int, AggregateOperator]
) -> pd.DataFrame:
    """Impose the plan's group order and the reduced dtypes on a first-seen relation.

    Each reduced column takes :meth:`~.AggregateOperator.reduced_dtype`. ``sorted`` orders
    by category order for a categorical key and by value otherwise. The values the plan lists
    fix membership and order. Their groups are every combination under ``grid``, the first
    key varying slowest, or the values paired by position under ``zip``; an observed group
    outside them is dropped, and one the relation lacks takes each reduced column's identity.

    Args:
        relation: The grouped relation, one row per observed group in first-seen order, its
            keys and then its reduced columns found by position.
        groupby: The plan's grouping.
        reducers: Each reduced column's operator, by column position.
    """
    keys = list(relation.columns[: len(groupby.keys)])
    relation = relation.astype(
        {
            relation.columns[at]: AggregateOperator.reduced_dtype(op, relation.dtypes.iloc[at])
            for at, op in reducers.items()
        }
    )
    if groupby.groups is None:
        if groupby.order is GroupOrder.SORTED:
            relation = relation.sort_values(keys, kind="stable")
        return relation.reset_index(drop=True)
    #
    listed = list(
        product(*groupby.groups)
        if groupby.pairing is GroupPairing.GRID
        else zip(*groupby.groups, strict=True)
    )
    out = pd.DataFrame(
        {
            key: pd.Series([group[at] for group in listed], dtype=relation[key].dtype)
            for at, key in enumerate(keys)
        }
    )
    found = pd.MultiIndex.from_frame(relation[keys]).get_indexer(pd.MultiIndex.from_frame(out))
    # an absent group's index, -1, reads the identity appended after the observed rows
    reduced = {
        label: np.append(column.to_numpy(), AggregateOperator.ident(reducers[at]))[found]
        for at, (label, column) in enumerate(
            relation.iloc[:, len(keys) :].items(), start=len(keys)
        )
    }
    return out.join(pd.DataFrame(reduced, index=out.index))


def refuse_unprojected(plan: Select) -> None:
    """Refuse a grouped plan that projects nothing."""
    if not plan.column:
        fields = [key.field for key in plan.groupby.keys]
        raise CompileError(CompileError.UNPROJECTED_GROUPING, fields)


def project_groups(
    relation: pd.DataFrame,
    groupby: GroupBy,
    sources: Sequence[Projection],
    names: Sequence[Sequence[Hashable]],
) -> pd.DataFrame:
    """Return the grouped relation's projected columns, in projection order, under their names.

    A key source reads its key's column. The reduction sources, in order, read the columns
    after the keys, each as many as it has names.

    Args:
        relation: The finished grouped relation, its keys and then its reduced columns found
            by position.
        groupby: The plan's grouping.
        sources: Each projection entry's grouping key or reduction.
        names: Each source's output column names.
    """
    positions = []
    after = len(groupby.keys)
    for source, labels in zip(sources, names, strict=True):
        if source in groupby.keys:
            positions.append(groupby.keys.index(source))
            continue
        positions.extend(range(after, after + len(labels)))
        after += len(labels)
    #
    flat = [name for labels in names for name in labels]
    return relation.iloc[:, positions].set_axis(flat, axis=1)
