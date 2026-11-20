"""What both engines share when they lower a grouped plan.

An engine's group step forms the groups and reduces each operand its own way; what the
engines share is what the plan's grouping clause means for the result: which key values
can name a group and the order, membership, and identities the grouped relation is
finished with, and the one read of every key the clause lowers to. Those live here, beside
the engines, so the engines agree on the clause's meaning and differ only in their
reduction routes.
"""

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from sidus.logging.exceptions import CompileError
from sidus.tools._query._compiler import CompiledExpr
from sidus.tools._query._expr import Alias, Column, GroupBy
from sidus.tools._query._types import AggregateOperator, GroupOrder


def refuse_key(
    name: str | None, dtype: Any, listed: Sequence[Any], *, shaped: bool = True
) -> None:
    """Refuse a key, read as ``dtype``, when it cannot name a group.

    A key is accepted when it is ``shaped``, a column of the plan's axis holding one value or
    one list of values per row, and is not floating-point. A value among ``listed``, those
    the explicit sequence lists for this key, outside a categorical key's categories is
    refused too.
    """
    if not shaped or pd.api.types.is_float_dtype(dtype):
        raise CompileError(CompileError.KEY_SHAPE, name)
    if not isinstance(dtype, pd.CategoricalDtype):
        return
    for value in listed:
        if value not in dtype.categories:
            raise CompileError(CompileError.FOREIGN_GROUP, value, name, list(dtype.categories))


def compile_keys[Read: CompiledExpr](
    expr: GroupBy, compile_key: Callable[[Column | Alias, list[Any]], Read]
) -> dict[Column | Alias, Read]:
    """Return each key of ``expr`` compiled by ``compile_key``, by key node, in key order.

    ``compile_key`` is given the key and the values the explicit group sequence lists for it.
    """
    listed = expr.listed_groups or ()
    return {
        key: compile_key(key, [group[at] for group in listed])
        for at, key in enumerate(expr.keys)
    }


def finish_groups(
    relation: pd.DataFrame, groupby: GroupBy, reducers: Mapping[Hashable, AggregateOperator]
) -> pd.DataFrame:
    """Impose the plan's group order and the reduced dtypes on a first-seen relation.

    Each reduced column takes :meth:`~.AggregateOperator.reduced_dtype`. ``sorted`` orders
    by category order for a categorical key and by value otherwise. An explicit sequence
    fixes membership and order: an observed group it does not list is dropped, and a
    listed group the relation lacks takes each reduced column's identity.

    Args:
        relation: The grouped relation, its keys leading, one row per observed group in
            first-seen order.
        groupby: The plan's grouping.
        reducers: Each reduced column's operator, by column label.
    """
    keys = list(relation.columns[: len(groupby.keys)])
    relation = relation.astype(
        {
            label: AggregateOperator.reduced_dtype(op, relation[label].dtype)
            for label, op in reducers.items()
        }
    )
    if groupby.groups is None:
        if groupby.order is GroupOrder.SORTED:
            relation = relation.sort_values(keys, kind="stable")
        return relation.reset_index(drop=True)
    #
    sequence = groupby.listed_groups
    out = pd.DataFrame(
        {
            key: pd.Series([group[at] for group in sequence], dtype=relation[key].dtype)
            for at, key in enumerate(keys)
        }
    )
    found = pd.MultiIndex.from_frame(relation[keys]).get_indexer(pd.MultiIndex.from_frame(out))
    # an absent group's index, -1, reads the identity appended after the observed rows
    reduced = {
        label: np.append(column.to_numpy(), AggregateOperator.ident(reducers[label]))[found]
        for label, column in relation.iloc[:, len(keys) :].items()
    }
    return out.join(pd.DataFrame(reduced, index=out.index))
