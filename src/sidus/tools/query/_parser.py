"""Parse user input into a Select plan."""

from collections.abc import Mapping
from typing import Any

from pydantic_core import PydanticUndefinedType

from sidus.logging.exceptions._base_exceptions import SidusTypeError
from sidus.shared._constants import QueryCONST
from sidus.tools.query._expr import (
    Expr,
    Join,
    Predicate,
    Projection,
    Select,
    ValueExpression,
    Where,
    _ClauseT,
)
from sidus.tools.query._types import LogicalOperator
from sidus.utils._utils import _is_seq

NODE_INPUT_ERROR = (
    "A %s expression cannot be used as a %s type clause. "
    "Column filter and where clauses (merged as where clauses) must evaluate to a "
    "boolean mask, and column clauses must evaluate to a value."
)


class _ParseQueryInput:
    """A mixin for parsing raw input into a :class:`~.Select` plan.

    This class provides a set of methods for parsing raw input and converting it into a
    :class:`~.Select` plan. It is intended to be used as a mixin by the :class:`~.Select`
    class.
    """

    @classmethod
    def _clause_from_expr(cls, clause: _ClauseT, obj: Select) -> Select:
        """Return the specified clause from a :class:`~.Select` plan.

        Args:
            clause: The clause type to fill.
            obj: The plan to copy.

        Returns:
            The clause from the plan.
        """
        if isinstance(obj, Select):
            obj = getattr(obj, clause.value)
        if isinstance(obj, ValueExpression):
            return Where(column=obj)
        return obj

    @classmethod
    def _walk_sequence(cls, clause: _ClauseT, obj: Any) -> Predicate | tuple[Predicate, ...]:
        """Normalize a sequence of items into the nodes one clause type accepts.

        Args:
            clause: The clause type to fill.
            obj: The sequence of raw input.

        Returns:
            A tuple of nodes for the clause.
        """
        if any(_is_seq(item) for item in obj) and clause != _ClauseT.WHERE:
            raise SidusTypeError(*Select.INPUT_TYPE_ERROR, obj, "Sequence[Sequence, ...]")
        walked = tuple(cls._walk(clause, item) for item in obj)
        if clause == _ClauseT.WHERE:
            return Join.safe_join(walked, LogicalOperator.OR)
        return walked

    @classmethod
    def _walk_mapping(
        cls, clause: _ClauseT, key: str, content: Any
    ) -> Predicate | tuple[Predicate, ...]:
        """Normalize a non-empty mapping, from user input raw grammar to clause nodes.

        The walk is recursive, so a mapping may contain other mappings, sequences,
        or built nodes. This is dispatched for each key/value pair in a mapping,
        and the key is checked for a logical operator. If it is one, the value is
        processed as a logical expression otherwise it is treated as a named field.
        """
        if LogicalOperator.islogical(key) is None:
            if key in Select.CONFIG_KEYS:
                return Where(**{key: content})
            value = content if isinstance(content, Mapping) else {QueryCONST.VALUE: content}
            return Where(name=key, **(value or {}))
        #
        if LogicalOperator.islogical(key) == LogicalOperator.NOT:
            return Join.safe_join(cls._walk(clause, content), key)
        #
        return Join.safe_join(tuple(cls._walk(clause, item) for item in content), key)

    @classmethod
    def _parse_mapping(
        cls, clause: _ClauseT, obj: Mapping[str, Any]
    ) -> Predicate | tuple[Predicate, ...]:
        """Parse a mapping into the nodes one clause type accepts.

        Args:
            clause: The clause type to fill.
            obj: The mapping of raw input.

        Returns:
            Either a :class:`~.Predicate` for a filter clause, or a tuple of
            :class:`~.Projection` for a projection clause.
        """
        if not isinstance(obj, Mapping):
            raise SidusTypeError(*Select.INPUT_TYPE_ERROR, obj)
        #
        if any(key in Select.CONFIG_KEYS for key in obj):
            return Where(**obj)
        #
        walked = tuple(cls._walk_mapping(clause, field, value) for field, value in obj.items())
        walked = walked[0] if len(walked) == 1 else walked
        return Join.safe_join(walked) if clause == _ClauseT.WHERE else walked

    @classmethod
    def _walk(cls, clause: _ClauseT, obj: Any) -> Predicate | tuple[Predicate, ...]:
        """Normalize raw input into the nodes one clause type accepts.

        Args:
            clause: The clause type to fill.
            obj: The raw input, in any shape :meth:`Select.parse_where` documents.

        Returns:
            Either a :class:`~.Predicate` for a filter clause, or a tuple of
            :class:`~.Projection` for a projection clause.

        Raises:
            TypeError: If the input is not a string, mapping, sequence, or built
                expression.
        """
        if (
            obj is None
            or (not isinstance(obj, Expr) and not obj)
            or isinstance(obj, PydanticUndefinedType)
        ):
            return None
        if isinstance(obj, Expr):
            return cls._clause_from_expr(clause, obj)
        if isinstance(obj, str):
            return Where(name=obj)
        if _is_seq(obj):
            return cls._walk_sequence(clause, obj)
        return cls._parse_mapping(clause, obj)

    @classmethod
    def parse_inputs(
        cls,
        column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None = None,
        where: str | Predicate | Mapping[str, Any] | list | tuple | None = None,
        groupby: str | Projection | Mapping[str, Any] | list | tuple | None = None,
        column_fields: str | Projection | Mapping[str, Any] | list | tuple | None = None,
    ) -> Select:
        """Build a whole plan from raw input.

        Reads the clause keys in
        :data:`~.QueryCONST.CLAUSE_KEYS`, then
        treats whatever is left as describing one column inline --
        ``{"field": "gene", "table_key": "var"}``. ``groups`` is a second
        filter, AND-ed into ``where``, because element requests and plotting
        entry points supply the two separately.

        Args:
            column: The column(s) to select.
            where: The filter(s) to apply.
            groupby: The column(s) to group by.
            column_fields: Additional arguments which will be used to construct an additional
                column if provided.

        Returns:
            The plan. An already-built :class:`~.Select` is returned unchanged.

        Examples:
            >>> plan = _ParseQueryInput.parse_inputs(
            ...     column="phenotype", where={"a": 1}
            ... )
            >>> plan.column[0].field
            'phenotype'
        """
        data = {}
        #
        for input_, clause in zip(
            (where, groupby, column, column_fields),
            (_ClauseT.WHERE, _ClauseT.GROUPBY, _ClauseT.COLUMN, None),
            strict=True,
        ):
            #
            clause_ = _ClauseT.COLUMN if clause is None else clause
            out = cls._walk(clause_, input_)
            #
            if out is None or (isinstance(out, tuple | list) and not out):
                continue
            if clause is not None or data.get(clause_) is None:
                data[clause_.value] = out
            elif clause is None and data.get(clause_) is not None:
                o = data.get(clause_)
                o = list(o) if isinstance(o, tuple) else [o]
                o.extend(list(out) if isinstance(out, tuple) else [out])
                data[clause_.value] = tuple(o)
        #
        return Select(**data)
