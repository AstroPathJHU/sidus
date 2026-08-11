"""Normalize raw query grammar into :class:`~.Select` clause nodes.

Users write queries as plain strings, mappings, sequences, or already-built
:mod:`~._expr` nodes rather than as a tree; :class:`~._ParseQueryInput` is
what reads that grammar. A bare string names an unconstrained field. A
mapping compares a field against a value, or -- keyed by a
:class:`~.LogicalOperator` member -- groups its contents into a
:class:`~.Join`. A sequence OR-joins its items into one filter for a WHERE
clause, and is kept as a tuple of items for any other clause. An
already-built node passes through as-is, or boxed in an unconstrained
:class:`~.Where` when it names a value rather than a predicate.

:meth:`~._ParseQueryInput.parse_inputs` is the entry point: it walks each of
a plan's raw clause inputs and assembles the :class:`~.Select` they
describe. :mod:`~.dsl` builds the same nodes programmatically, for callers
that already have a tree to construct rather than grammar to read.
"""

from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic_core import PydanticUndefinedType

from sidus.logging.exceptions._base_exceptions import SidusTypeError, SidusValueError
from sidus.shared._constants import QueryCONST
from sidus.tools.query._expr import (
    Expr,
    Join,
    Predicate,
    Projection,
    Select,
    ValueExpression,
    Where,
    _SelectClauseT,
)
from sidus.tools.query._types import LogicalOperator
from sidus.utils._utils import _is_seq


class _ParseQueryInput:
    """A namespace of classmethods that parse raw grammar into a :class:`~.Select` plan.

    Never instantiated or subclassed -- :mod:`~._query` and :mod:`~.dsl` call
    its classmethods directly, :meth:`~._ParseQueryInput.parse_inputs` above
    all, to turn the loose shapes users write (strings, mappings, sequences)
    into the clauses a :class:`~.Select` accepts.
    """

    NESTED_SEQUENCE_ERROR: ClassVar[str] = (
        "A nested sequence is not allowed in a '%s' clause. "
        "Only 'where' clauses can contain nested sequences which are OR'd together."
    )
    """Message template for a nested sequence in a non-WHERE clause."""

    @classmethod
    def _clause_from_expr(
        cls, clause: _SelectClauseT, obj: Expr
    ) -> Expr | tuple[Expr, ...] | None:
        """Normalize an already-built expression for one clause.

        A :class:`~.Select` is reduced to the clause it already holds -- this
        is how one query is embedded inside another, as in
        ``column=Query(...)``. Any other value-producing expression (a bare
        :class:`~.Column`, :class:`~.Agg`, or :class:`~.Alias`) is boxed in an
        unconstrained :class:`~.Where`, so it reads the same as a comparison;
        anything else -- a predicate already -- passes through unchanged.

        Args:
            clause: The clause type being filled.
            obj: The already-built expression.

        Returns:
            The named clause's value when ``obj`` is a :class:`~.Select`, the
            boxed :class:`~.Where`, or ``obj`` itself.
        """
        if isinstance(obj, Select):
            obj = getattr(obj, clause)
        if clause == _SelectClauseT.WHERE and isinstance(obj, ValueExpression):
            return Where(column=obj)
        return obj

    @classmethod
    def _walk_sequence(
        cls, clause: _SelectClauseT, obj: Any
    ) -> Predicate | tuple[Predicate, ...]:
        """Normalize a sequence of raw entries into the nodes one clause type accepts.

        Every item is walked on its own. A WHERE clause OR-joins the results
        into a single predicate, since a bare sequence there means "any of
        these"; any other clause keeps every item and rejects a sequence
        nested inside this one, since a projection or grouping has no OR to
        collapse it into.

        Args:
            clause: The clause type to fill.
            obj: The sequence of raw input.

        Returns:
            The OR-joined predicate for a WHERE clause, otherwise a tuple of
            the walked items.

        Raises:
            SidusValueError: If a non-WHERE clause is given a sequence
                containing another sequence.
        """
        if any(_is_seq(item) for item in obj) and clause != _SelectClauseT.WHERE:
            raise SidusValueError(cls.NESTED_SEQUENCE_ERROR, clause)
        walked = tuple(cls._walk(clause, item) for item in obj)
        if clause == _SelectClauseT.WHERE:
            return Join.safe_join(walked, LogicalOperator.OR)
        return walked

    @classmethod
    def _walk_mapping(
        cls, clause: _SelectClauseT, key: str, content: Any
    ) -> Predicate | tuple[Predicate, ...]:
        """Normalize one ``key``/``content`` pair from a mapping into a clause node.

        A key naming a :class:`~.LogicalOperator` groups its content -- each
        item walked separately for ``and``/``or``, or ``content`` walked whole
        for the unary ``not`` -- and joins the result. Any other key names a
        field: ``content`` becomes the comparison's value, or its
        configuration when ``content`` is itself a mapping.

        Args:
            clause: The clause type to fill.
            key: One key from the mapping -- a logical operator or a field
                name.
            content: The value paired with ``key``.

        Returns:
            A :class:`~.Join` for a logical key, otherwise a :class:`~.Where`
            naming ``key`` as its field.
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
        cls, clause: _SelectClauseT, obj: Mapping[str, Any]
    ) -> Predicate | tuple[Predicate, ...]:
        """Parse a mapping into the :class:`~.Predicate` nodes one clause accepts.

        A mapping addressing one column's own fields -- any key in
        :attr:`~.Select.CONFIG_KEYS` -- configures that single column.
        Otherwise every key is walked by
        :meth:`~._ParseQueryInput._walk_mapping`; a WHERE clause AND-joins the
        results, and any other clause keeps them as a tuple, each still a
        :class:`~.Where` naming one column -- :class:`~.Select` unwraps those
        into plain columns afterward.

        Args:
            clause: The clause type to fill.
            obj: The mapping of raw input.

        Returns:
            A single :class:`~.Predicate`, or a tuple of them.

        Raises:
            SidusTypeError: If ``obj`` is not a mapping.
        """
        if not isinstance(obj, Mapping):
            raise SidusTypeError(*Select.INPUT_TYPE_ERROR, obj)
        #
        if any(key in Select.CONFIG_KEYS for key in obj):
            return Where(**obj)
        #
        walked = tuple(cls._walk_mapping(clause, field, value) for field, value in obj.items())
        walked = walked[0] if len(walked) == 1 else walked
        return Join.safe_join(walked) if clause == _SelectClauseT.WHERE else walked

    @classmethod
    def _walk(cls, clause: _SelectClauseT, obj: Any) -> Predicate | tuple[Predicate, ...]:
        """Normalize raw input into the nodes one clause type accepts.

        Dispatches on the shape of ``obj``: an empty or ``None`` input drops
        out, an already-built expression is resolved by
        :meth:`~._ParseQueryInput._clause_from_expr`, a string names an
        unconstrained field, a sequence is walked by
        :meth:`~._ParseQueryInput._walk_sequence`, and a mapping by
        :meth:`~._ParseQueryInput._parse_mapping`.

        Args:
            clause: The clause type to fill.
            obj: The raw input, in any shape
                :meth:`~._ParseQueryInput.parse_inputs` accepts.

        Returns:
            ``None`` for an empty input, otherwise the :class:`~.Predicate`
            (or tuple of them) ``obj`` describes.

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

        ``where``, ``groupby``, and ``column`` are each walked into their own
        clause. ``column_fields`` is walked as one more COLUMN entry and
        appended to whatever ``column`` produced -- :func:`~.select` and
        :class:`~.Query`'s keyword form both accept one column as flattened
        coordinates alongside an explicit ``column=``, and this is where the
        two rejoin into one tuple.

        Args:
            column: The column(s) to select.
            where: The filter(s) to apply.
            groupby: The column(s) to group by.
            column_fields: Additional column coordinates, merged into
                ``column``.

        Returns:
            The assembled plan.
        """
        data = {}
        #
        for input_, clause in zip(
            (where, groupby, column, column_fields),
            (_SelectClauseT.WHERE, _SelectClauseT.GROUPBY, _SelectClauseT.COLUMN, None),
            strict=True,
        ):
            #
            clause_ = _SelectClauseT.COLUMN if clause is None else clause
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
