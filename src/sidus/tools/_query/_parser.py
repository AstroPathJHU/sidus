"""Normalize raw query grammar into :class:`~.Select` clause nodes.

Users write queries as plain strings, mappings, sequences, or already-built
:mod:`~._expr` nodes rather than as a tree; :class:`~._ParseQueryInput` is
what reads that grammar. A bare string names an unconstrained field. A
mapping compares a field against a value, or -- keyed by a
:class:`~.LogicalOperator` member -- groups its contents into a
:class:`~.Logical`. A sequence OR-joins its items into one filter for a WHERE
clause, and is kept as a tuple of items for any other clause. An
already-built node passes through as-is.

:meth:`~._ParseQueryInput.parse_inputs` is the entry point: it walks each of
a plan's raw clause inputs and assembles the :class:`~.Select` they
describe, and :meth:`~._ParseQueryInput.merge` combines two assembled plans
additively, which is how a prebuilt plan joins the clause keywords given beside
it. :mod:`~sidus.tools._query._dsl` builds the same nodes programmatically, for callers
that already have a tree to construct rather than grammar to read.
"""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from pydantic_core import PydanticUndefinedType

from sidus.logging.exceptions import QueryPlanShapeError, SidusTypeError, SidusValueError
from sidus.shared._constants import QueryCONST
from sidus.tools._query._expr import (
    Agg,
    Alias,
    Column,
    Expr,
    GroupBy,
    Join,
    Logical,
    Predicate,
    Projection,
    Select,
    ValueExpression,
    Where,
)
from sidus.tools._query._types import (
    GroupOrder,
    JoinType,
    LogicalOperator,
    _ClauseT,
    _SelectClauseT,
)
from sidus.utils._utils import _is_seq


class _ParseQueryInput:
    """A namespace of classmethods that parse raw grammar into a :class:`~.Select` plan.

    Never instantiated or subclassed downstream callers call its classmethods directly,
    :meth:`~._ParseQueryInput.parse_inputs` above all, to turn the loose shapes users
    write (strings, mappings, sequences) into the clauses a :class:`~.Select` accepts.
    """

    NESTED_SEQUENCE_ERROR: ClassVar[str] = (
        "A nested sequence is not allowed in a '%s' clause. "
        "Only 'where' clauses can contain nested sequences which are OR'd together."
    )
    """Message template for a nested sequence in a non-WHERE clause."""

    INPUT_TYPE_ERROR: ClassVar[tuple[str, str]] = (
        "Query expression",
        "a string, mapping, or list/tuple of strings or mappings",
    )
    """Name/expected pair for a clause input no grammar shape accepts."""

    CONFIG_KEYS: ClassVar[frozenset[str]] = (
        frozenset(Column.model_fields)
        | (frozenset(Where.model_fields) - {QueryCONST.COLUMN})
        | {QueryCONST.AGG}
    )
    """The keys that mark a mapping as configuring one column.

    A column's fields, a comparison's own fields, and ``agg``. The ``column``
    key is excluded because it introduces a clause. This is what tells a
    mapping that *configures* one column from a mapping that *names* columns.
    """

    DUPLICATE_POLICY: ClassVar[str] = (
        "Supply the join policy once: got how=%r alongside an explicit join=%r. "
        "Put 'how' inside the join, or pass 'how' alone."
    )
    """Message raised when ``how`` and an explicit ``join`` are both supplied."""

    JOIN_CONFLICT: ClassVar[str] = (
        "A plan cannot merge two plans that both join; got %s and %s. Give the join once."
    )
    """Message raised when both plans in a merge carry a relational join."""

    GROUPING_CONFLICT: ClassVar[str] = (
        "A plan cannot merge two groupings when either lists its groups or both set an "
        "order; got %s and %s. List the groups once, over every key, and set the order once."
    )
    """Message raised when two groupings in a merge cannot share their groups or order."""

    @classmethod
    def _merge_groupby(cls, left: GroupBy | None, right: GroupBy | None) -> GroupBy | None:
        """Append the keys new to the left, keeping the order one side sets.

        Listed groups cover no appended key, so either side listing them is refused.
        """
        if left is None or right is None:
            return left or right
        orders = [g.order for g in (left, right) if g.order != GroupOrder.SORTED]
        if len(orders) > 1 or left.groups is not None or right.groups is not None:
            raise SidusValueError(cls.GROUPING_CONFLICT, left, right)
        order = orders[0] if orders else GroupOrder.SORTED
        added = tuple(key for key in right.keys if key not in left.keys)
        return GroupBy(keys=left.keys + added, order=order)

    @classmethod
    def _clause_from_expr(
        cls, clause: _SelectClauseT, obj: Expr
    ) -> Expr | tuple[Expr, ...] | None:
        """Normalize an already-built expression for one clause.

        A :class:`~.Select` is reduced to the clause it already holds -- this
        is how one query is embedded inside another, as in ``column=Query(...)``.

        Args:
            clause: The clause type being filled.
            obj: The already-built expression.

        Returns:
            The named clause's value when ``obj`` is a :class:`~.Select`,
            otherwise ``obj`` itself.
        """
        if isinstance(obj, Select):
            return getattr(obj, clause.value)
        return obj

    @classmethod
    def _parse_groupby(
        cls,
        groupby: str | Projection | GroupBy | Select | Mapping[str, Any] | list | tuple | None,
    ) -> GroupBy | None:
        """Normalize the grouping inputs into one :class:`~.GroupBy`, or ``None``.

        A built grouping, or the grouping of a built plan, passes through whole, its
        sequence and order intact. Raw keys are parsed by
        :meth:`~._ParseQueryInput.parse_keys` into a grouping taking the defaults; no keys
        is no grouping.
        """
        if isinstance(groupby, Expr):
            groupby = cls._clause_from_expr(_SelectClauseT.GROUPBY, groupby)
        if groupby is None or isinstance(groupby, GroupBy):
            return groupby
        keys = cls.parse_keys(groupby)
        return GroupBy(keys=keys) if keys else None

    @classmethod
    def _parse_join(
        cls, join: Join | Mapping[str, Any] | None, how: str | JoinType | None
    ) -> Join | None:
        """Normalize the relational-join inputs into one :class:`~.Join`, or ``None``.

        ``how`` alone is the common case and becomes policy-only ``Join(how=how)``; the
        resolver supplies its key Columns later. An explicit ``join`` -- a built node or raw
        join grammar ``{"left": {...}, "right": {...}, "how": ...}`` -- passes through
        validation as is.

        Raises:
            SidusValueError: If ``how`` and ``join`` are both given; the policy is stated once.
        """
        if join is not None and how is not None:
            raise SidusValueError(cls.DUPLICATE_POLICY, how, join)
        if how is not None:
            return Join(how=how)
        if join is None or isinstance(join, Join):
            return join
        return Join.model_validate(join)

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
            return Logical.safe_join(walked, LogicalOperator.OR)
        return walked

    @classmethod
    def _agg_mapping(cls, config: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return one column's ``config`` with a raw ``agg`` mapping built into its reduction.

        The mapping holds the reduction's own fields, its ``where`` walked as filter grammar,
        and the built reduction becomes the comparison's column. Any other ``config`` is
        returned as given.
        """
        reduction = config.get(QueryCONST.AGG)
        if not isinstance(reduction, Mapping):
            return config
        own_keys = frozenset(Where.model_fields)
        own = {key: value for key, value in config.items() if key in own_keys}
        fields = {
            key: value
            for key, value in config.items()
            if key not in own_keys | {QueryCONST.AGG}
        }
        column = ValueExpression.as_projection(own.pop(QueryCONST.COLUMN, None), **fields)
        walked = cls._walk(_SelectClauseT.WHERE, reduction.get(QueryCONST.WHERE))
        built = Agg.model_validate(
            {**reduction, QueryCONST.COLUMN: column, QueryCONST.WHERE: walked}
        )
        return {**own, QueryCONST.COLUMN: built}

    @classmethod
    def _walk_mapping(
        cls, clause: _SelectClauseT, key: str, content: Any
    ) -> Predicate | tuple[Predicate, ...]:
        """Normalize one ``key``/``content`` pair from a mapping into a clause node.

        A key naming a :class:`~.LogicalOperator` groups its content -- each
        item walked separately for ``and``/``or``, or ``content`` walked whole
        for the unary ``not`` -- and joins the result. Any other key names a
        field, and ``content`` becomes the comparison's value, or its
        configuration when ``content`` is itself a mapping.

        Args:
            clause: The clause type to fill.
            key: One key from the mapping -- a logical operator or a field
                name.
            content: The value paired with ``key``.

        Returns:
            A :class:`~.Logical` for a logical key, otherwise a :class:`~.Where`
            naming ``key`` as its field.
        """
        if LogicalOperator.islogical(key) is None:
            value = content if isinstance(content, Mapping) else {QueryCONST.VALUE: content}
            return Where(**cls._agg_mapping({QueryCONST.NAME: key, **(value or {})}))
        #
        if LogicalOperator.islogical(key) == LogicalOperator.NOT:
            return Logical.safe_join(cls._walk(clause, content), key)
        #
        return Logical.safe_join(tuple(cls._walk(clause, item) for item in content), key)

    @classmethod
    def _parse_mapping(
        cls, clause: _SelectClauseT, obj: Mapping[str, Any]
    ) -> Predicate | tuple[Predicate, ...]:
        """Parse a mapping into the :class:`~.Predicate` nodes one clause accepts.

        A mapping addressing one column's own fields -- any key in
        :attr:`~._ParseQueryInput.CONFIG_KEYS` -- configures that single column.
        Otherwise every key is walked by
        :meth:`~._ParseQueryInput._walk_mapping`; a WHERE clause AND-joins the
        results, and any other clause keeps them as a tuple, each still a
        :class:`~.Where` naming one column, which :class:`~.Select` splits into
        a column and a filter and :class:`~.GroupBy` reduces to a key.

        Args:
            clause: The clause type to fill.
            obj: The mapping of raw input.

        Returns:
            A single :class:`~.Predicate`, or a tuple of them.
        """
        if not isinstance(obj, Mapping):
            raise SidusTypeError(*cls.INPUT_TYPE_ERROR, obj)
        #
        if any(key in cls.CONFIG_KEYS for key in obj):
            return Where(**cls._agg_mapping(obj))
        #
        walked = tuple(cls._walk_mapping(clause, field, value) for field, value in obj.items())
        walked = walked[0] if len(walked) == 1 else walked
        return Logical.safe_join(walked) if clause == _SelectClauseT.WHERE else walked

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
    def parse_keys(
        cls,
        keys: str
        | Projection
        | Where
        | Mapping[str, Any]
        | Sequence[str | Projection | Where | Mapping[str, Any]],
    ) -> tuple[Column, ...]:
        """Parse grouping keys into plain columns, refusing a constrained or labeled key.

        Every key carrying a condition, or else every key carrying a label, is named in
        one refusal.

        Args:
            keys: The grouping key(s), each a field name, a locator mapping, or a built
                column; a no-op comparison is its column.

        Returns:
            The keys as plain columns, in order; empty for no keys.
        """
        walked = cls._walk(_SelectClauseT.GROUPBY, keys)
        walked = () if walked is None else walked if isinstance(walked, tuple) else (walked,)
        #
        constrained = tuple(
            key.bare
            for key in walked
            if isinstance(key, Expr) and isinstance(key.bare, Where) and not key.bare.is_noop()
        )
        if constrained:
            base = (_ClauseT.WHERE, _SelectClauseT.GROUPBY, constrained)
            raise QueryPlanShapeError(QueryPlanShapeError.CONSTRAINED_KEY, *base)
        labeled = [
            f"{key.bare.output_label!r} as {key.label!r}"
            for key in walked
            if isinstance(key, Alias)
        ]
        if labeled:
            raise QueryPlanShapeError(QueryPlanShapeError.LABELED_KEY, ", ".join(labeled))
        return tuple(key.column if isinstance(key, Where) else key for key in walked)

    @classmethod
    def parse_inputs(
        cls,
        column: str | Projection | Predicate | Mapping[str, Any] | list | tuple | None = None,
        where: str | Predicate | Mapping[str, Any] | list | tuple | None = None,
        groupby: str | Projection | GroupBy | Mapping[str, Any] | list | tuple | None = None,
        column_fields: str | Projection | Mapping[str, Any] | list | tuple | None = None,
        join: Join | Mapping[str, Any] | None = None,
        how: str | JoinType | None = None,
    ) -> Select:
        """Build a whole plan from raw input.

        ``where`` and ``column`` are each walked into their own clause. ``column_fields``
        is walked as one more COLUMN entry and appended to whatever ``column`` produced --
        :func:`~.select` and :class:`~.Query`'s keyword form both accept one column as
        flattened field inputs alongside an explicit ``column=``, and this is where the two
        rejoin into one tuple. ``groupby`` is walked the same way and then wrapped as the
        keys of the plan's :class:`~.GroupBy` by :meth:`~._ParseQueryInput._parse_groupby`.

        ``join`` and ``how`` configure the plan's relational join instead, normalized by
        :meth:`~._ParseQueryInput._parse_join`. They never pass through the clause walk
        above, since a join is not predicate or projection grammar.

        Args:
            column: The column(s) to select.
            where: The filter(s) to apply.
            groupby: The grouping key(s), or a built :class:`~.GroupBy`.
            column_fields: Additional column field inputs, merged into ``column``.
            join: An explicit relational join, built or as raw join grammar.
            how: The join policy for the common annotation case, normalized to a
                policy-only join.

        Returns:
            The assembled plan.
        """
        data = {}
        #
        for input_, clause in zip(
            (where, column, column_fields),
            (_SelectClauseT.WHERE, _SelectClauseT.COLUMN, None),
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
        if (grouping := cls._parse_groupby(groupby)) is not None:
            data[_SelectClauseT.GROUPBY.value] = grouping
        if (relation := cls._parse_join(join, how)) is not None:
            data[_SelectClauseT.JOIN.value] = relation
        return Select(**data)

    @classmethod
    def merge(cls, left: Select, right: Select) -> Select:
        """Combine two plans, the left plan's clauses first.

        Projections and grouping keys append in order, the filters are AND-joined, and a
        join carried by one plan is kept, as is the group order set by one plan. The merge is
        additive, so merging an empty plan returns an equal plan.

        Args:
            left: The plan whose clauses come first.
            right: The plan whose clauses follow.

        Returns:
            A new plan holding both plans' clauses.

        Raises:
            SidusValueError: If both plans carry a join, or both group and either lists its
                groups or both set a non-default order.
        """
        if left.join is not None and right.join is not None:
            raise SidusValueError(cls.JOIN_CONFLICT, left.join, right.join)
        return Select(
            column=left.column + right.column,
            where=Logical.safe_join((left.where, right.where)),
            groupby=cls._merge_groupby(left.groupby, right.groupby),
            join=left.join or right.join,
        )
