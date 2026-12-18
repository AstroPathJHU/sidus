"""Operator and clause vocabularies for the query module.

Three enums name every operator a query expression can carry: comparisons
(:class:`~.Operator`), boolean connectives (:class:`~.LogicalOperator`), and
reductions (:class:`~.AggregateOperator`). A fourth, :class:`~.JoinType`,
names the relation-policy vocabulary for a relational join, a fifth,
:class:`~.GroupOrder`, the order a grouped plan's groups take, and a sixth,
:class:`~.GroupPairing`, how the values it lists per key combine. Two more name a
plan's structure: the node discriminators (:class:`~._ClauseT`) and the
clauses of a select statement (:class:`~._SelectClauseT`). They are kept
apart from the expression IR in :mod:`sidus.tools._query._expr` so a parser,
a facade, or a backend can import the vocabulary without importing the
nodes. :class:`~.ReadShape`, an integer enum, orders the shapes a compiled AnnData read
can take.

Every member declares a canonical lower-case value, and the two alias enums
declare a second, symbolic spelling as well, so ``GE`` answers to ``"ge"`` and
to ``">="``. Construction is case-insensitive, which lets raw user input be
resolved by calling the enum at each call site. The alias is stored on the
member as an ``alias`` attribute.

The two alias vocabularies overlap: ``"&"`` and ``"|"`` name ``BITWISE_AND``
and ``BITWISE_OR`` on :class:`~.Operator`, and ``AND`` and ``OR`` on
:class:`~.LogicalOperator`. The enum a caller constructs decides which member a
symbol resolves to, so ``"&"`` written as a clause's operator is an elementwise
comparison, while ``"&"`` used as a mapping key is a boolean logical operation.
"""

from enum import IntEnum
from typing import Any, Self

import numpy as np
import pandas as pd

from sidus.shared._enums import BaseStrEnum, BaseStrEnumWithAlias


class Operator(BaseStrEnumWithAlias):
    """Comparisons a :class:`~.Where` clause can carry.

    Each member declares a canonical value and a symbolic alias, and either
    spelling constructs it case-insensitively. The two can differ by more than
    punctuation: ``IN`` is spelled ``"isin"`` and aliased ``"in"``, and
    ``NOT_IN`` is spelled ``"not_in"`` and aliased ``"not_isin"``.

    Raises:
        ValueError: If the value names neither a member nor an alias. The
            message lists both spellings of every member.

    Examples:
        >>> Operator("eq"), Operator("=="), Operator("EQ")
        (<Operator.EQ: 'eq'>, <Operator.EQ: 'eq'>, <Operator.EQ: 'eq'>)
        >>> Operator("in")
        <Operator.IN: 'isin'>
        >>> Operator("&")
        <Operator.BITWISE_AND: 'bitwise_and'>
    """

    EQ = "eq", "=="
    NE = "ne", "!="
    GT = "gt", ">"
    LT = "lt", "<"
    GE = "ge", ">="
    LE = "le", "<="
    BITWISE_AND = "bitwise_and", "&"
    BITWISE_OR = "bitwise_or", "|"
    IN = "isin", "in"
    NOT_IN = "not_in", "not_isin"
    BETWEEN = "between", "btwn"


class LogicalOperator(BaseStrEnumWithAlias):
    """Boolean connectives a :class:`~.Logical` can carry.

    Each member declares a canonical value and a symbolic alias, and either
    spelling constructs it case-insensitively.

    Operand arity is validated by :class:`~.Logical`: ``not`` is unary, and ``and``
    and ``or`` need at least two operands. These members are also the keys the
    raw grammar groups by, so :meth:`~.LogicalOperator.islogical` resolves a
    mapping key to a connective when it names one.

    Raises:
        ValueError: If the value names neither a member nor an alias.

    Examples:
        The symbolic aliases are shared with :class:`~.Operator`, and each enum
        resolves them to its own member.

        >>> LogicalOperator("and"), LogicalOperator("&")
        (<LogicalOperator.AND: 'and'>, <LogicalOperator.AND: 'and'>)
        >>> Operator("&")
        <Operator.BITWISE_AND: 'bitwise_and'>
    """

    AND = "and", "&"
    OR = "or", "|"
    NOT = "not", "~"

    @classmethod
    def islogical(cls, value: str | Self | None = None) -> Self | None:
        """Resolve ``value`` to a member, or ``None`` when it names no connective.

        An unrecognized value resolves to ``None``, so a parser can test whether
        a mapping key is a grouping while treating ``ValueError`` as fatal. That
        is what lets :class:`~._ParseQueryInput` tell ``{"and": [...]}`` from a
        column literally named ``and``.

        A member, its canonical value, or its symbolic alias all resolve, and
        strings are matched case-insensitively. Resolution compares against
        these values, so :attr:`~.Operator.BITWISE_AND` resolves to ``None``
        while sharing the ``"&"`` alias, its value being ``"bitwise_and"``.

        Args:
            value: A member, one of its values or aliases, or ``None``.

        Returns:
            The matching member, or ``None`` if ``value`` is ``None`` or names
            no logical operator.

        Examples:
            >>> LogicalOperator.islogical("&")
            <LogicalOperator.AND: 'and'>
            >>> LogicalOperator.islogical("AND")
            <LogicalOperator.AND: 'and'>
            >>> LogicalOperator.islogical("phenotype") is None
            True
            >>> LogicalOperator.islogical(Operator.BITWISE_AND) is None
            True
        """
        if value is None:
            return None
        value = value.lower() if isinstance(value, str) else value
        for member in cls:
            if value in (member, member.value, member.alias):
                return member
        return None


class AggregateOperator(BaseStrEnum):
    """Reductions an :class:`~.Agg` node can apply to an expression.

    ``all`` and ``any`` reduce boolean matches and yield a mask; ``sum``, ``count``,
    ``nunique``, ``mean``, ``min``, and ``max`` reduce values and yield values. Which a
    given operand produces is a backend's decision. Members are constructed from their
    canonical values, case-insensitively.
    """

    ALL = "all"
    ANY = "any"
    MEAN = "mean"
    SUM = "sum"
    COUNT = "count"
    NUNIQUE = "nunique"
    MIN = "min"
    MAX = "max"

    @classmethod
    def ident(cls, value: Self) -> bool | int | float | None:
        """Return the value ``value`` yields over no present values."""
        identity = {
            AggregateOperator.ANY: False,
            AggregateOperator.ALL: False,
            AggregateOperator.MEAN: np.nan,
            AggregateOperator.SUM: 0,
            AggregateOperator.COUNT: 0,
            AggregateOperator.NUNIQUE: 0,
            AggregateOperator.MIN: np.nan,
            AggregateOperator.MAX: np.nan,
        }
        return identity.get(value)

    @classmethod
    def reduced_dtype(cls, value: Self, dtype: Any) -> np.dtype:
        """Return the dtype a column reduced per group by ``value`` takes on every engine.

        ``dtype`` is the operand's, read before the reduction, since a sum's own dtype can
        follow its values. ``count`` and ``nunique`` are ``int64`` and ``any`` and ``all`` are
        boolean; ``sum`` keeps an integer or boolean input as ``int64`` and is ``float64``
        otherwise, an unsigned 64-bit input included, since its sum can pass the ``int64``
        range; ``mean``, ``min``, and ``max`` are ``float64``, a group with no present value
        ``NaN``.
        """
        if value in (cls.COUNT, cls.NUNIQUE):
            return np.dtype(np.int64)
        if value in (cls.ANY, cls.ALL):
            return np.dtype(np.bool_)
        if value is cls.SUM and dtype in (np.dtype(np.uint64), pd.UInt64Dtype()):
            return np.dtype(np.float64)
        if value is cls.SUM and (
            pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
        ):
            return np.dtype(np.int64)
        return np.dtype(np.float64)

    @classmethod
    def takes_dtype_per_list(cls, value: Self, dtype: Any) -> bool:
        """Whether ``value`` takes a column of ``dtype`` when it reduces per group or per list.

        There ``min`` and ``max`` reduce to ``float64``, so they take a numeric ``dtype``, or
        ``None`` for one the read does not know; every other reduction takes any ``dtype``.
        """
        return (
            value not in (cls.MIN, cls.MAX)
            or dtype is None
            or pd.api.types.is_numeric_dtype(dtype)
        )


class ReadShape(IntEnum):
    """The shape of a compiled AnnData read, ordered so a combination takes ``max``.

    ``FLAT`` is one value per entity on the query axis; ``SPANNING`` an ``(n_obs, n_var)``
    matrix aligned to neither axis; ``WIDE`` a dense multi-column ``obsm`` or ``varm`` store
    whose ``column_key`` names the store; ``RAGGED`` an awkward ``obsm`` field whose
    ``column_key`` is the field name. A read combined with a broader one takes the broader
    shape, so the order is the resolution rule.
    """

    FLAT = 0
    SPANNING = 1
    WIDE = 2
    RAGGED = 3

    def __repr__(self) -> str:
        """Return the canonical name of this shape."""
        return repr(self.name.lower())

    def __format__(self, format_spec: str) -> str:
        """Format operators with optional user-facing case conversion."""
        if format_spec == "upper":
            return str(self.name.upper())
        return str(self.name.lower())

    def __str__(self) -> str:
        """Return the canonical lower-case name of this shape."""
        return self.name.lower()

    @property
    def is_block(self) -> bool:
        """Whether a read of this shape is a block, several columns per row."""
        return self in (ReadShape.SPANNING, ReadShape.WIDE)


class JoinType(BaseStrEnum):
    """How a relational :class:`~.Join` combines the spatial relation with an annotating relation.

    ``INNER`` keeps only spatial rows with a matching annotation row; ``LEFT`` keeps every
    spatial row and leaves unmatched annotation values missing. ``outer`` and ``right`` are
    not declared. No aliases, so members are constructed from their canonical values,
    case-insensitively.

    Raises:
        ValueError: If the value names no member, carrying the stock ``Enum`` message.

    Examples:
        >>> JoinType("left"), JoinType("INNER")
        (<JoinType.LEFT: 'left'>, <JoinType.INNER: 'inner'>)
    """

    INNER = "inner"
    LEFT = "left"


class GroupOrder(BaseStrEnum):
    """The order a grouped plan's groups take when no explicit sequence fixes it.

    ``SORTED`` orders by category order for a categorical key and by value otherwise;
    ``FIRST_SEEN`` orders by each group's first row in the filtered selection.

    Examples:
        >>> GroupOrder("first_seen")
        <GroupOrder.FIRST_SEEN: 'first_seen'>
    """

    SORTED = "sorted"
    FIRST_SEEN = "first_seen"


class GroupPairing(BaseStrEnum):
    """How the values a grouped plan lists for each key combine into its groups.

    ``GRID`` forms every combination of the listed values, the first key varying slowest;
    ``ZIP`` pairs them by position, so the values listed first for each key form the first
    group.

    Examples:
        >>> GroupPairing("zip")
        <GroupPairing.ZIP: 'zip'>
    """

    GRID = "grid"
    ZIP = "zip"


class _ClauseT(BaseStrEnum):
    """The node discriminator values every concrete :class:`~.Expr` carries.

    Each member is the ``kind`` a node validates to and serializes under, and
    what a compiler dispatches on.
    """

    SELECT = "select"
    WHERE = "where"
    COLUMN = "column"
    ALIAS = "alias"
    AGG = "agg"
    LOGICAL = "logical"
    INDEXED_BY = "indexed_by"
    JOIN = "join"
    GROUPBY = "groupby"


class _SelectClauseT(BaseStrEnum):
    """The types of clauses in a select statement.

    The values double as the :class:`~.Select` field each clause fills, so a
    parser can route a clause by its member alone. ``SELECT`` and ``ORDERBY``
    are reserved for future clauses.
    """

    SELECT = "select"
    WHERE = "where"
    COLUMN = "column"
    GROUPBY = "groupby"
    JOIN = "join"
    ORDERBY = "orderby"
