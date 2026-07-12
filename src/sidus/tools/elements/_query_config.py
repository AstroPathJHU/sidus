"""Normalize table column and group query configurations."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from dataclasses import field as dataclass_field
from enum import StrEnum
from numbers import Number
from types import MappingProxyType
from typing import Any, ClassVar, Self

import awkward as ak
import numpy as np
import pandas as pd
from anndata import AnnData

from sidus.shared.utils._tables import _get_one_table_value_key, get_sidus_keys
from sidus.shared.utils._utils import (
    _is_seq,
    _parse_dataclass_fields,
)


class _BaseOperator(StrEnum):
    """Base class for query operators and logical operators.

    The group attribute is used to store an alias for the operator,
    which can be used for user-facing representations of the operator.
    """

    def __new__(cls, value: str, alias: str):
        """Create a new enum member with the given value and group."""
        member = str.__new__(cls, value)
        member._value_ = value
        member.group = alias
        return member

    group: str

    def __format__(self, format_spec: str) -> str:
        """Format operators with optional user-facing case conversion.

        Used for string formatting of operators in error messages and other
        user-facing contexts.
        """
        if format_spec == "lower":
            return self.value.lower()
        if format_spec == "upper":
            return self.value.upper()
        return str(self.value)

    @classmethod
    def _missing_(cls, value: str | Self) -> Self:
        """Resolve a string or enum member to an enum member.

        Allows case-insensitive string matching and direct enum member
        matching in the constructor. Returns ``None`` when no match is found.
        """
        value = value.upper() if isinstance(value, str) else value
        for member in cls:
            if (
                value in (member.value, member.group)
                or type(value) is member.group
            ):
                return member
        #
        formatted_members = [f"{member.value.lower()}" for member in cls]
        formatted_groups = [f"{member.group.lower()}" for member in cls]
        #
        raise ValueError(
            f"Invalid query operator {value!r} of type {type(value)!r}. "
            f"Expected one of {formatted_members!r} or one of "
            f"{formatted_groups!r}."
        )


class QueryOperator(_BaseOperator):
    """Supported operators.

    Operators are constructed case-insensitively from strings. For example,
    ``QueryOperator("eq")`` resolves to ``EQ``.
    """

    EQ = "EQ", "=="
    NE = "NE", "!="
    GT = "GT", ">"
    LT = "LT", "<"
    GE = "GE", ">="
    LE = "LE", "<="
    IN = "ISIN", "IN"
    NOT_IN = "NOT_IN", "NOT_ISIN"
    BETWEEN = "BETWEEN", "BTWN"
    BITWISE_AND = "BITWISE_AND", "&"
    BITWISE_OR = "BITWISE_OR", "|"


_OPS: dict[QueryOperator, Callable[[Any, Any], Any]] = {
    QueryOperator.LT: np.less,
    QueryOperator.LE: np.less_equal,
    QueryOperator.GT: np.greater,
    QueryOperator.GE: np.greater_equal,
}


class LogicalOperator(_BaseOperator):
    """Supported logical operators.

    Operators are constructed case-insensitively from strings. For example,
    ``LogicalOperator("and")`` resolves to ``AND``.
    """

    AND = "AND", "&"
    OR = "OR", "|"
    XOR = "XOR", "^"
    NOT = "NOT", "~"


LOGICAL_OPS = {
    LogicalOperator.AND: np.logical_and,
    LogicalOperator.OR: np.logical_or,
    LogicalOperator.XOR: np.logical_xor,
    LogicalOperator.NOT: np.logical_not,
}


class _QueryValidation:
    """Mixin for query validation methods."""

    N_BETWEEN: ClassVar[int] = 2

    @staticmethod
    def resolve_value_key(
        field: str, value: Any, kwargs: dict
    ) -> tuple[Any, dict]:
        """Resolve the value key from the field alias if both are provided."""
        has_value_key = value is not None
        has_field_alias = field in kwargs
        #
        if has_value_key and has_field_alias:
            if value != kwargs[field]:
                raise ValueError(
                    f"Query config for {field!r} received both value "
                    f"and field alias {field!r} with different values "
                    f"value: {value!r} and alias: "
                    f"{kwargs[field]!r}."
                )
            _ = kwargs.pop(field)
        elif has_field_alias:
            value = kwargs.pop(field)
        #
        return value, kwargs

    @staticmethod
    def validate_operator(
        value: Any, operator: str | QueryOperator | None
    ) -> QueryOperator:
        """Validate and normalize the query operator.

        Raises:
            ValueError: If the operator is not supported.
        """
        if operator is None:
            operator = QueryOperator.IN if _is_seq(value) else QueryOperator.EQ
        #
        operator = QueryOperator(operator)
        #
        if operator in (
            QueryOperator.BITWISE_AND,
            QueryOperator.BITWISE_OR,
        ):
            raise NotImplementedError(
                f"Table '{operator.lower()}' queries are not implemented yet."
            )
        return operator

    @staticmethod
    def validate_join(join: str | LogicalOperator | None) -> LogicalOperator:
        """Validate and normalize the query join operator.

        Raises:
            ValueError: If the join operator is not supported.
        """
        if join is None:
            join = LogicalOperator.AND
        #
        return LogicalOperator(join)

    @staticmethod
    def validate_value(value: Any, operator: QueryOperator) -> Any:
        """Validate the query value based on the operator.

        Raises:
            ValueError: If the value is not compatible with the operator.
            TypeError: If the value is not of the expected type for the
                operator.
        """
        if operator in (QueryOperator.IN, QueryOperator.NOT_IN) and not _is_seq(
            value
        ):
            value = [value]
        #
        if operator == QueryOperator.EQ and _is_seq(value):
            raise ValueError(
                f"Table 'eq' queries require a scalar value. Got {value!r}."
            )
        #
        if operator in _OPS and not isinstance(value, Number):
            raise TypeError(
                f"Table '{operator.lower()}' queries require a "
                f"numeric value. Got {type(value)!r}."
            )
        #
        if operator == QueryOperator.BETWEEN and (
            not _is_seq(value)
            or len(value) != _QueryValidation.N_BETWEEN
            or not all(isinstance(v, Number) for v in value)
        ):
            raise ValueError(
                f"Table 'between' queries require a sequence of two "
                f"values. Got {value!r}."
            )
        return value


@dataclass
class QueryConfig:
    """Represent one normalized table query specification.

    A query config stores one requested table field and the optional value,
    table context, and lookup modifiers used to resolve or filter that field.
    The ``value`` attribute is the canonical query value. Mappings passed to
    :meth:`from_inputs` may also provide the value under the requested
    ``field`` name as a convenience alias.

    Args:
        field: Requested table field. The field may resolve to ``obs``,
            ``var``, ``var`` columns, ``obsm``, or nested awkward ``obsm``
            data depending on the query table.
        value: Scalar, sequence, ``None``, or ``"*"`` query value. ``None``
            and ``"*"`` are treated as unconstrained queries by
            :meth:`is_noop`.
        layer_name: Optional AnnData layer or representation name used by
            downstream table value extraction.
        var_column: Optional ``table.var`` column used to resolve feature
            values when ``field`` names values inside a variable annotation.
        table_name: Optional table element key that this query must resolve
            against.
        dtype: Optional Sidus :term:`datatype_key` required for a table to be
            valid for this query.
        instance_key: Optional instance key metadata propagated to downstream
            table or element handlers.
        operator: Optional query operator. String inputs are normalized to
            :class:`~.QueryOperator` during initialization.
        include: Whether matching values should be included by downstream
            filters.
        kwargs: Additional keyword metadata preserved with the query.
    """

    N_BETWEEN: ClassVar[int] = 2
    ANY: ClassVar[str] = "*"

    field: str
    value: Any = None
    #
    layer_name: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    #
    operator: str | QueryOperator | None = None
    join: str | LogicalOperator | None = None
    include: bool = True
    kwargs: dict[str, Any] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        self.value, self.kwargs = _QueryValidation.resolve_value_key(
            self.field, self.value, self.kwargs
        )
        self.operator = _QueryValidation.validate_operator(
            self.value, self.operator
        )
        self.join = _QueryValidation.validate_join(self.join)
        if not self.is_noop():
            self.value = _QueryValidation.validate_value(
                self.value, self.operator
            )

    def __str__(self) -> str:
        o = "QueryConfig:\n"
        for fld, value in self.to_dict().items():
            str_val = (
                value.lower() if isinstance(value, QueryOperator) else value
            )
            o += f"\t{fld}={str_val!r},\n"
        return o

    @classmethod
    def from_inputs(
        cls, field: str, value: Any | Mapping | None = None
    ) -> Self:
        """Normalize user query input into an :class:`~.QueryConfig`.

        Args:
            field: Requested table field name. Ignored when ``value`` is
                already a :class:`~.QueryConfig`.
            value: Scalar, sequence, mapping, ``None``, or existing query
                object. Mapping keys matching dataclass fields populate those
                fields. Unknown mapping keys are preserved in ``kwargs``.

        Returns:
            A normalized query specification.
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            fld_kwargs = _parse_dataclass_fields(
                cls, value, positionals="field"
            )
            return cls(field=str(field), **fld_kwargs)
        return cls(field=str(field), value=value)

    def is_noop(self) -> bool:
        """Return whether this query should not constrain the query."""
        return self.value is None or self.value == self.ANY

    def to_dict(self, *keys_to_exclude) -> dict[str, Any]:
        """Convert this config to a plain dictionary representation.

        Args:
            *keys_to_exclude: Field names to omit from the returned mapping.

        Returns:
            Non-``None`` dataclass fields plus any extra ``kwargs`` values.
        """
        out = {
            k: v
            for k, v in asdict(self).items()
            if v is not None and k not in ["kwargs", *keys_to_exclude]
        }
        return {**out, **self.kwargs}

    def with_keys(self, **kwargs) -> Self:
        """Create a new query config with updated keys.

        Args:
            **kwargs: Keyword arguments to update in the new query config.

        Returns:
            A new :class:`~.QueryConfig` instance with updated keys.
        """
        return QueryConfig.from_inputs(
            self.field, {**self.to_dict("field"), **kwargs}
        )

    def get_query_keys(
        self, element_id: str, table: AnnData, *, strict: bool = False
    ) -> str | None:
        """Resolve the AnnData location containing this query's field.

        Args:
            element_id: Table element key being evaluated.
            table: Table to search for ``field``.
            strict: Whether missing fields should raise instead of returning
                ``None``.

        Returns:
            The resolved table value location, such as ``"obs"`` or
            ``"var"``, or ``None`` when this query does not apply to the
            table.
        """
        if self.table_name is not None and self.table_name != element_id:
            return None
        if self.dtype is not None and self.dtype != get_sidus_keys(table)[0]:
            return None
        return _get_one_table_value_key(
            table, self.field, self.var_column, required=strict
        )

    def apply(self, values: pd.Series | np.ndarray | ak.Array) -> np.ndarray:
        """Apply the query to a set of values.

        Args:
            values: Values to filter with this query.

        Returns:
            A boolean array indicating which values match the query.
        """
        if self.is_noop() or self.operator in (
            QueryOperator.IN,
            QueryOperator.NOT_IN,
        ):
            raise NotImplementedError(
                "QueryConfig.apply() does not support 'in', 'not_in', or "
                "no-op queries. Use the table filter methods instead."
            )
        #
        if self.operator in _OPS:
            return _OPS[self.operator](values, self.value)
        #
        if self.operator == QueryOperator.EQ:
            return values == self.value
        #
        if self.operator == QueryOperator.NE:
            return values != self.value
        #
        if self.operator == QueryOperator.BETWEEN:
            lower, upper = self.value
            return (values >= lower) & (values <= upper)
        #
        raise NotImplementedError(
            f"Query operator {self.operator} is not implemented."
        )

    def apply_join(
        self,
        values: pd.Series | np.ndarray | ak.Array,
        other: pd.Series | np.ndarray | ak.Array,
    ) -> np.ndarray:
        """Apply the query to a set of values.

        Args:
            values: Values to filter with this query.
            other: Other values to join with this query.

        Returns:
            A boolean array indicating which values match the
            query and the other values.
        """
        return LOGICAL_OPS[self.join](values, other, out=other)


@dataclass(frozen=True)
class QueryConfigSet:
    """Collection of normalized field queries.

    Query sets accept the public query input shapes used by element resolvers
    and downstream data filters: ``None``, one field name, one
    :class:`~.QueryConfig`, a mapping of field names to query values or query
    configuration mappings, or a sequence of those query entries. Sequence
    entries querying the same field are merged with later entries taking
    precedence.
    """

    queries: list[QueryConfig] = dataclass_field(default_factory=list)

    def __len__(self) -> int:
        """Return the number of query fields in this set."""
        return len(self.queries)

    @classmethod
    def _normalize(cls, queries: Any) -> list[QueryConfig]:
        """Normalize a query specification entry.

        Args:
            queries: Query input to normalize into field-keyed query configs.

        Returns:
            Mapping from requested field names to normalized query configs.
        """
        if queries is None:
            return []
        #
        if isinstance(queries, cls):
            return queries.queries
        #
        if isinstance(queries, QueryConfig):
            return [queries]
        #
        if isinstance(queries, str):
            return [QueryConfig(field=queries)]
        #
        if isinstance(queries, Mapping):
            return [
                QueryConfig.from_inputs(str(field), value)
                for field, value in queries.items()
            ]
        #
        if isinstance(queries, Sequence):
            return [q for query in queries for q in cls._normalize(query)]
        #
        raise TypeError(
            f"Query entries must be None, a string, mapping, or list/tuple "
            f"of strings or mappings; got {type(queries).__name__}."
        )

    @classmethod
    def parse(
        cls,
        queries: (
            str
            | Self
            | Mapping[str, Any]
            | QueryConfig
            | Sequence[str | Self | Mapping[str, Any] | QueryConfig | None]
            | None
        ),
    ) -> Self:
        """Normalize user query inputs to an :class:`~.QueryConfigSet`.

        Args:
            queries: A single query, a mapping of field names to values or
                query objects, or a sequence of query objects.

        Returns:
            A normalized query specification.

        Raises:
            TypeError: If the input is not a recognized type.

        Examples:
            >>> QueryConfigSet.parse("phenotype").queries
            {"phenotype": QueryConfig(field="phenotype")}
        """
        return cls(queries=cls._normalize(queries))

    @property
    def fields(self) -> list[str]:
        """Return normalized query field names."""
        return [query.field for query in self.queries]

    def update_queries(self, key: str, value: Any) -> Self:
        """Update a query in the set."""
        queries = []
        for query in self.queries:
            new_query = query
            if hasattr(query, key):
                new_query = QueryConfig.from_inputs(
                    query.field, {**query.to_dict("field"), key: value}
                )
            queries.append(new_query)
        return QueryConfigSet(queries=queries)

    def is_table_valid(self, element_id: str, table: AnnData) -> bool:
        """Check if the query set is valid for the provided table.

        Args:
            element_id: Element key used for error messages.
            table: Table to check for query keys.

        Returns:
            True if all queries can be resolved against the table,
            False otherwise. Also True if the table is given but
            is not an AnnData object for compatibility with other
            annotated elements.
        """
        if (
            element_id is not None
            and table is not None
            and not isinstance(table, AnnData)
        ):
            return True
        #
        return not any(
            query.get_query_keys(element_id, table) is None
            for query in self.queries
        )


class QueryConfigNormalizer:
    """Normalize column/group-style query configurations.

    Before flattening, ``column`` and ``groups`` contain query sets::

        [QueryConfigSet(QueryConfig(...)), QueryConfigSet(QueryConfig(...))]

    The remaining input keys are stored in ``base_config``.

    Examples:
        >>> QueryConfigNormalizer(groups="phenotype").groups
        [QueryConfigSet(QueryConfig(field="phenotype"))]

        >>> QueryConfigNormalizer(groups={"phenotype": ["CD8", "Treg"]}).groups
        [QueryConfigSet(QueryConfig(field="phenotype"), value=["CD8", "Treg"])]

        >>> QueryConfigNormalizer(
        ...     groups=[
        ...         "phenotype",
        ...         {"response": None},
        ...         {"immune": True, "phenotype": "CD8"},
        ...     ],
        ... ).groups
        [QueryConfigSet(...), QueryConfigSet(...), QueryConfigSet(...)]

        >>> n = QueryConfigNormalizer.normalize(
        ...     {"column": "phenotype", "table": "cell_table"},
        ... )
        >>> n.column
        [
            QueryConfigSet(
                queries={
                    "phenotype": QueryConfig(field="phenotype")
                }
            )
        ]
        >>> n.base_config
        {"table": "cell_table"}
    """

    FILTER_FIELDS: ClassVar[tuple[str, str]] = ("column", "groups")

    def __init__(
        self,
        column: list[QueryConfigSet] | None = None,
        groups: list[QueryConfigSet] | None = None,
        base_config: Mapping[str, Any] = MappingProxyType({}),
    ) -> None:
        self.column: list[QueryConfigSet] = self._normalize_field(
            "column", column
        )
        self.groups: list[QueryConfigSet] = self._normalize_field(
            "groups", groups
        )
        self.base_config = dict(base_config)

    def __repr__(self) -> str:
        o = f"{self.__class__.__name__}("
        o += f"base_config={self.base_config!r}, "
        o += f"column={self.column!r}, "
        o += f"groups={self.groups!r})"
        return o

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QueryConfigNormalizer):
            return NotImplemented
        return (
            self.base_config == other.base_config
            and self.column == other.column
            and self.groups == other.groups
        )

    def __hash__(self) -> int:
        return hash(
            (
                frozenset(self.base_config.items()),
                frozenset(self.column),
                frozenset(self.groups),
            )
        )

    @staticmethod
    def _normalize_field(
        name: str,
        value: (
            str
            | Mapping[str, Any]
            | QueryConfig
            | QueryConfigSet
            | Sequence[
                str | Mapping[str, Any] | QueryConfig | QueryConfigSet | None
            ]
            | None
        ) = None,
    ) -> list[QueryConfigSet]:
        """Normalize column/group-like input to a list of query configs.

        Returned structure::

            [QueryConfigSet(...)]}

        Used for ``column`` and ``groups`` key words. Existing
        :class:`~.QueryConfigSet` objects may be passed directly, but mappings
        are interpreted as field-to-query-value mappings.
        """
        if value is None:
            return []
        #
        value = (
            [value]
            if isinstance(value, str | Mapping | QueryConfigSet | QueryConfig)
            else value
        )
        #
        if not _is_seq(value):
            raise TypeError(
                f"`{name}` must be None, a string, mapping, or list/tuple of "
                f"strings or mappings; got {type(value).__name__!r}."
            )
        #
        return [QueryConfigSet.parse(item) for item in value]

    @classmethod
    def normalize(cls, queries: Self | Mapping[str, Any] | None = None) -> Self:
        """Normalize query fields inside a broader sample/element config.

        Normalizes by looking for ``"column"`` and ``"groups"`` in the
        provided ``config`` and normalizes the values to numbered query
        configs. The remaining keys are stored in ``base_config``. If
        the input is already a :class:`~.QueryConfigNormalizer`, it
        is returned unchanged.

        Examples:
            >>> n = QueryConfigNormalizer.normalize(
            ...     {"column": "phenotype", "table": "cell_table"},
            ... )
            >>> n.column
            [
                QueryConfigSet(
                    queries={
                        "phenotype": QueryConfig(field="phenotype")
                    }
                )
            ]
            >>> n.base_config
            {"table": "cell_table"}
        """
        if isinstance(queries, cls):
            return queries
        #
        if not isinstance(queries, Mapping):
            raise TypeError(
                f"Expected a mapping or {cls.__name__}; got "
                f"{type(queries).__name__!r}."
            )
        #
        queries = dict(queries)
        column = queries.pop("column", None)
        groups = queries.pop("groups", None)
        #
        return cls(column=column, groups=groups, base_config=dict(queries))
