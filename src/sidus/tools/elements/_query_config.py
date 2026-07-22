"""Normalize table column and group query configurations."""

from collections.abc import Mapping, Sequence
from dataclasses import InitVar, asdict, dataclass
from dataclasses import field as dataclass_field
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Self

from anndata import AnnData
from pydantic.functional_validators import BeforeValidator

from sidus.shared._types import BaseStrEnumWithAlias, ElementType
from sidus.shared.utils._tables import _get_one_table_value_key, get_sidus_keys
from sidus.shared.utils._utils import _is_seq, _parse_dataclass_fields
from sidus.tools._operator import Operation, QueryOperator

# pylint: disable=no-value-for-parameter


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
        operation: Optional query operator. String inputs are normalized to
            :class:`~.QueryOperator` during initialization.
        include: Whether matching values should be included by downstream
            filters.
        kwargs: Additional keyword metadata preserved with the query.
    """

    VALUE_KEY_ERROR = (
        "Query config for {field!r} received both value and field alias "
        "{field!r} with different values value: {value!r} and alias: "
        "{alias!r}."
    )

    field: str
    value: Any = None
    #
    layer_name: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    #
    operation: InitVar[str | Operation | None] = None
    join: InitVar[str | None] = None
    include: InitVar[bool] = True
    #
    kwargs: dict[str, Any] = dataclass_field(default_factory=dict)

    def __post_init__(
        self, operation: str | Operation | None, join: str | None, include: bool
    ) -> None:
        self.value, self.kwargs = self._resolve_value_key(
            self.field, self.value, self.kwargs
        )
        self._operator = QueryOperator(
            value=self.value, operation=operation, join=join, include=include
        )
        self.value = self._operator.value  # normalize value to operator type

    @staticmethod
    def _resolve_value_key(field: str, value: Any, kwargs: dict) -> tuple[Any, dict]:
        """Resolve the value key from the field alias if both are provided."""
        has_value_key = value is not None
        has_field_alias = field in kwargs
        #
        if has_value_key and has_field_alias:
            if value != kwargs[field]:
                msg = QueryConfig.VALUE_KEY_ERROR.format(
                    field=field, value=value, alias=kwargs[field]
                )
                raise ValueError(msg)
            _ = kwargs.pop(field)
        elif has_field_alias:
            value = kwargs.pop(field)
        #
        return value, kwargs

    @classmethod
    def from_inputs(cls, field: str, value: Any | Mapping | None = None) -> Self:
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
            fld_kwargs = _parse_dataclass_fields(cls, value, positionals="field")
            return cls(field=str(field), **fld_kwargs)
        return cls(field=str(field), value=value)

    @property
    def operator(self) -> QueryOperator:
        """Return the query operator for this config."""
        return self._operator

    def to_dict(
        self, *keys_to_exclude, operators_as_strings: bool = False
    ) -> dict[str, Any]:
        """Convert this config to a plain dictionary representation.

        Args:
            *keys_to_exclude: Field names to omit from the returned mapping.
            operators_as_strings: Whether to convert query operators to
                strings.

        Returns:
            Non-``None`` dataclass fields plus any extra ``kwargs`` values.
        """
        out = {
            k: v
            for k, v in asdict(self).items()
            if v is not None and k not in ["kwargs", *keys_to_exclude]
        }
        if operators_as_strings:
            for key in ["operation", "join"]:
                if key in out.get("operation", {}) and isinstance(
                    out["operation"][key], BaseStrEnumWithAlias
                ):
                    out["operation"][key] = str(out["operation"][key])
        return {**out, **self.kwargs}


@dataclass
class QueryConfigSet:
    """Collection of normalized field queries.

    Query sets accept the public query input shapes used by element resolvers
    and downstream data filters: ``None``, one field name, one
    :class:`~.QueryConfig`, a mapping of field names to query values or query
    configuration mappings, or a sequence of those query entries. Sequence
    inputs are flattened in order; repeated fields are preserved as separate
    query configs.
    """

    queries: list[QueryConfig] = dataclass_field(default_factory=list)

    def __len__(self) -> int:
        """Return the number of query fields in this set."""
        return len(self.queries)

    @classmethod
    def _normalize(cls, queries: Any) -> list[QueryConfig]:
        """Normalize a query specification entry.

        Args:
            queries: Query input to normalize into query configs.

        Returns:
            List of normalized query configs.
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
            if (
                "queries" in queries
                and len(queries) == 1
                and isinstance(queries["queries"], Sequence)
            ):
                normalized = []
                for serialized_query in queries["queries"]:
                    query_config = dict(serialized_query)
                    field = query_config.pop("field")
                    normalized.append(QueryConfig.from_inputs(field, query_config))
                return normalized
            return [
                QueryConfig.from_inputs(str(field), value)
                for field, value in queries.items()
            ]
        #
        if isinstance(queries, Sequence):
            return [q for query in queries for q in cls._normalize(query)]
        #
        msg = (
            f"Query entries must be None, a string, mapping, or list/tuple "
            f"of strings or mappings; got {type(queries).__name__}."
        )
        raise TypeError(msg)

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
            [QueryConfig(field="phenotype")]
        """
        return cls(queries=cls._normalize(queries))

    @property
    def fields(self) -> list[str]:
        """Return normalized query field names."""
        return [query.field for query in self.queries]

    def as_string(self) -> str:
        """Return a string representation of the query set."""
        return ", ".join(
            [str(q.to_dict(operators_as_strings=True)) for q in self.queries if q.field]
        )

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

    def is_table_valid(self, element_id: str | None, table: ElementType | None) -> bool:
        """Check if the query set is valid for the provided table.

        Args:
            element_id: Element key used for error messages.
            table: Table to check for query keys.

        Returns:
            True if ALL queries can be resolved against the table,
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
        dtype = get_sidus_keys(table)[0]
        #
        return all(
            _get_one_table_value_key(table, query.field, query.var_column, required=False)
            for query in self.queries
            if (query.table_name is None or query.table_name == element_id)
            and (query.dtype is None or query.dtype == dtype)
        )


@dataclass(repr=False, init=False)
class QueryConfigNormalizer:
    """Normalize column/group-style query configurations.

    Before annotation parsing, ``column`` and ``groups`` contain query sets::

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
        [QueryConfigSet(queries=[QueryConfig(field="phenotype")])]
        >>> n.base_config
        {"table": "cell_table"}
    """

    FILTER_FIELDS: ClassVar[tuple[str, str]] = ("column", "groups")

    column: list[QueryConfigSet] = dataclass_field(default_factory=list)
    groups: list[QueryConfigSet] = dataclass_field(default_factory=list)
    base_config: dict[str, Any] = dataclass_field(default_factory=dict)

    def __init__(
        self,
        column: list[QueryConfigSet] | None = None,
        groups: list[QueryConfigSet] | None = None,
        base_config: Mapping[str, Any] = MappingProxyType({}),
    ) -> None:
        self.column: list[QueryConfigSet] = self._normalize_field("column", column)
        self.groups: list[QueryConfigSet] = self._normalize_field("groups", groups)
        self.base_config = dict(base_config)

    def __repr__(self) -> str:
        o = f"{self.__class__.__name__}("
        o += f"base_config={self.base_config!r}, "
        o += f"column={self.column!r}, "
        o += f"groups={self.groups!r})"
        return o

    @staticmethod
    def _normalize_field(
        name: str,
        value: (
            str
            | Mapping[str, Any]
            | QueryConfig
            | QueryConfigSet
            | Sequence[str | Mapping[str, Any] | QueryConfig | QueryConfigSet | None]
            | None
        ) = None,
    ) -> list[QueryConfigSet]:
        """Normalize column/group-like input to a list of query configs.

        Returned structure::

            [QueryConfigSet(...)]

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
            msg = (
                f"`{name}` must be None, a string, mapping, or list/tuple "
                f" of strings or mappings; got {type(value).__name__!r}."
            )
            raise TypeError(msg)
        #
        return [QueryConfigSet.parse(item) for item in value]

    @classmethod
    def normalize(cls, queries: Self | Mapping[str, Any] | None) -> Self:
        """Normalize query fields inside a broader sample/element config.

        Normalizes by looking for ``"column"`` and ``"groups"`` in the
        provided ``config`` and normalizes each value to a list of query sets.
        The remaining keys are stored in ``base_config``. If the input is
        already a :class:`~.QueryConfigNormalizer`, it is returned unchanged.

        Examples:
            >>> n = QueryConfigNormalizer.normalize(
            ...     {"column": "phenotype", "table": "cell_table"},
            ... )
            >>> n.column
            [QueryConfigSet(queries=[QueryConfig(field="phenotype")])]
            >>> n.base_config
            {"table": "cell_table"}
        """
        if isinstance(queries, cls):
            return queries
        #
        if queries is None:
            return cls()
        #
        if not isinstance(queries, Mapping):
            msg = f"Expected a mapping or {cls.__name__}; got {type(queries).__name__!r}."
            raise TypeError(msg)
        #
        queries = dict(queries)
        column = queries.pop("column", None)
        groups = queries.pop("groups", None)
        #
        return cls(column=column, groups=groups, base_config=dict(queries))


NormalizedQueryType = Annotated[
    QueryConfigNormalizer, BeforeValidator(QueryConfigNormalizer.normalize)
]
