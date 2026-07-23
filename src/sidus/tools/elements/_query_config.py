"""Normalize table column and group query configurations."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Self

from anndata import AnnData
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)
from pydantic.functional_validators import BeforeValidator

from sidus.shared._types import ElementType
from sidus.shared.utils._tables import _get_one_table_value_key, get_sidus_keys
from sidus.shared.utils._utils import _is_seq, _parse_dataclass_fields
from sidus.tools._operator import QueryOperator

# pylint: disable=no-value-for-parameter

VALUE_KEY_ERROR = (
    "Query config for {field!r} received both named and alias "
    "{field!r} with different values value: {value!r} and alias: "
    "{alias!r}."
)


def _resolve_value_key(field: str, value: Any, kwargs: dict) -> tuple[Any, dict]:
    """Resolve the value key from the field alias if both are provided."""
    if field not in kwargs:
        return value, kwargs
    if value in (None, kwargs.get(field)):
        return kwargs.pop(field), kwargs
    msg = VALUE_KEY_ERROR.format(field=field, value=value, alias=kwargs[field])
    raise ValueError(msg)


class QueryConfig(BaseModel):
    """Represent one immutable, normalized table query specification."""

    FLAT_OPERATOR_KEYS: ClassVar[tuple[str, ...]] = (
        "value",
        "operation",
        "join",
        "include",
    )
    MIXED_OPERATOR_ERROR: ClassVar[str] = (
        "Query config for {field!r} cannot combine nested 'operator' with "
        "flat operator keys {keys!r}. Use one representation."
    )

    field: str | None = None
    operator: QueryOperator = Field(default_factory=QueryOperator)
    #
    layer_name: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    #
    kwargs: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    def __init__(self, field: str | None = None, /, **data: Any) -> None:
        """Initialize a query config, preserving the legacy positional field."""
        if field is not None:
            if "field" in data:
                msg = "QueryConfig received both positional and named 'field' arguments."
                raise TypeError(msg)
            data["field"] = field
        super().__init__(**data)

    @model_validator(mode="before")
    @classmethod
    def _normalize_operator_input(cls, data: Any) -> Any:
        """Normalize flat operator input into the nested operator field."""
        if not isinstance(data, Mapping):
            return data
        #
        d = dict(data)
        flat = {key: d.pop(key) for key in cls.FLAT_OPERATOR_KEYS if key in d}
        parsed = _parse_dataclass_fields(cls, d)
        #
        field = parsed.get("field")
        kwargs = parsed.get("kwargs", {})
        value, kwargs = _resolve_value_key(field, flat.get("value"), kwargs)
        #
        if value is not None:
            flat.update(value=value)
        #
        if "operator" in parsed and flat:
            msg = cls.MIXED_OPERATOR_ERROR.format(field=field, keys=sorted(flat))
            raise ValueError(msg)
        #
        if "operator" not in parsed:
            parsed.update(operator=flat, kwargs=kwargs)
            return parsed
        #
        if isinstance(parsed.get("operator"), Mapping):
            parsed["operator"] = dict(parsed["operator"])
        parsed.update(kwargs=kwargs)
        #
        return parsed

    @classmethod
    def from_inputs(
        cls, field: str | None = None, value: Any | Self | Mapping | None = None
    ) -> Self:
        """Normalize user query input into an :class:`~.QueryConfig`."""
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            parsed = _parse_dataclass_fields(cls, value, extra=cls.FLAT_OPERATOR_KEYS)
            field, parsed = _resolve_value_key("field", field, parsed)
            return cls(field=field, **parsed)
        #
        return cls(field=field, value=value)

    @property
    def value(self) -> Any:
        """Return the normalized value owned by this config's operator."""
        return self.operator.value

    @model_serializer(mode="wrap")
    def _serialize_flat(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Serialize the nested operator in the established flat wire shape."""
        serialized = handler(self)
        operator = serialized.pop("operator")
        return {**serialized, **operator}

    def to_dict(self) -> dict[str, Any]:
        """Convert this config to its flat compatibility representation."""
        out = self.model_dump(mode="python", exclude_none=True)
        metadata = out.pop("kwargs", {})
        return {**out, **metadata}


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
                return [
                    QueryConfig.from_inputs(value=dict(q)) for q in queries["queries"]
                ]
            return [QueryConfig.from_inputs(field, q) for field, q in queries.items()]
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
        return ", ".join([str(q.to_dict()) for q in self.queries if q.field])

    def update_queries(self, key: str, value: Any) -> Self:
        """Update a query in the set."""
        known_keys = set(QueryConfig.model_fields) | set(QueryConfig.FLAT_OPERATOR_KEYS)
        if key not in known_keys:
            msg = f"QueryConfig has no attribute {key!r}."
            raise AttributeError(msg)
        #
        queries = [
            QueryConfig.from_inputs(value={**query.to_dict(), key: value})
            for query in self.queries
        ]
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
        self.base_config: dict[str, Any] = dict(base_config)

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

        if queries is None:
            return cls()

        if not isinstance(queries, Mapping):
            msg = f"Expected a mapping or {cls.__name__}; got {type(queries).__name__!r}."
            raise TypeError(msg)

        queries = dict(queries)
        column = queries.pop("column", None)
        groups = queries.pop("groups", None)
        config = queries.pop("base_config", {})
        queries.update(config)

        return cls(column=column, groups=groups, base_config=dict(queries))


NormalizedQueryType = Annotated[
    QueryConfigNormalizer, BeforeValidator(QueryConfigNormalizer.normalize)
]
