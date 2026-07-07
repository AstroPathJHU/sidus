"""classes for parsing column and groups targets."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from dataclasses import field as dataclass_field
from enum import StrEnum
from numbers import Number
from types import MappingProxyType
from typing import Any, ClassVar, Self

import numpy as np
from anndata import AnnData

from sidus.shared.utils._tables import _get_one_table_value_key, get_sidus_keys
from sidus.shared.utils._utils import (
    _is_seq,
    _merge_dicts,
    _parse_dataclass_fields,
)


class QueryOperator(StrEnum):
    """Supported operators.

    Operators are constructed case-insensitively from strings. For example,
    ``QueryOperator("eq")`` resolves to :attr:`EQ`.
    """

    EQ = "EQ"
    NE = "NE"
    GT = "GT"
    LT = "LT"
    GE = "GE"
    LE = "LE"
    IN = "IN"
    BETWEEN = "BETWEEN"
    BITWISE_AND = "BITWISE_AND"
    BITWISE_OR = "BITWISE_OR"

    def __format__(self, format_spec: str) -> str:
        """Format operators with optional user-facing case conversion."""
        if format_spec == "lower":
            return self.value.lower()
        if format_spec == "upper":
            return self.value.upper()
        return str(self.value)

    @classmethod
    def _missing_(cls, value: str | Self) -> Self:
        """Resolve a string or enum member to an enum member."""
        value = value.upper() if isinstance(value, str) else value
        for member in cls:
            if value in (member.value, member) or type(value) is member:
                return member
        formatted_members = [f"{member.value.lower()}" for member in cls]
        raise ValueError(
            f"Invalid query operator {value!r}. "
            f"Expected one of {formatted_members!r}."
        )


_OPS: dict[QueryOperator, Callable] = {
    QueryOperator.LT: np.less,
    QueryOperator.LE: np.less_equal,
    QueryOperator.GT: np.greater,
    QueryOperator.GE: np.greater_equal,
}


@dataclass
class QueryConfig:
    """Represent one normalized target-selection specification.

    The outer mapping key corresponds to the requested table key (for example
    a column/group key). This object stores how that key should be resolved,
    including optional table context and lookup modifiers.
    """

    N_BETWEEN: ClassVar[int] = 2
    ANY: ClassVar[str] = "*"

    field: str
    value: Any = None
    layer_name: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    operator: str | QueryOperator | None = None
    include: bool = True
    kwargs: dict[str, Any] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        self._resolve_value_key()
        self._validate_operator()
        self._validate_value()

    def __str__(self) -> str:
        o = "QueryConfig:\n"
        for fld, value in self.to_dict().items():
            str_val = (
                value.lower() if isinstance(value, QueryOperator) else value
            )
            o += f"\t{fld}={str_val!r},\n"
        return o

    def _resolve_value_key(self):
        """Resolve the value key from the field alias if both are provided."""
        has_value_key = self.value is not None
        has_field_alias = self.field in self.kwargs
        #
        if has_value_key and has_field_alias:
            if self.value != self.kwargs[self.field]:
                raise ValueError(
                    f"Target config for {self.field!r} received both value "
                    f"and field alias {self.field!r} with different values "
                    f"value: {self.value!r} and alias: "
                    f"{self.kwargs[self.field]!r}."
                )
            _ = self.kwargs.pop(self.field)
        elif has_field_alias:
            self.value = self.kwargs.pop(self.field)

    def _validate_operator(self) -> None:
        """Validate and normalize the query operator.

        Raises:
            ValueError: If the operator is not supported.
        """
        if self.operator is None:
            self.operator = (
                QueryOperator.IN if _is_seq(self.value) else QueryOperator.EQ
            )
        #
        self.operator = QueryOperator(self.operator)
        #
        if self.operator in (
            QueryOperator.BITWISE_AND,
            QueryOperator.BITWISE_OR,
        ):
            raise NotImplementedError(
                f"Table '{self.operator.lower()}' queries are not "
                "implemented yet."
            )

    def _validate_value(self) -> None:
        """Validate the query value based on the operator.

        Raises:
            ValueError: If the value is not compatible with the operator.
            TypeError: If the value is not of the expected type for the
                operator.
        """
        if self.operator == QueryOperator.IN and not _is_seq(self.value):
            self.value = [self.value]
        #
        if self.operator == QueryOperator.EQ and _is_seq(self.value):
            raise ValueError(
                "Table 'eq' queries require a scalar value. Got "
                f"{self.value!r}."
            )
        #
        if self.operator in _OPS and not isinstance(self.value, Number):
            raise TypeError(
                f"Table '{self.operator.lower()}' queries require a "
                f"numeric value. Got {type(self.value)!r}."
            )
        #
        if self.operator == QueryOperator.BETWEEN and (
            not _is_seq(self.value)
            or len(self.value) != self.N_BETWEEN
            or not all(isinstance(v, Number) for v in self.value)
        ):
            raise ValueError(
                f"Table 'between' queries require a sequence of two "
                f"values. Got {self.value!r}."
            )

    @classmethod
    def from_inputs(
        cls, field: str, value: Any | Mapping | None = None
    ) -> Self:
        """Normalize user query input into an :class:`.QueryConfig`.

        Args:
            field: Table field name or ignored field when ``value`` is
                already an :class:`.QueryConfig`.
            value: Scalar, sequence, mapping, or existing query object.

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

        Primarily for backwards compatibility with older code that expects a
        dictionary representation of the config. (specifically the
        TablesFilter).
        """
        out = {
            k: v
            for k, v in asdict(self).items()
            if v is not None and k != "kwargs" and k not in keys_to_exclude
        }
        out.update(self.kwargs)
        return out

    def validate_dtype(self, table: AnnData) -> bool:
        """Validate that the resolved data key has an appropriate dtype."""
        if self.dtype is None:
            return True
        keys = get_sidus_keys(table)
        return self.dtype == keys[0]

    def get_table_target_keys(
        self, element_id: str, table: AnnData, *, strict: bool = False
    ) -> str | None:
        """Resolve the likely data key in ``table`` for this config."""
        if self.table_name is not None and self.table_name != element_id:
            return None
        if not self.validate_dtype(table):
            return None
        return _get_one_table_value_key(
            table, self.field, self.var_column, required=strict
        )


@dataclass(frozen=True)
class QueryConfigSet:
    """Collection of normalized field queries.

    Query sets accept the public query input shapes used for
    the element resolvers and subsequent data filtering. Accepts
    ``None``, a field name, one :class:`.QueryConfig`, a mapping
    of field names to query values or query configuration mappings,
    or a sequence of queries.
    """

    queries: Mapping[str, QueryConfig] = dataclass_field(default_factory=dict)
    name: str | None = None

    @classmethod
    def parse(
        cls,
        queries: (
            Self
            | QueryConfig
            | str
            | Mapping[str, Any]
            | Sequence[QueryConfig | str | Mapping[str, Any]]
            | None
        ),
        name: str | None = None,
    ) -> Self:
        """Normalize user query inputs to an :class:`.QueryConfigSet`.

        Args:
            queries: A single query, a mapping of field names to values or
                query objects, or a sequence of query objects.
            name: Optional name for the query set, used for error messages.

        Returns:
            A normalized query specification.

        Raises:
            TypeError: If the input is not a recognized type.
        """
        if isinstance(queries, cls):
            return queries
        return cls(queries=cls.normalize(queries, name=name), name=name)

    @classmethod
    def normalize(
        cls,
        value: (
            str | Mapping[str, Any] | Sequence[str | Mapping[str, Any]] | None
        ),
        name: str,
    ) -> dict[str, dict[str, Any]]:
        """Normalize one target specification entry.

        Examples:
            >>> QueryConfigSet.normalize("phenotype", name="groups")
            >>> QueryConfigSet.queries
            {"phenotype": QueryConfig(value=None, field="phenotype")}
        """
        if value is None:
            return {}
        #
        if isinstance(value, QueryConfig):
            return {value.field: value}
        #
        if isinstance(value, str):
            return {value: QueryConfig(field=value)}
        #
        if isinstance(value, Mapping):
            return {
                str(field): QueryConfig.from_inputs(str(field), value)
                for field, value in value.items()
            }
        #
        if isinstance(value, Sequence):
            out_queries = {}
            for _query in value:
                out_queries.update(cls.normalize(_query, name=name))
            return out_queries
        #
        raise TypeError(
            f"`{name}` entries must be None, a string, mapping, or list/tuple "
            f"of strings or mappings; got {type(value).__name__}."
        )

    @property
    def keys(self) -> tuple[QueryConfig, ...]:
        """Return the normalized queries as a tuple of query objects."""
        return tuple(self.queries.keys())

    @property
    def values(self) -> tuple[QueryConfig, ...]:
        """Return the normalized queries as a tuple of query objects."""
        return tuple(self.queries.values())

    def with_query(self, field: str, value: Any) -> Self:
        """Create a new query set with the provided queries."""
        updated_queries = dict(self.queries)
        updated_queries[field] = QueryConfig.from_inputs(field, value)
        return QueryConfigSet(queries=updated_queries)

    def is_table_valid(self, element_id: str, table: AnnData) -> bool:
        """Check if the query set is valid for the provided table.

        Args:
            element_id: Element key used for error messages.
            table: Table to check for target keys.

        Returns:
            True if all queries can be resolved against the table,
            False otherwise.
        """
        return not any(
            query.get_table_target_keys(element_id, table) is None
            for query in self.values
        )


class QueryConfigNormalizer:
    """Normalize column/group-style target configurations.

    Normalized structure::

        {f"{name}_{i}": {target_name: target_kwargs}}

    Examples:
        >>> n = QueryConfigNormalizer.normalize("phenotype", name="groups")
        >>> n.groups
        {"groups_0": {"phenotype": {"value": None}}}

        >>> n = QueryConfigNormalizer.normalize(
        ...     {"phenotype": ["CD8", "Treg"]}, name="groups"
        ... )
        >>> n.groups
        {"groups_0": {"phenotype": {"value": ["CD8", "Treg"]}}}
    """

    FILTER_FIELDS: ClassVar[tuple[str, str]] = ("column", "groups")

    def __init__(
        self,
        base_config: Mapping[str, Any] = MappingProxyType({}),
        column: Mapping[str, QueryConfigSet] = MappingProxyType({}),
        groups: Mapping[str, QueryConfigSet] = MappingProxyType({}),
    ) -> None:
        self.base_config = dict(base_config)
        self.column: dict[str, QueryConfigSet] | QueryConfigSet = dict(column)
        self.groups: dict[str, QueryConfigSet] | QueryConfigSet = dict(groups)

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

    def __hash__(self):
        return hash(
            (
                frozenset(self.base_config.items()),
                frozenset(self.column.items()),
                frozenset(self.groups.items()),
            )
        )

    @staticmethod
    def drop_empty_values(config: Mapping[str, Any]) -> dict[str, Any]:
        """Drop keys whose values are ``None`` or empty container values."""
        return {
            key: value
            for key, value in config.items()
            if value not in (None, {}, [])
        }

    @staticmethod
    def _validate_input_query(
        value: Mapping[str, Any] | Sequence[str | Mapping[str, Any]], name: str
    ) -> list[str | Mapping[str, Any]]:
        """Validate that the input query is the correct type."""
        value = (
            [value] if isinstance(value, Mapping | QueryConfigSet) else value
        )
        #
        if not _is_seq(value):
            raise TypeError(
                f"`{name}` must be None, a string, mapping, or list/tuple of "
                f"strings or mappings; got {type(value).__name__}."
            )
        #
        if any(
            not isinstance(item, str | Mapping | QueryConfigSet)
            for item in value
        ):
            raise TypeError(
                f"`{name}` entries must be strings or mappings; "
                f"got {[type(item).__name__ for item in value]}."
            )
        #
        return value

    @classmethod
    def normalize(
        cls,
        value: (
            str | Mapping[str, Any] | Sequence[str | Mapping[str, Any]] | None
        ),
        name: str,
    ) -> dict[str, QueryConfigSet]:
        """Normalize column/group-like input to numbered target configs.

        Returned structure::

            {f"{name}_{i}": {target_name: target_kwargs}}

        Used for arguments such as ``column`` and ``groups``.

        Examples:
            >>> n.normalize({"phenotype": ["CD8", "Treg"]}, name="groups")
            {
                "groups_0": QueryConfigSet({
                    "phenotype": QueryConfig(
                        field="phenotype", value=["CD8", "Treg"]
                    )
                })
            }

            >>> n.normalize(
            ...     [
            ...         "phenotype",
            ...         {"response": None},
            ...         {"immune": True, "phenotype": "CD8"},
            ...     ],
            ...     name="groups",
            ... )
            {
                "groups_0": {
                    QueryConfigSet(
                        queries={
                            "phenotype": QueryConfig(field="phenotype")
                        }
                    )
                },
                "groups_1": {
                    QueryConfigSet(
                        queries={
                            "response": QueryConfig(field="response")
                        }
                    )
                },
                "groups_2": {
                    QueryConfigSet(
                        queries={
                            "immune": QueryConfig(field="immune", value=True),
                            "phenotype": QueryConfig(
                                field="phenotype", value="CD8"
                            ),
                        }
                    )
                },
            }
        """
        if value is None:
            return {}
        #
        if isinstance(value, str):
            return {f"{name}_0": QueryConfigSet.parse(value, name=name)}
        #
        value = cls._validate_input_query(value, name)
        #
        out = {}
        preconfigured = {}
        #
        for i, item in enumerate(value):
            # check if it is already a normalized mapping
            if (
                isinstance(item, Mapping)
                and all(isinstance(v, QueryConfigSet) for v in item.values())
                and all(
                    isinstance(k, str) and k.startswith(f"{name}_")
                    for k in item
                )
            ):
                preconfigured.update(item)
            else:
                out[f"{name}_{i}"] = QueryConfigSet.parse(item, name=name)
        #
        if preconfigured:
            n_out = len(out)
            for key, config in preconfigured.items():
                new_key = key
                while new_key in out:
                    new_key = f"{key}_{n_out}"
                    n_out += 1
                out[new_key] = config
        #
        return out

    @classmethod
    def from_fields(cls, config: Mapping[str, Any] | Self) -> Self:
        """Normalize target fields inside a broader sample/element config.

        Normalizes by looking for "column" and "groups" in the
        provided ``config`` and normalizes the values to numbered target
        configs using :meth:`normalize`.

        Examples:
            >>> n = QueryConfigNormalizer()
            >>> n = QueryConfigNormalizer.from_fields(
            ...     {"column": "phenotype", "table": "cell_table"},
            ... )
            >>> n.to_dict()
            {
                "column": {
                    "column_0": {
                        QueryConfigSet(
                            queries={
                                "phenotype": QueryConfig(field="phenotype")
                            }
                        )
                    }
                },
                "table": "cell_table",
            }
        """
        if isinstance(config, cls):
            return config
        #
        if not isinstance(config, Mapping):
            raise TypeError(
                f"Expected a mapping or QueryConfigNormalizer; got "
                f"{type(config).__name__}."
            )
        #
        config = dict(config)
        #
        base_fields = {
            k: cls.normalize(config.pop(k, None), name=k)
            for k in cls.FILTER_FIELDS
        }
        #
        return cls(base_config=config, **base_fields)

    @property
    def annotation(self) -> dict[str, Any]:
        """Returns the column and groups annotation from the config."""
        return {
            k: getattr(self, k) for k in self.FILTER_FIELDS if getattr(self, k)
        }

    def to_dict(
        self, keys_to_include: list[str] | None = None
    ) -> dict[str, Any]:
        """Return the normalized config as a dictionary."""
        config_dict = {
            **self.base_config,
            **{
                k: getattr(self, k)
                for k in self.FILTER_FIELDS
                if getattr(self, k)
            },
        }
        #
        if keys_to_include is None:
            return config_dict
        #
        return {k: v for k, v in config_dict.items() if k in keys_to_include}

    def merge(self, *other: Self) -> Self:
        """Merge another config into this one.

        Other values override earlier values for shared config keys.
        """
        for other_config in other:
            if not isinstance(other_config, QueryConfigNormalizer):
                raise TypeError(
                    f"Cannot merge {type(other_config).__name__} into "
                    "QueryConfigNormalizer."
                )
        return QueryConfigNormalizer(
            base_config=_merge_dicts(
                self.base_config, *(other.base_config for other in other)
            ),
            column=_merge_dicts(
                self.column, *(other.column for other in other)
            ),
            groups=_merge_dicts(
                self.groups, *(other.groups for other in other)
            ),
        )

    def with_fields(self, *, base_only: bool = False, **kwargs) -> Self:
        """Create a new config with the provided fields."""
        return QueryConfigNormalizer(
            base_config=_merge_dicts(self.base_config, kwargs),
            column=self.column if not base_only else {},
            groups=self.groups if not base_only else {},
        )

    def copy(
        self,
        context_kwargs: Mapping[str, Any] = MappingProxyType({}),
        *,
        is_table_element: bool = False,
    ) -> Self:
        """Create a copy of the config with the provided type and context.

        Args:
            context_kwargs: Additional context to include in the base config.
            is_table_element: Whether the element is a table element. If True,
                column and groups configs are retained; otherwise, they are
                cleared.

        Returns:
            A new instance of QueryConfigNormalizer with the specified element
            type and context.
        """
        base_config = self.base_config.copy()
        if not is_table_element:
            base_config.update(context_kwargs)
        return QueryConfigNormalizer(
            base_config=base_config,
            column=self.column if is_table_element else {},
            groups=self.groups if is_table_element else {},
        )

    @staticmethod
    def _flatten_one_query(
        config: dict[str, QueryConfigSet], name: str
    ) -> dict[str, QueryConfig]:
        """Flatten normalized target configs back to original input format.

        This is used when propagating resolved configs back.

        Args:
            config: Normalized config to flatten and remove top level numbered
                keys to a key - :class:`~.QueryConfig` mapping.
            name: Target field prefix used for numbered keys.

        Returns:
            Flattened config with numbered keys removed.
        """
        #
        out = {}
        for key, targets in config.items():
            if not (
                isinstance(key, str)
                and key.startswith(f"{name}_")
                and isinstance(targets, QueryConfigSet)
            ):
                raise TypeError(
                    "Field to flatten must be a mapping of numbered keys to "
                    "QueryConfigSet objects; got type "
                    f"{type(targets).__name__} with key {key!r}."
                )
            out.update(targets.queries)
        return out

    def flatten(
        self,
        *,
        element_id: str | None = None,
        table: AnnData | None = None,
    ) -> dict[str, dict[str, QueryConfig] | Any]:
        """Flatten normalized target configs back to original input format.

        This is used when propagating resolved configs back. If ``element_id``
        and ``table`` are provided, only valid query configs will be retained.
        """
        for fld in self.FILTER_FIELDS:
            targets: dict[str, QueryConfigSet] = getattr(self, fld)
            if isinstance(targets, QueryConfigSet):
                continue
            if element_id is not None and table is not None:
                targets = {
                    k: v
                    for k, v in targets.items()
                    if v.is_table_valid(element_id, table)
                }
            setattr(self, fld, self._flatten_one_query(targets, name=fld))
