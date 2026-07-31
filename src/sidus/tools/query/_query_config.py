"""Normalize table column and group query configurations."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Self
from uuid import UUID, uuid4

from anndata import AnnData
from anndata.acc import A, GraphMapAcc, LayerAcc, LayerMapAcc, MetaAcc, MultiMapAcc
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, RootModel, model_validator
from pydantic_core import PydanticUndefinedType

from sidus.shared._types import ElementType
from sidus.tools.query._operator import QueryOperator
from sidus.utils._tables import _get_one_table_value_key, get_sidus_keys
from sidus.utils._utils import _is_seq, _parse_dataclass_fields


class Query(BaseModel):
    """Represent one immutable, normalized table query specification."""

    VALUE_KEY_ERROR: ClassVar[str] = (
        "Query config for '%s' received both named and alias "
        "'%s' with different values value: '%s' and alias: '%s'."
    )
    MIXED_OPERATOR_ERROR: ClassVar[str] = (
        "Query config for '%s' cannot combine nested 'operator' with "
        "flat operator keys '%s'. Use one representation."
    )

    field: str | None = None
    operator: QueryOperator = Field(default_factory=QueryOperator)
    #
    layer_name: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    table_key: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    kwargs: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @staticmethod
    def _resolve_value_key(field: str, value: Any, kwargs: dict) -> tuple[Any, dict]:
        """Resolve the value key from the field alias if both are provided."""
        if field not in kwargs:
            return value, kwargs
        if value in (None, kwargs.get(field)):
            return kwargs.pop(field), kwargs
        msg = Query.VALUE_KEY_ERROR % (field, "value", value, kwargs[field])
        raise ValueError(msg)

    @model_validator(mode="before")
    @classmethod
    def _normalize_operator_input(cls, data: Any) -> Any:
        """Normalize flat operator input into the nested operator field."""
        if not isinstance(data, Mapping):
            return data
        #
        d = dict(data)
        flat = {key: d.pop(key) for key in list(QueryOperator.model_fields) if key in d}
        parsed = _parse_dataclass_fields(cls, d)
        #
        field = parsed.get("field")
        kwargs = parsed.get("kwargs", {})
        has_value_alias = field in kwargs
        value, kwargs = cls._resolve_value_key(field, flat.get("value"), kwargs)
        #
        if has_value_alias:
            flat.update(value=value)
        #
        if "operator" in parsed and flat:
            msg = cls.MIXED_OPERATOR_ERROR % (field, sorted(flat))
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

    @property
    def value(self) -> Any:
        """Return the normalized value owned by this config's operator."""
        return self.operator.value

    def to_dict(self) -> dict[str, Any]:
        """Convert this config to its flat compatibility representation."""
        out = self.model_dump(mode="python", exclude_none=True)
        metadata = out.pop("kwargs", {})
        operation = dict(out.pop("operator", {}))
        return {**out, **metadata, **operation}

    def is_awkfield(
        self,
        table_key: MetaAcc | MultiMapAcc | GraphMapAcc | LayerAcc | LayerMapAcc | None = None,
    ) -> bool:
        """If the query has a ':' indicating it could be used for awkward access."""
        is_table_key_obsm = (table_key or self.table_key) in (None, A.obsm, "obsm")
        # pylint: disable=unsupported-membership-test
        return self.field is not None and ":" in self.field and is_table_key_obsm

    def get_query_keys(
        self, table: AnnData, element_id: str | None = None, *, strict: bool = False
    ) -> MetaAcc | MultiMapAcc | GraphMapAcc | LayerAcc | LayerMapAcc | None:
        """Resolve the AnnData source location containing this query's field.

        Args:
            element_id: Table element key being evaluated.
            table: Table to search for ``field``.
            strict: Whether missing fields should raise instead of returning
                ``None``.

        Returns:
            The resolved table value location, such as ``"obs"`` or
            ``"var"``, or ``None`` when this query does not apply to the
            table.

        Examples:
            >>> query = Query(field="phenotype")
            >>> query.get_query_keys(table=adata, element_id="cell_table")
            'obs'
            >>> query = Query(field="gene_name", table_key="var")
            >>> query.get_query_keys(table=adata, element_id="gene_table")
            'var'
            >>> query = Query(field="gene_id", var_column="gene_alias")
            >>> query.get_query_keys(table=adata, element_id="gene_table")
            'var'
        """
        if (None in (element_id, self.table_name) or self.table_name == element_id) and (
            None in (self.dtype, get_sidus_keys(table)[0])
            or self.dtype == get_sidus_keys(table)[0]
        ):
            return _get_one_table_value_key(
                table,
                self.field,
                self.var_column,
                self.layer_name,
                self.table_key,
                required=strict,
            )
        return None


class QuerySet(RootModel):
    """Collection of normalized field queries.

    Query sets accept the public query input shapes used by element resolvers
    and downstream data filters: ``None``, one field name, one
    :class:`~.Query`, a mapping of field names to query values or query
    configuration mappings, or a sequence of those query entries. Sequence
    inputs are flattened in order; repeated fields are preserved as separate
    query configs.
    """

    root: list[Query] = Field(default_factory=list)

    _source_token: UUID = PrivateAttr(default_factory=uuid4)

    __hash__ = None

    model_config = ConfigDict(revalidate_instances="always", validate_default=True)

    def __len__(self) -> int:
        """Return the number of query fields in this set."""
        return len(self.root)

    def __eq__(self, other: object) -> bool:
        """Compare query contents without exposing private source provenance."""
        if not isinstance(other, QuerySet):
            return NotImplemented
        return self.root == other.root

    def __iter__(self):
        return iter(self.root)

    def __getitem__(self, item) -> Query:
        return self.root[item]

    @property
    def source_token(self) -> UUID:
        """Return the private identity of the user-supplied query source."""
        return self._source_token

    @property
    def fields(self) -> list[str]:
        """Return normalized query field names."""
        return [query.field for query in self]

    @staticmethod
    def _expand_one_query_entry(field: str, value: Any) -> Query | dict[str, Any]:
        """Expand one field-to-value entry into a normalized query input."""
        if isinstance(value, Query):
            return value
        if isinstance(value, Mapping):
            mapping = dict(value)
            if "field" in mapping and mapping["field"] != field:
                msg = Query.VALUE_KEY_ERROR % (field, "field", field, mapping["field"])
                raise ValueError(msg)
            mapping.pop("field", None)
            return {"field": field, **mapping}
        return Query(field=field, value=value)

    @classmethod
    def _expand_query_entries(cls, value: Any) -> list[Query | dict[str, Any]]:
        if value is None or isinstance(value, PydanticUndefinedType):
            return []
        if isinstance(value, QuerySet):
            return list(value.root)
        if isinstance(value, Query):
            return [value]
        if isinstance(value, str):
            return [Query(field=value)]
        if isinstance(value, Mapping):
            mapping = dict(value)
            if "field" in mapping:
                return [mapping]
            return [cls._expand_one_query_entry(field, val) for field, val in mapping.items()]
        if _is_seq(value):
            return [entry for item in value for entry in cls._expand_query_entries(item)]
        msg = (
            "Query entries must be None, a string, mapping, or list/tuple "
            f"of strings or mappings; got {type(value).__name__}."
        )
        raise TypeError(msg)

    @model_validator(mode="before")
    @classmethod
    def _normalize_root(cls, data: Any) -> Any:
        if isinstance(data, cls):
            return data.root
        return cls._expand_query_entries(data)

    @model_validator(mode="wrap")
    @classmethod
    def _retain_source_token(cls, data: Any, handler: Any) -> Self:
        """Retain provenance when Pydantic validates an existing query set."""
        query_set: Self = handler(data)
        if isinstance(data, cls):
            query_set._source_token = data.source_token  # pylint: disable=protected-access
        return query_set

    @classmethod
    def from_inputs(cls, queries, **kwargs) -> Self:
        """Create a query set from user-supplied query inputs.

        Args:
            queries: User-supplied query input, which may be None, a string,
                a mapping of field names to query values or query configuration
                mappings, or a sequence of those query entries.
            **kwargs: Arguments to be added to the query set as a single query entry. If
                ``queries`` is None or a string, the kwargs will be added to the
                single query entry created from the string or None value.

        Returns:
            A new :class:`~.QuerySet` instance containing the normalized
            query entries.
        """
        if (queries is None or isinstance(queries, str)) and kwargs:
            return cls(Query(field=queries, **kwargs))
        expanded = cls._expand_query_entries(queries)
        if kwargs:
            expanded.append(Query(**kwargs))
        return cls(root=expanded)

    def as_string(self) -> str:
        """Return a string representation of the query set."""
        return ", ".join([str(q.to_dict()) for q in self if q.field])

    def update_queries(self, key: str, value: Any, on_queries: Self | None = None) -> Self:
        """Update a query in the set, returning a new query set with the updated value."""
        known_keys = set(Query.model_fields) | set(QueryOperator.model_fields)
        if key not in known_keys:
            msg = f"Query has no attribute {key!r}."
            raise AttributeError(msg)
        #
        queries = [
            (
                Query(**{**query.to_dict(), key: value})
                if on_queries is None or query in on_queries
                else query
            )
            for query in self
        ]
        #
        updated = QuerySet(queries)
        updated._source_token = self.source_token  # pylint: disable=protected-access
        #
        return updated

    def is_table_valid(self, element_id: str | None, table: ElementType | None) -> bool:
        """Check if the query set is valid for the provided table.

        Args:
            element_id: Element key used for error messages.
            table: Table to check for query keys.

        Returns:
            True if ALL queries can be resolved against the table, False otherwise.
            Also True if the table is given but is not an AnnData object for compatibility
            with other annotated elements.
        """
        if table is None or not isinstance(table, AnnData):
            return True
        return all(
            query.get_query_keys(table=table, element_id=element_id) is not None
            for query in self
        )


class QueryNormalizer(BaseModel):
    """Normalize column/group-style query configurations.

    Before annotation parsing, ``column`` and ``groups`` contain query sets::

        [QuerySet(Query(...)), QuerySet(Query(...))]

    The remaining input keys are stored in ``base_config``.

    Examples:
        >>> QueryNormalizer(groups="phenotype").groups
        [QuerySet(Query(field="phenotype"))]

        >>> QueryNormalizer(groups={"phenotype": ["CD8", "Treg"]}).groups
        [QuerySet(Query(field="phenotype"), value=["CD8", "Treg"])]

        >>> QueryNormalizer(
        ...     groups=[
        ...         "phenotype",
        ...         {"response": None},
        ...         {"immune": True, "phenotype": "CD8"},
        ...     ],
        ... ).groups
        [QuerySet(...), QuerySet(...), QuerySet(...)]

        >>> n = QueryNormalizer(column="phenotype", table="cell_table")
        >>> n.column
        [QuerySet([Query(field="phenotype")])]
        >>> n.base_config
        {"table": "cell_table"}
    """

    FILTER_FIELDS: ClassVar[tuple[str, str]] = ("column", "groups")

    column: list[QuerySet] = Field(default_factory=list)
    groups: list[QuerySet] = Field(default_factory=list)
    base_config: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _normalize_model_input(cls, data: Any) -> Any:
        """Partition filter fields from mapping configuration input."""
        if not isinstance(data, Mapping) or isinstance(data, cls):
            return data
        #
        norm = dict(data)
        column = norm.pop("column", None)
        groups = norm.pop("groups", None)
        base_config = norm.pop("base_config", {})
        if not isinstance(base_config, Mapping):
            return {
                "column": cls._normalize_field("column", column),
                "groups": cls._normalize_field("groups", groups),
                "base_config": base_config,
            }
        norm.update(base_config)
        return {
            "column": cls._normalize_field("column", column),
            "groups": cls._normalize_field("groups", groups),
            "base_config": norm,
        }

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
            | Query
            | QuerySet
            | Sequence[str | Mapping[str, Any] | Query | QuerySet | None]
            | None
        ) = None,
    ) -> list[QuerySet]:
        """Normalize column/group-like input to a list of query configs."""
        if value is None:
            return []
        if isinstance(value, str | Mapping | Query | QuerySet):
            value = [value]
        if not _is_seq(value):
            msg = (
                f"`{name}` must be None, a string, mapping, or list/tuple "
                f"of strings or mappings; got {type(value).__name__!r}."
            )
            raise TypeError(msg)
        return [QuerySet.model_validate(item) for item in value]
