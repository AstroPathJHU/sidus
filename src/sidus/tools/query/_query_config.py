"""Normalize table column and group query configurations."""

from collections.abc import Callable, Generator, Mapping
from typing import Any, ClassVar, Self
from uuid import UUID, uuid4

from anndata import AnnData
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    model_validator,
)

from sidus.shared._types import ElementType
from sidus.tools.query._predicates import (
    KEY_ERROR,
    Agg,
    Column,
    Join,
    Predicate,
    Select,
    Where,
)
from sidus.tools.query._predicates import select as select_clause
from sidus.tools.query._predicates import where as where_clause
from sidus.tools.query._types import LogicalOperator, Operator


class Query(BaseModel):
    """Represent one immutable, normalized table query specification."""

    MIXED_OPERATOR_ERROR: ClassVar[str] = (
        "Query for '%s' cannot combine nested 'operator' with "
        "flat operator keys '%s'. Use one representation."
    )
    _source_token: UUID = PrivateAttr(default_factory=uuid4)

    __hash__ = None

    column: tuple[Column, ...] = ()
    where: Predicate | tuple[Predicate, ...] | None = None
    groupby: tuple[Column, ...] = ()
    agg: tuple[Agg, ...] = ()
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    @property
    def fields(self) -> Any:
        """Return the normalized value owned by this config's column."""
        return [query.field for query in self.column]

    @property
    def source_token(self) -> UUID:
        """Return the private identity of the user-supplied query source."""
        return self._source_token

    @model_validator(mode="wrap")
    @classmethod
    def _retain_source_token(cls, data: Any, handler: Any) -> Self:
        """Retain provenance when Pydantic validates an existing query set."""
        query_set: Self = handler(data)
        if isinstance(data, cls):
            query_set._source_token = data.source_token  # pylint: disable=protected-access
        return query_set

    @staticmethod
    def _expand_query(field: str, value: Any, func: Callable) -> Where | Agg | dict[str, Any]:
        """Expand one field-to-value entry into a normalized query input."""
        if isinstance(value, (Where, Join, Agg)):
            return value
        if isinstance(value, Mapping):
            mapping = dict(value)
            if Column.FIELD in mapping and mapping[Column.FIELD] != field:
                args = (field, Column.FIELD, field, mapping[Column.FIELD])
                msg = KEY_ERROR % args
                raise ValueError(msg)
            mapping.pop(Column.FIELD, None)
            return {Column.FIELD: field, **mapping}
        return func(field=field, value=value)

    @classmethod
    def parse_predicate(cls, obj: Any, func: Callable) -> Where | Join:
        """Parse a Query configuration from a dictionary."""
        if obj is None or isinstance(obj, (Column, Where, Agg, Select)) or len(obj) == 0:
            return obj
        if isinstance(obj, (list, tuple)):
            predicates = tuple(cls.parse_predicate(item, func) for item in obj)
            if len(predicates) == 1:
                return predicates[0]
            return Join(operator=LogicalOperator.OR, operands=predicates)
        if isinstance(obj, str):
            return func(field=obj, operator=Operator.EQ, value=None)
        if not isinstance(obj, Mapping):
            msg = (
                "Query entries must be a string, mapping, or list/tuple "
                f"of strings or mappings; got {type(obj).__name__}."
            )
            raise TypeError(msg)
        #
        if len(obj) == 1:
            key, content = next(iter(obj.items()))
            if key == LogicalOperator.AND:
                return Join(
                    operator="and",
                    operands=tuple(cls.parse_predicate(item, func) for item in content),
                )
            if key == LogicalOperator.NOT:
                return Join(
                    operator=LogicalOperator.NOT,
                    operands=(cls.parse_predicate(content, func),),
                )
        #
        mapping = dict(obj)
        if Column.FIELD in mapping:
            return func(**mapping)
        return Join(
            operator=LogicalOperator.AND,
            operands=(cls._expand_query(field, val, func) for field, val in mapping.items()),
        )

    @model_validator(mode="before")
    @classmethod
    def parse_all_predicates(cls, obj: Any) -> Any:
        """Parse all predicates in the query configuration."""
        if not isinstance(obj, Mapping):
            return obj
        #
        mapping = dict(obj)
        where = cls.parse_predicate(mapping.pop("where", None), where_clause)
        selectable = select_clause(**mapping)
        #
        if where is not None:
            where = Join(operands=(selectable.where, where), operator=LogicalOperator.AND)
        return {
            "column": selectable.column,
            "where": where,
            "agg": selectable.agg,
            "groupby": selectable.groupby,
        }

    def iter_query(self, attr: str | None = None) -> Generator[Column, None, None]:
        """Iterate over the column queries in the query set.

        Yeild those that have a given attribute if specified.
        """
        for query in self.column:
            if attr is None or hasattr(query, attr):
                yield query

    def as_string(self) -> str:
        """Return a string representation of the query set."""
        return ", ".join(
            [str(q.model_dump(include_none=False)) for q in self.column if q.field]
        )

    def is_table_valid(self, element_id: str | None, table: ElementType | None) -> bool:
        """Check if the query set is valid for the provided table.

        Args:
            element_id: Element key used for error messages.
            table: Table to check for query keys.

        Returns:
            True if ALL query can be resolved against the table, False otherwise.
            Also True if the table is given but is not an AnnData object for compatibility
            with other annotated elements.
        """
        if table is None or not isinstance(table, AnnData):
            return True
        return all(
            query.get_query_keys(table=table, element_id=element_id) is not None
            for query in self.iter_query()
        )


def query(
    field: str | None = None,
    where: Where | None = None,
    agg: tuple[Agg, ...] = (),
    layer_name: str | None = None,
    var_column: str | None = None,
    table_name: str | None = None,
    table_key: str | None = None,
    dtype: str | None = None,
    instance_key: str | tuple[str, str] | None = None,
    **kwargs,
) -> Query:
    """Create a new Query configuration."""
    return Query(
        field=field,
        where=where,
        agg=agg,
        layer_name=layer_name,
        var_column=var_column,
        table_name=table_name,
        table_key=table_key,
        dtype=dtype,
        instance_key=instance_key,
        kwargs=kwargs,
    )


class QueryNormalizer(BaseModel):
    """Normalize column/group-style query configurations.

    Before annotation parsing, ``column`` and ``groups`` contain query sets::

        [Query(Query(...)), Query(Query(...))]

    The remaining input keys are stored in ``base_config``.

    Examples:
        >>> QueryNormalizer(groups="phenotype").groups
        [Query(Query(field="phenotype"))]

        >>> QueryNormalizer(groups={"phenotype": ["CD8", "Treg"]}).groups
        [Query(Query(field="phenotype", value=["CD8", "Treg"])]

        >>> QueryNormalizer(
        ...     groups=[
        ...         "phenotype",
        ...         {"response": None},
        ...         {"immune": True, "phenotype": "CD8"},
        ...     ],
        ... ).groups
        [Query(
            Query(field="phenotype"),
            Query(field="response", value=None),
            [Query(field="immune", value=True), Query(field="phenotype", value="CD8")],
        )]

        >>> n = QueryNormalizer(column="phenotype", table="cell_table")
        >>> n.column
        [Query([Query(field="phenotype")])]
        >>> n.base_config
        {"table": "cell_table"}
    """

    query: Query = Field(default_factory=Query)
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
        #
        base_config = norm.pop("base_config", {})
        #
        if not isinstance(base_config, Mapping):
            return {"query": Query(**norm), "base_config": base_config}
        #
        norm.update(base_config)
        return {"query": Query(**norm), "base_config": norm}

    def __repr__(self) -> str:
        o = f"{self.__class__.__name__}("
        o += f"base_config={self.base_config!r}, "
        o += f"query={self.query!r})"
        return o
