"""User-facing query configuration.

:class:`Query` wraps a :class:`~sidus.tools.query._expr.Select` plan with the
provenance the element-resolution machinery depends on, and accepts the loose
input shapes users write. :class:`QueryNormalizer` splits a flat keyword
configuration into its query part and everything else.

The plan itself is the IR; nothing here evaluates it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, ClassVar, Self
from uuid import UUID, uuid4

from anndata import AnnData
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from sidus.shared._types import ElementType
from sidus.tools.query._expr import Column, Expr, Select
from sidus.tools.query._parse import parse_columns, parse_predicate

#: Keys that describe the query itself rather than the surrounding config.
#: Derived from the column fields rather than hardcoded, so adding a field to
#: :class:`~sidus.tools.query._expr.Column` does not silently leave it behind
#: in ``base_config``.
QUERY_KEYS: tuple[str, ...] = (
    "plan",
    "column",
    "columns",
    "where",
    "groups",
    "groupby",
    "agg",
    "value",
    "operator",
    # pylint: disable-next=not-an-iterable  # pydantic descriptor, is a dict
    *(name for name in Column.model_fields if name != "kind"),
)


def _unwrap(value: Any, part: str) -> Any:
    """Take one part of a query or plan supplied as a sub-configuration.

    Callers pass a whole ``Query`` where a column list or predicate is
    expected -- ``TablesSelector(column=Query(field="gene"))``. The parse layer
    deliberately knows nothing about ``Query``, so unwrapping happens here.
    """
    if isinstance(value, Query):
        return getattr(value.plan, part)
    if isinstance(value, Select):
        return getattr(value, part)
    return value


def _plan_kwargs(data: Any) -> Any:
    """Normalize any accepted query input into ``{"plan": Select(...)}``.

    Shared by the constructor and the pre-validator so the positional and
    keyword forms cannot drift apart.
    """
    if isinstance(data, Query):
        return {"plan": data.plan}
    if isinstance(data, Select):
        return {"plan": data}
    if not isinstance(data, Mapping):
        # A bare field name, predicate, or sequence of them.
        return {"plan": Select(where=parse_predicate(data))}
    #
    config = dict(data)
    if "plan" in config:
        return config
    #
    raw_columns = config.pop("column", None)
    if raw_columns is None:
        raw_columns = config.pop("columns", None)
    columns = parse_columns(_unwrap(raw_columns, "columns"))
    groupby = parse_columns(_unwrap(config.pop("groupby", None), "groupby"))
    where = parse_predicate(_unwrap(config.pop("where", None), "where"))
    groups = parse_predicate(_unwrap(config.pop("groups", None), "where"))
    #
    if where is not None and groups is not None:
        where = where & groups
    elif groups is not None:
        where = groups
    #
    # Whatever is left describes a single column inline.
    if config and not columns:
        columns = parse_columns(config)
    #
    return {"plan": Select(columns=columns, where=where, groupby=groupby)}


def _replace_columns(node: Any, replacements: Mapping[Column, Column]) -> Any:
    """Rebuild ``node`` with every column swapped for its replacement."""
    if isinstance(node, Column):
        return replacements.get(node, node)
    if isinstance(node, tuple):
        return tuple(_replace_columns(item, replacements) for item in node)
    if not isinstance(node, Expr):
        return node
    #
    updates = {}
    for name in type(node).model_fields:
        value = getattr(node, name, None)
        rebuilt = _replace_columns(value, replacements)
        if rebuilt is not value:
            updates[name] = rebuilt
    return node.model_copy(update=updates) if updates else node


class Query(BaseModel):
    """One immutable, normalized table query.

    Wraps a :class:`~sidus.tools.query._expr.Select` plan. Two queries with
    equal plans compare equal but keep distinct ``source_token`` values, so the
    resolver can tell "the same config reused" from "two configs that happen to
    match".

    Examples:
        >>> Query(column="phenotype", groups={"response": ["CR", "PR"]}).fields
        ('phenotype',)
        >>> Query("phenotype").plan.where.is_noop()
        True
    """

    MIXED_INPUT_ERROR: ClassVar[str] = (
        "Query accepts either one positional configuration or keyword arguments, not both."
    )

    plan: Select = Field(default_factory=Select)

    _source_token: UUID = PrivateAttr(default_factory=uuid4)

    __hash__ = None

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    def __init__(self, config: Any = None, /, **kwargs: Any) -> None:
        """Build from one positional configuration or from keywords.

        The positional form exists because callers pass an existing query,
        plan, predicate, or field name straight through -- ``Query(existing)``.
        """
        if config is None:
            super().__init__(**kwargs)
            return
        if kwargs:
            raise TypeError(self.MIXED_INPUT_ERROR)
        #
        super().__init__(**_plan_kwargs(config))
        if isinstance(config, Query):
            self._source_token = config.source_token

    @model_validator(mode="before")
    @classmethod
    def _build_plan(cls, data: Any) -> Any:
        """Accept a plan, another query, a loose config, or a bare predicate."""
        return _plan_kwargs(data)

    @model_validator(mode="wrap")
    @classmethod
    def _retain_source_token(cls, data: Any, handler: Any) -> Self:
        """Carry provenance through revalidation of an existing query."""
        query_config: Self = handler(data)
        if isinstance(data, cls):
            # pylint: disable=protected-access
            query_config._source_token = data.source_token
        return query_config

    def __eq__(self, other: object) -> bool:
        """Compare plans, ignoring provenance.

        Two independently supplied configs are equal when they say the same
        thing, but remain distinct *sources*. Pydantic's generated ``__eq__``
        compares private attributes too, which would make every query unequal
        to every other.
        """
        if not isinstance(other, Query):
            return NotImplemented
        return self.plan == other.plan

    def __len__(self) -> int:
        """Return the number of columns this query references."""
        return len(tuple(self.iter_query()))

    def __bool__(self) -> bool:
        """Whether this query constrains or projects anything."""
        return bool(self.plan.columns or self.plan.where or self.plan.groupby)

    @property
    def source_token(self) -> UUID:
        """The private identity of the user-supplied query source."""
        return self._source_token

    @property
    def fields(self) -> tuple[str, ...]:
        """Field names of the projected columns, in order."""
        return tuple(
            field
            for column in self.plan.columns
            for field in (getattr(column, "field", None),)
            if field
        )

    def iter_query(self, attr: str | None = None) -> Iterator[Column]:
        """Yield every column this query references.

        Args:
            attr: When given, yield only columns carrying that attribute.

        Note:
            This covers columns reached through predicates and grouping as well
            as the projection. The previous implementation yielded only the
            projection, so a table was reported valid even when a filter
            referenced a field it did not have.
        """
        for column in self.plan.iter_columns():
            if attr is None or getattr(column, attr, None) is not None:
                yield column

    def with_columns(self, **changes: Any) -> Query:
        """Return a copy with ``changes`` applied to every column.

        Used to bind an otherwise generic query to one resolved element, as in
        ``query.with_columns(table_name="sample_a_cells")``.
        """
        replacements = {
            column: column.model_copy(update=changes) for column in self.plan.iter_columns()
        }
        return Query(plan=_replace_columns(self.plan, replacements))

    def as_string(self) -> str:
        """Return a compact human-readable form, for error messages."""
        return ", ".join(
            str(column.model_dump(exclude_none=True, exclude={"kind"}))
            for column in self.iter_query()
            if column.field
        )

    def is_table_valid(self, element_id: str | None, table: ElementType | None) -> bool:
        """Whether every column resolves against ``table``.

        Returns ``True`` for a non-AnnData element, which carries no columns to
        resolve against, so other annotated element types stay compatible.
        """
        if table is None or not isinstance(table, AnnData):
            return True
        return all(
            column.get_query_keys(table=table, element_id=element_id) is not None
            for column in self.iter_query()
        )


def query(**kwargs: Any) -> Query:
    """Create a query from a flat keyword configuration."""
    return Query(**kwargs)


class QueryNormalizer(BaseModel):
    """Splits a flat configuration into its query and its other settings.

    Element requests carry query keys and element-addressing keys in one flat
    mapping. This separates them without losing either, so ``base_config`` can
    be merged across precedence levels while the query stays intact.

    Examples:
        >>> QueryNormalizer(column="phenotype", table="cells").base_config
        {'table': 'cells'}
        >>> QueryNormalizer(column="phenotype", table="cells").query.fields
        ('phenotype',)
    """

    OUTER_TYPE_ERROR: ClassVar[str] = (
        "'base_config' must be None or a mapping of configuration keys; got %s."
    )

    query: Query = Field(default_factory=Query)
    base_config: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _split_config(cls, data: Any) -> Any:
        """Partition query keys from the surrounding configuration."""
        if isinstance(data, QueryNormalizer) or not isinstance(data, Mapping):
            return data
        #
        config = dict(data)
        nested = config.pop("base_config", None) or {}
        if not isinstance(nested, Mapping):
            raise TypeError(cls.OUTER_TYPE_ERROR % type(nested).__name__)
        config.update(nested)
        #
        if "query" in config:
            return {"query": config.pop("query"), "base_config": config}
        #
        query_config = {key: config.pop(key) for key in list(config) if key in QUERY_KEYS}
        return {"query": Query(**query_config), "base_config": config}

    def __repr__(self) -> str:
        """Return a representation naming both halves."""
        return f"{type(self).__name__}(base_config={self.base_config!r}, query={self.query!r})"
