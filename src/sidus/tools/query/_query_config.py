"""User-facing query configuration.

:class:`Query` wraps a :class:`~sidus.tools.query._expr.Select` map with the
provenance the element-resolution machinery depends on, and accepts the loose
input shapes users write. :class:`QueryNormalizer` splits a flat keyword
configuration into its query part and everything else.

The map itself is the IR; nothing here evaluates it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, ClassVar, Self
from uuid import UUID, uuid4

from anndata import AnnData
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from sidus.shared._types import ElementType
from sidus.tools.query._expr import CONFIG_KEYS, Column, Expr, Select
from sidus.tools.query.backends._anndata import get_query_keys

#: Keys that describe the query itself rather than the surrounding config.
#: Derived from what the map accepts rather than hardcoded, so adding a field
#: to :class:`~sidus.tools.query._expr.Column` -- or a clause to
#: :class:`~sidus.tools.query._expr.Select` -- cannot silently leave it behind
#: in ``base_config``. ``map`` is this class's own spelling, not the map's.
QUERY_KEYS: tuple[str, ...] = ("map", *Select.CLAUSE_KEYS, *sorted(CONFIG_KEYS))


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

    Wraps a :class:`~sidus.tools.query._expr.Select` map. Two queries with
    equal maps compare equal but keep distinct ``source_token`` values, so the
    resolver can tell "the same config reused" from "two configs that happen to
    match".

    Examples:
        >>> Query(column="phenotype", groups={"response": ["CR", "PR"]}).fields
        ('phenotype',)
        >>> Query("phenotype").map.where.is_noop()
        True
    """

    MIXED_INPUT_ERROR: ClassVar[str] = (
        "Query accepts either one positional configuration or keyword arguments, not both."
    )

    map: Select = Field(default_factory=Select)

    _source_token: UUID = PrivateAttr(default_factory=uuid4)

    __hash__ = None

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    def __init__(self, config: Any = None, /, **kwargs: Any) -> None:
        """Build from one positional configuration or from keywords.

        The positional form exists because callers pass an existing query,
        map, predicate, or field name straight through -- ``Query(existing)``.
        """
        if config is None:
            super().__init__(**kwargs)
            return
        if kwargs:
            raise TypeError(self.MIXED_INPUT_ERROR)
        #
        super().__init__(**self._build_map(config))
        if isinstance(config, Query):
            self._source_token = config.source_token

    @model_validator(mode="before")
    @classmethod
    def _build_map(cls, data: Any) -> Any:
        """Accept a map, another query, a loose config, or a bare predicate.

        Called by the constructor as well, so the positional and keyword forms
        cannot drift apart. Any clause may itself be given as a whole query --
        ``column=Query(field="gene")`` -- and narrowing those is the only part
        of the grammar the map cannot read for itself, the IR knowing nothing
        about this class.
        """
        if isinstance(data, Query):
            return {"map": data.map}
        if not isinstance(data, Mapping):
            return {"map": Select.parse(data)}
        #
        config = {
            key: value.map if isinstance(value, Query) else value
            for key, value in data.items()
        }
        return config if "map" in config else {"map": Select.parse(config)}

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
        """Compare maps, ignoring provenance.

        Two independently supplied configs are equal when they say the same
        thing, but remain distinct *sources*. Pydantic's generated ``__eq__``
        compares private attributes too, which would make every query unequal
        to every other.
        """
        if not isinstance(other, Query):
            return NotImplemented
        return self.map == other.map

    def __len__(self) -> int:
        """Return the number of columns this query references."""
        return len(tuple(self.iter_query()))

    def __bool__(self) -> bool:
        """Whether this query constrains or projects anything."""
        return bool(self.map.columns or self.map.where or self.map.groupby)

    @property
    def source_token(self) -> UUID:
        """The private identity of the user-supplied query source."""
        return self._source_token

    @property
    def fields(self) -> tuple[str, ...]:
        """Field names of the projected columns, in order."""
        return tuple(
            field
            for column in self.map.columns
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
        for column in self.map.iter_columns():
            if attr is None or getattr(column, attr, None) is not None:
                yield column

    def with_columns(self, **changes: Any) -> Query:
        """Return a copy with ``changes`` applied to every column.

        Used to bind an otherwise generic query to one resolved element, as in
        ``query.with_columns(table_name="sample_a_cells")``.
        """
        replacements = {
            column: column.model_copy(update=changes) for column in self.map.iter_columns()
        }
        return Query(map=_replace_columns(self.map, replacements))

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
            get_query_keys(column, table=table, element_id=element_id) is not None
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
