"""Tests for the user-facing query configuration.

``Query`` wraps a ``Select`` map and carries the provenance the element
resolver depends on; ``QueryNormalizer`` splits a flat request into its query
and its other settings.
"""

import numpy as np
import pytest
from anndata import AnnData

from sidus.tools.query._expr import Join, Select, col, select, where
from sidus.tools.query._query_config import Query, QueryNormalizer, query
from sidus.tools.query._types import LogicalOperator


class TestQueryConstruction:
    """Building a query from the shapes users write."""

    def test_empty_query_is_falsy(self):
        """No configuration projects nothing and filters nothing."""
        out = Query()
        assert not out
        assert out.map == Select()
        assert out.fields == ()

    def test_field_name_names_a_column(self):
        """A bare string is an unconstrained predicate on that field."""
        out = Query("phenotype")
        assert out.map.where.column == col("phenotype")
        assert out.map.where.is_noop() is True

    @pytest.mark.parametrize(
        ("config", "projected", "filtered", "grouped"),
        [
            pytest.param({"column": "phenotype"}, ("phenotype",), None, (), id="column"),
            pytest.param(
                {"columns": ["a", "b"]}, ("a", "b"), None, (), id="columns-plural-alias"
            ),
            pytest.param(
                {"groups": {"phenotype": "CD8"}}, (), "phenotype", (), id="groups-filters"
            ),
            pytest.param(
                {"where": {"phenotype": "CD8"}}, (), "phenotype", (), id="where-filters"
            ),
            pytest.param(
                {"column": "score", "groups": {"phenotype": "CD8"}},
                ("score",),
                "phenotype",
                (),
                id="column-and-groups-are-independent",
            ),
            pytest.param(
                {"column": "score", "groupby": "phenotype"},
                ("score",),
                None,
                ("phenotype",),
                id="groupby",
            ),
            pytest.param(
                {"field": "gene", "table_key": "var"},
                ("gene",),
                None,
                (),
                id="leftover-keywords-describe-one-column",
            ),
        ],
    )
    def test_clause_keywords_route_to_map_fields(self, config, projected, filtered, grouped):
        """Each keyword lands in the map clause it names, and only that one."""
        out = Query(**config)

        assert out.fields == projected
        assert tuple(column.field for column in out.map.groupby) == grouped
        assert (None if out.map.where is None else out.map.where.column.field) == filtered

    def test_where_and_groups_combine_with_and(self):
        """Both spellings of a filter must hold together."""
        out = Query(where={"a": 1}, groups={"b": 2})
        assert out.map.where.operator == LogicalOperator.AND
        assert len(out.map.where.operands) == 2

    def test_leftover_keywords_configure_the_column(self):
        """The inline form carries addressing keys, not just the field name."""
        (column,) = Query(field="gene", table_key="var", layer_name="raw").map.columns
        assert (column.table_key, column.layer_name) == ("var", "raw")

    def test_accepts_a_prebuilt_map(self):
        """A Select can be supplied directly."""
        built = select(field="group", value=["A"])
        assert Query(map=built).map == built
        assert Query(built).map == built

    def test_accepts_a_prebuilt_predicate(self):
        """A built predicate becomes the filter."""
        predicate = where(field="a", value=1)
        assert Query(predicate).map.where == predicate

    def test_query_factory_matches_the_constructor(self):
        """The module-level helper is a thin wrapper."""
        assert query(column="phenotype") == Query(column="phenotype")


class TestQueryIntrospection:
    """The surface element resolution depends on."""

    def test_len_counts_referenced_columns(self):
        """Length is how many columns the query touches."""
        assert len(Query(column="a")) == 1
        assert len(Query(column="a", groups={"b": 1})) == 2

    def test_iter_query_covers_predicates_and_grouping(self):
        """Columns reached through a filter count as referenced.

        The previous implementation yielded only the projection, so a table
        missing a filtered field was still reported valid.
        """
        out = Query(column="a", groups={"b": 1}, groupby="c")
        assert {column.field for column in out.iter_query()} == {"a", "b", "c"}

    def test_iter_query_can_filter_by_attribute(self):
        """Only columns carrying an attribute are yielded when asked."""
        out = Query(column=[{"field": "a", "table_name": "t"}, "b"])
        assert [c.field for c in out.iter_query("table_name")] == ["a"]

    def test_fields_are_the_projected_columns_only(self):
        """``fields`` describes what is selected, not what is filtered."""
        out = Query(column="a", groups={"b": 1})
        assert out.fields == ("a",)

    def test_as_string_summarizes_referenced_columns(self):
        """The summary is for error messages, so it names the fields."""
        text = Query(column="phenotype").as_string()
        assert "phenotype" in text
        assert "kind" not in text

    def test_with_columns_rebinds_every_column(self):
        """Binding a generic query to one element rewrites all its columns."""
        out = Query(column="a", groups={"b": 1}).with_columns(table_name="cells")
        assert {column.table_name for column in out.iter_query()} == {"cells"}

    def test_with_columns_preserves_map_structure(self):
        """Rebinding must not flatten the predicate tree."""
        out = Query(groups={"and": [{"a": 1}, {"b": 2}]}).with_columns(dtype="rna")
        assert isinstance(out.map.where, Join)
        assert {column.dtype for column in out.iter_query()} == {"rna"}


class TestQueryIdentity:
    """Provenance separates equal configs from shared ones."""

    def test_equal_queries_keep_distinct_tokens(self):
        """Two independent configs are two sources, even when identical."""
        first, second = Query("phenotype"), Query("phenotype")
        assert first == second
        assert first.source_token != second.source_token

    def test_revalidation_preserves_the_token(self):
        """Passing a query through a model must not re-source it."""
        original = Query("phenotype")
        copied = QueryNormalizer(query=original).query
        assert copied.source_token == original.source_token

    def test_reconstruction_preserves_the_token(self):
        """``Query(existing)`` is the same source, not a new one."""
        original = Query("phenotype")
        assert Query(original).source_token == original.source_token

    def test_queries_are_unhashable(self):
        """Identity is the token, so a query must not be a dict key."""
        with pytest.raises(TypeError):
            hash(Query("phenotype"))


class TestQueryTableValidation:
    """Resolving a query against a concrete table."""

    @pytest.fixture
    def table(self) -> AnnData:
        """A minimal table with one obs column."""
        out = AnnData(np.zeros((2, 1)))
        out.obs["phenotype"] = ["A", "B"]
        return out

    def test_table_is_valid_when_every_column_resolves(self, table):
        """All referenced columns must be present."""
        assert Query(column="phenotype").is_table_valid("test", table) is True

    def test_table_is_invalid_when_a_column_is_missing(self, table):
        """A missing column invalidates the table."""
        assert Query(column="absent").is_table_valid("test", table) is False

    def test_filtered_field_participates_in_validation(self, table):
        """A filter on a missing field invalidates the table too."""
        out = Query(column="phenotype", groups={"absent": 1})
        assert out.is_table_valid("test", table) is False

    def test_non_anndata_elements_are_always_valid(self):
        """Other annotated element types carry no columns to resolve."""
        assert Query(column="phenotype").is_table_valid("test", None) is True


class TestQuerySerialization:
    """A configuration must survive a round-trip."""

    def test_round_trips_through_json(self):
        """A query reconstructs from its serialized form.

        Node-type preservation inside the map is asserted once, over a wider
        set of trees, in ``test__boundaries.py``; what is specific here is that
        the facade survives the trip alongside it.
        """
        original = Query(column={"score": {"agg": "mean"}}, groupby="phenotype")
        assert Query.model_validate_json(original.model_dump_json()) == original

    def test_model_dump_exposes_the_map(self):
        """Serialization is of the map, which is the whole query."""
        dumped = Query(column="phenotype").model_dump()
        assert dumped["map"]["columns"][0]["field"] == "phenotype"


class TestQueryNormalizer:
    """Splitting a flat request into query and configuration."""

    def test_empty_normalizer(self):
        """No input is an empty query and an empty config."""
        out = QueryNormalizer()
        assert not out.query
        assert not out.base_config

    def test_splits_query_keys_from_configuration(self):
        """Query keys go to the query; everything else is configuration."""
        out = QueryNormalizer(column="phenotype", table="cells")
        assert out.query.fields == ("phenotype",)
        assert out.base_config == {"table": "cells"}

    def test_nested_base_config_is_merged(self):
        """An explicit ``base_config`` merges with sibling keys."""
        out = QueryNormalizer(column="phenotype", base_config={"table": "cells"})
        assert out.query.fields == ("phenotype",)
        assert out.base_config == {"table": "cells"}

    def test_base_config_excludes_query_keys(self):
        """Query keys must not leak into the configuration half.

        The previous implementation merged the two and stored the union, so
        every query key also appeared in ``base_config``.
        """
        out = QueryNormalizer(column="phenotype", groups={"a": 1}, table="cells")
        assert "column" not in out.base_config
        assert "groups" not in out.base_config

    def test_base_config_stays_mutable(self):
        """Callers merge into the configuration after construction."""
        out = QueryNormalizer(column="phenotype", base_config={"table": "cells"})
        out.base_config["layer"] = "raw"
        assert out.base_config == {"table": "cells", "layer": "raw"}

    def test_accepts_a_prebuilt_query(self):
        """An existing query is used directly."""
        built = Query(column="phenotype")
        assert QueryNormalizer(query=built, table="cells").query == built

    def test_rejects_a_non_mapping_base_config(self):
        """``base_config`` must be a mapping of settings."""
        with pytest.raises(TypeError, match="must be None or a mapping"):
            QueryNormalizer(column="phenotype", base_config=123)

    def test_rejects_an_invalid_outer_type(self):
        """Validation of a non-mapping fails with pydantic's message."""
        with pytest.raises(ValueError, match="valid dictionary"):
            QueryNormalizer.model_validate(123)

    def test_repr_names_both_halves(self):
        """The representation is used in request debugging output."""
        text = repr(QueryNormalizer(column="phenotype", table="cells"))
        assert "base_config=" in text
        assert "query=" in text
