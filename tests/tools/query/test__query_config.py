"""Tests for the user-facing query configuration.

``Query`` wraps a ``Select`` map and carries the provenance the element
resolver depends on; ``QueryNormalizer`` splits a flat request into its query
and its other settings.
"""

import pytest

from sidus.tools.query._composite_constructs import query, select
from sidus.tools.query._constructs import col, where
from sidus.tools.query._expr import Join, Select
from sidus.tools.query._query_config import Query, QueryNormalizer
from sidus.tools.query._types import LogicalOperator


class TestQueryConstruction:
    """Building a query from the shapes users write."""

    def test_empty_query_is_falsy(self):
        """No configuration projects nothing and filters nothing."""
        out = Query()
        assert not out
        assert out.map == Select()
        assert out.fields == ()

    @pytest.mark.parametrize(
        ("config", "projected", "filtered", "grouped"),
        [
            pytest.param({"column": "phenotype"}, (col("phenotype"),), None, (), id="column"),
            pytest.param(
                {"columns": ["a", "b"]},
                (col("a"), col("b")),
                None,
                (),
                id="columns-plural-alias",
            ),
            pytest.param(
                {"groups": {"phenotype": "CD8"}}, (), "phenotype", (), id="groups-filters"
            ),
            pytest.param(
                {"where": {"phenotype": "CD8"}}, (), "phenotype", (), id="where-filters"
            ),
            pytest.param(
                {"column": "score", "groups": {"phenotype": "CD8"}},
                (col("score"),),
                "phenotype",
                (),
                id="column-and-groups-are-independent",
            ),
            pytest.param(
                {"column": "score", "groupby": "phenotype"},
                (col("score"),),
                None,
                ("phenotype",),
                id="groupby",
            ),
            pytest.param(
                {"field": "gene", "table_key": "var", "layer_name": "raw"},
                (col("gene", table_key="var", layer_name="raw"),),
                None,
                (),
                id="leftover-keywords-describe-one-column",
            ),
        ],
    )
    def test_clause_keywords_route_to_map_fields(self, config, projected, filtered, grouped):
        """Each keyword lands in the map clause it names, and only that one.

        The inline form carries addressing keys, not just the field name, which
        is why the projection is compared as whole columns.
        """
        out = Query(**config)

        assert out.map.columns == projected
        assert tuple(column.field for column in out.map.groupby) == grouped
        assert (None if out.map.where is None else out.map.where.column.field) == filtered

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            pytest.param(
                lambda: Query("phenotype"),
                Select(where=where(field="phenotype", value=None)),
                id="a-bare-field-name",
            ),
            pytest.param(
                lambda: Query(select(field="group", value=["A"])),
                select(field="group", value=["A"]),
                id="a-prebuilt-map-positionally",
            ),
            pytest.param(
                lambda: Query(map=select(field="group", value=["A"])),
                select(field="group", value=["A"]),
                id="a-prebuilt-map-by-keyword",
            ),
            pytest.param(
                lambda: Query(where(field="a", value=1)),
                Select(where=where(field="a", value=1)),
                id="a-prebuilt-predicate",
            ),
            pytest.param(
                lambda: Query(Query(column="a")),
                Select(columns=(col("a"),)),
                id="another-query",
            ),
        ],
    )
    def test_a_whole_configuration_may_be_supplied_at_once(self, build, expected):
        """A map, predicate, field name or existing query is taken as the config.

        The positional form exists because callers pass one of these straight
        through; ``map=`` is the same thing spelled as a keyword.
        """
        assert build().map == expected

    def test_where_and_groups_combine_with_and(self):
        """Both spellings of a filter must hold together."""
        out = Query(where={"a": 1}, groups={"b": 2})
        assert out.map.where.operator == LogicalOperator.AND
        assert len(out.map.where.operands) == 2

    def test_the_factory_matches_the_constructor_which_rejects_mixed_input(self):
        """The module-level helper is a thin wrapper over the keyword form.

        Merging a positional configuration with keywords has no obvious
        meaning, and silently preferring one would discard the other.
        """
        assert query(column="phenotype") == Query(column="phenotype")
        with pytest.raises(TypeError, match="not both"):
            Query("phenotype", column="score")


class TestQueryIntrospection:
    """The surface that element resolution depends on."""

    def test_referenced_columns_cover_every_clause(self):
        """Columns reached through a filter or grouping count as referenced.

        ``fields`` is the narrower question -- what is *selected* -- so it names
        only the projection.

        The previous implementation yielded only the projection, so a table
        missing a filtered field was still reported valid.
        """
        out = Query(column="a", groups={"b": 1}, groupby="c")

        assert {column.field for column in out.iter_query()} == {"a", "b", "c"}
        assert len(out) == 3
        assert out.fields == ("a",)

    def test_iter_query_can_filter_by_attribute(self):
        """Only columns carrying an attribute are yielded when asked."""
        out = Query(column=[{"field": "a", "table_name": "t"}, "b"])
        assert [c.field for c in out.iter_query("table_name")] == ["a"]

    def test_as_string_summarizes_referenced_columns(self):
        """The summary names the fields and leaves IR internals out.

        It goes into error messages, so ``kind`` and the other discriminators
        must not leak into something a user reads.
        """
        text = Query(column="phenotype").as_string()
        assert "phenotype" in text
        assert "kind" not in text

    def test_with_columns_rebinds_every_column_without_flattening_the_map(self):
        """Binding a generic query to one element rewrites all its columns.

        The predicate tree keeps its shape, and the copy stays the same
        *source* -- attachment is tracked by the token, and binding a query to
        a resolved element is not a new user-supplied config.
        """
        original = Query(groups={"and": [{"a": 1}, {"b": 2}]})
        out = original.with_columns(dtype="rna")

        assert isinstance(out.map.where, Join)
        assert {column.dtype for column in out.iter_query()} == {"rna"}
        assert out.source_token == original.source_token


class TestQueryIdentity:
    """Provenance separates equal configs from shared ones."""

    def test_provenance_survives_reuse_but_not_re_declaration(self):
        """Two independent configs are two sources, even when identical.

        Passing an existing query through a model, or rebuilding one from it,
        is the same source rather than a new one.
        """
        first, second = Query("phenotype"), Query("phenotype")
        assert first == second
        assert first.source_token != second.source_token
        #
        assert QueryNormalizer(query=first).query.source_token == first.source_token
        assert Query(first).source_token == first.source_token

    def test_queries_are_unhashable_and_only_compare_to_queries(self):
        """Identity is the token, so a query must not be a dict key.

        Comparison defers to the other operand rather than claiming inequality,
        which is what ``NotImplemented`` buys.
        """
        with pytest.raises(TypeError):
            hash(Query("phenotype"))
        assert Query("phenotype").__eq__(5) is NotImplemented


class TestQuerySerialization:
    """A configuration must survive a round-trip."""

    def test_round_trips_through_json_and_exposes_the_map(self):
        """A query reconstructs from its serialized form.

        Serialization is of the map, which is the whole query. Node-type
        preservation inside the map is asserted once, over a wider set of
        trees, in ``test__expr.py``; what is specific here is that the facade
        survives the trip alongside it.
        """
        original = Query(column={"score": {"agg": "mean"}}, groupby="phenotype")
        assert Query.model_validate_json(original.model_dump_json()) == original
        assert Query(column="phenotype").model_dump()["map"]["columns"][0]["field"] == (
            "phenotype"
        )


class TestQueryNormalizer:
    """Splitting a flat request into query and configuration."""

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(
                {"column": "phenotype", "groups": {"a": 1}, "table": "cells"}, id="flat"
            ),
            pytest.param(
                {
                    "column": "phenotype",
                    "groups": {"a": 1},
                    "base_config": {"table": "cells"},
                },
                id="nested-base-config",
            ),
        ],
    )
    def test_splits_query_keys_from_configuration(self, config):
        """Query keys go to the query; everything else is configuration.

        An explicit ``base_config`` merges with sibling keys rather than
        replacing them.

        The previous implementation merged the two halves and stored the union,
        so every query key also appeared in ``base_config``.
        """
        out = QueryNormalizer(**config)

        assert out.query.fields == ("phenotype",)
        assert out.base_config == {"table": "cells"}

    def test_empty_input_and_a_mutable_configuration(self):
        """No input is an empty query and an empty config.

        Callers merge into the configuration after construction, so it must
        stay a plain mutable mapping.
        """
        out = QueryNormalizer()
        assert not out.query
        assert not out.base_config
        #
        out = QueryNormalizer(column="phenotype", base_config={"table": "cells"})
        out.base_config["layer"] = "raw"
        assert out.base_config == {"table": "cells", "layer": "raw"}

    def test_accepts_a_prebuilt_query(self):
        """An existing query is used directly."""
        built = Query(column="phenotype")
        assert QueryNormalizer(query=built, table="cells").query == built

    def test_rejects_a_base_config_or_an_outer_value_that_is_not_a_mapping(self):
        """``base_config`` must be a mapping, and so must the whole input.

        A non-mapping input is passed through untouched rather than crashing
        the validator, so pydantic reports it in its own words.
        """
        with pytest.raises(TypeError, match="must be None or a mapping"):
            QueryNormalizer(column="phenotype", base_config=123)
        with pytest.raises(ValueError, match="valid dictionary"):
            QueryNormalizer.model_validate(123)
