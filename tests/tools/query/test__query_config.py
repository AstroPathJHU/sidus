"""Tests for the user-facing query configuration.

``Query`` wraps a ``Select`` plan and carries the provenance the element
resolver depends on; ``QueryNormalizer`` splits a flat request into its query
and its other settings.
"""

import numpy as np
import pytest
from anndata import AnnData
from anndata.acc import A

from sidus.tools.query._expr import Agg, Join, Select, Where, col, select, where
from sidus.tools.query._query_config import Query, QueryNormalizer, query
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator


class TestQueryConstruction:
    """Building a query from the shapes users write."""

    def test_empty_query_is_falsy(self):
        """No configuration projects nothing and filters nothing."""
        out = Query()
        assert not out
        assert out.plan == Select()
        assert out.fields == ()

    def test_field_name_names_a_column(self):
        """A bare string is an unconstrained predicate on that field."""
        out = Query("phenotype")
        assert out.plan.where.column == col("phenotype")
        assert out.plan.where.is_noop() is True

    def test_column_keyword_builds_a_projection(self):
        """``column=`` is the projection list."""
        out = Query(column="phenotype")
        assert out.plan.columns == (col("phenotype"),)
        assert out.fields == ("phenotype",)

    def test_groups_keyword_builds_a_filter(self):
        """``groups=`` is a predicate, not a projection."""
        out = Query(groups={"phenotype": ["CD8", "Treg"]})
        assert out.plan.columns == ()
        assert out.plan.where.operator == Operator.IN

    def test_column_and_groups_are_independent(self):
        """Projecting one field while filtering on another is the common case."""
        out = Query(column="score", groups={"phenotype": "CD8"})
        assert out.fields == ("score",)
        assert out.plan.where.column == col("phenotype")

    def test_where_and_groups_combine_with_and(self):
        """Both spellings of a filter must hold together."""
        out = Query(where={"a": 1}, groups={"b": 2})
        assert out.plan.where.operator == LogicalOperator.AND
        assert len(out.plan.where.operands) == 2

    def test_inline_column_keywords(self):
        """Leftover column keywords describe a single projected column."""
        out = Query(field="gene", table_key="var", layer_name="raw")
        (column,) = out.plan.columns
        assert (column.field, column.table_key, column.layer_name) == (
            "gene",
            "var",
            "raw",
        )

    def test_accepts_a_prebuilt_plan(self):
        """A Select can be supplied directly."""
        plan = select(field="group", value=["A"])
        assert Query(plan=plan).plan == plan
        assert Query(plan).plan == plan

    def test_accepts_a_prebuilt_predicate(self):
        """A built predicate becomes the filter."""
        predicate = where(field="a", value=1)
        assert Query(predicate).plan.where == predicate

    def test_groupby_keyword(self):
        """``groupby=`` names grouping columns."""
        out = Query(column="score", groupby="phenotype")
        assert out.plan.groupby == (col("phenotype"),)

    def test_agg_in_a_column_config_projects_a_reduction(self):
        """An aggregation is a projection item."""
        out = Query(column={"score": {"agg": "mean"}})
        (projection,) = out.plan.columns
        assert isinstance(projection, Agg)
        assert projection.operator == AggregateOperator.MEAN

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

    def test_with_columns_preserves_plan_structure(self):
        """Rebinding must not flatten the predicate tree."""
        out = Query(groups={"and": [{"a": 1}, {"b": 2}]}).with_columns(dtype="rna")
        assert isinstance(out.plan.where, Join)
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

    def test_resolves_a_present_field(self, table):
        """A column that exists resolves to its storage location."""
        (column,) = Query(column="phenotype").plan.columns
        assert column.get_query_keys(table, "test") == A.obs
        assert column.get_query_keys(table) == A.obs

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

    @pytest.mark.parametrize(
        "config",
        [
            {"column": "phenotype"},
            {"groups": {"phenotype": ["CD8", "Treg"]}},
            {"column": "score", "groups": {"and": [{"a": 1}, {"b": 2}]}},
            {"column": {"score": {"agg": "mean"}}, "groupby": "phenotype"},
        ],
    )
    def test_round_trips_through_json(self, config):
        """The plan reconstructs with its concrete node types intact."""
        original = Query(**config)
        assert Query.model_validate_json(original.model_dump_json()) == original

    def test_model_dump_exposes_the_plan(self):
        """Serialization is of the plan, which is the whole query."""
        dumped = Query(column="phenotype").model_dump()
        assert dumped["plan"]["columns"][0]["field"] == "phenotype"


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


class TestQueryComposition:
    """Configurations compose into IR that the rest of the package accepts."""

    def test_query_plan_is_an_ordinary_select(self):
        """Nothing about the facade changes the plan's type."""
        assert isinstance(Query(column="a", groups={"b": 1}).plan, Select)

    def test_predicates_remain_composable(self):
        """A configured filter combines with a built one."""
        combined = Query(groups={"a": 1}).plan.where & where(field="b", value=2)
        assert isinstance(combined, Join)

    def test_configured_filter_matches_the_equivalent_factory(self):
        """The config DSL and the typed factories agree."""
        assert Query(groups={"a": 1}).plan.where == Where(column=col("a"), value=1)
