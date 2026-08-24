"""Tests for the user-facing query configuration.

``Query`` wraps a ``Select`` map and carries the provenance the element
resolver depends on; ``QueryNormalizer`` splits a flat request into its query
and its other settings.
"""

import numpy as np
import pytest
from anndata import AnnData

from sidus.tools.query._expr import Alias, Column, Join, Logical, Select, Where
from sidus.tools.query._query import Query, QueryNormalizer
from sidus.tools.query._types import JoinType, _SelectClauseT
from sidus.tools.query.dsl import col, query, select
from sidus.tools.query.dsl import where as dsl_where


class TestQueryConstruction:
    """Building a query from the shapes users write."""

    def test_empty_query_is_falsy(self):
        """No configuration projects nothing and filters nothing."""
        out = Query()
        assert not out
        assert out.map == Select()
        assert not out.fields

    @pytest.mark.parametrize(
        ("config", "projected", "filtered", "grouped"),
        [
            ({"column": "phenotype"}, (("phenotype", {}),), None, ()),
            ({"column": ["a", "b"]}, (("a", {}), ("b", {})), None, ()),
            ({"where": {"phenotype": "CD8"}}, (), "phenotype", ()),
            (
                {"column": "score", "where": {"phenotype": "CD8"}},
                (("score", {}),),
                "phenotype",
                (),
            ),
            (
                {"column": "score", "groupby": "phenotype"},
                (("score", {}),),
                None,
                ("phenotype",),
            ),
            (
                {"field": "gene", "table_key": "var", "layer_name": "raw"},
                (("gene", {"table_key": "var", "layer_name": "raw"}),),
                None,
                (),
            ),
        ],
        ids=[
            "column",
            "multiple-aliases",
            "where-filters",
            "column-and-where-are-independent",
            "groupby",
            "leftover-keywords-describe-one-column",
        ],
    )
    def test_clause_keywords_route_to_map_fields(self, config, projected, filtered, grouped):
        """Each keyword lands in the map clause it names, and only that one."""
        out = Query(**config)
        expected_columns = tuple(col(field, **kwargs) for field, kwargs in projected)

        assert out.map.column == expected_columns
        assert tuple(column.field for column in out.map.groupby) == grouped
        assert (None if out.map.where is None else out.map.where.column.field) == filtered

    def test_a_bare_field_name_is_accepted(self):
        """A bare field name is accepted as a column."""
        q = Query("phenotype")
        assert q.map == Select(column=col(field="phenotype"))

    def test_a_prebuilt_map_positionally_is_accepted(self):
        """A prebuilt map is accepted as a column."""
        q = Query(select(field="group", value=["A"]))
        assert q.map == select(field="group", value=["A"])

    def test_a_prebuilt_map_by_keyword_is_accepted(self):
        """A prebuilt map is accepted as a column."""
        q = Query(root=select(field="group", value=["A"]))
        assert q.map == select(field="group", value=["A"])

    def test_a_prebuilt_where_is_accepted(self):
        """A prebuilt where is accepted as a where clause."""
        q = Query(where=dsl_where(field="a", value=1))
        assert q.map == Select(where=dsl_where(field="a", value=1))

    def test_another_query_is_accepted(self):
        """Another query is accepted as a column."""
        q = Query(Query(column="a"))
        assert q.map == Select(column=(col("a"),))

    def test_a_positional_root_mixed_with_other_keys_is_rejected(self):
        """A ``root`` key sharing one config with other keys cannot be split.

        ``root`` names a whole prebuilt plan, so any other key given
        alongside it in the same mapping has nothing left to configure.
        """
        with pytest.raises(TypeError, match="not both"):
            Query({"root": Select(column=(col("a"),)), "column": "b"})

    def test_the_factory_matches_the_constructor(self):
        """The module-level helper is a thin wrapper over the keyword form."""
        assert query(column="phenotype") == Query(column="phenotype")

    def test_how_alone_builds_a_policy_only_join(self):
        """``how=`` builds a join with no keys yet, ready for the resolver to bind."""
        out = Query(how="left")
        assert out.join.how is JoinType.LEFT
        assert (out.join.left, out.join.right) == (None, None)

    def test_an_explicit_join_mapping_is_accepted(self):
        """Raw join grammar builds an unbound join until a table is pinned."""
        raw_join = {
            "left": {"field": "alternative"},
            "right": {"field": "cell_id", "region_key": "regions"},
            "how": "left",
        }
        assert Query(join=raw_join).join.is_bound is False

    def test_how_combined_with_root_is_rejected(self):
        """A ``root`` key sharing one config with ``how`` cannot be split.

        Mirrors the existing rule for ``root`` combined with any other key.
        """
        with pytest.raises(TypeError, match="not both"):
            Query({"root": Select(), "how": "left"})

    def test_a_query_with_only_a_join_is_truthy(self):
        """A policy-only join alone makes the query truthy, so it reaches the resolver."""
        assert bool(Query(how="left"))


class TestQueryIntrospection:
    """The surface that element resolution depends on."""

    def test_referenced_columns_cover_every_clause(self):
        """Columns reached through a filter or grouping count as referenced.

        ``fields`` is the narrower question -- what is *selected* -- so it names
        only the projection.
        """
        out = Query(column="a", where={"b": 1}, groupby="c")

        assert {column.field for column in out.walk_query(expr_type=Column)} == {"a", "b", "c"}
        assert len(out) == 3
        assert out.fields == ("a",)

    def test_fields_yields_columns_labels_yields_the_alias_name_for_aliased_projections(self):
        """The Query surface names outputs the way projection does: alias > field."""
        q = Query(column=[Column(field="gene").alias("g"), Column(field="other")])
        assert q.fields == ("gene", "other")
        assert q.labels == ("g", "other")

    @pytest.mark.parametrize(
        ("where", "expected"),
        [
            ({"and": [{"a": 1}, {"b": 2}]}, ("a", "b")),
            ({"field": "score", "agg": "all", "value": 1}, ("score",)),
        ],
        ids=["flattens-logical-nodes-in-order", "digs-through-a-reduction"],
    )
    def test_get_labels_over_where_flattens_logical_nodes_and_digs_through_reductions(
        self, where, expected
    ):
        """A where clause reads its labels across logical nodes and reductions, in order."""
        assert Query(where=where).get_labels("where") == expected

    def test_get_labels_over_an_aliased_where_column_uses_the_alias(self):
        """An aliased predicate column labels by the alias, not the field beneath it."""
        predicate = Where(column=Alias(expression=Column(field="score"), label="s"), value=1)
        assert Query(where=predicate).get_labels("where") == ("s",)

    def test_get_labels_over_where_ignores_the_comparisons_right_side(self):
        """The right side of a comparison never contributes a label."""
        predicate = Where(column=Column(field="a"), value=Column(field="b"), operator="gt")
        assert Query(where=predicate).get_labels("where") == ("a",)

    def test_labels_over_a_bare_reduction_surfaces_its_inner_column(self):
        """An unaliased reduction now labels by the column it reduces, matching the frame."""
        assert Query(column={"score": {"agg": "mean"}}).labels == ("score",)

    def test_get_labels_over_groupby_reads_through_the_same_method(self):
        """Groupby entries resolve through the shared label rule too."""
        assert Query(groupby="g").get_labels("groupby") == ("g",)

    def test_walk_query_can_filter_by_attribute(self):
        """Only columns carrying an attribute are yielded when asked."""
        out = Query(column=[{"field": "a", "table_name": "t"}, "b"])
        assert [c.field for c in out.walk_query(expr_type=Column, attr="table_name")] == ["a"]

    def test_walk_query_over_an_absent_where_clause_is_empty(self):
        """Asking for the where clause of an unfiltered query yields no walks or labels."""
        assert not list(Query(column="a").walk_query(_SelectClauseT.WHERE))
        assert not Query(column="a").get_labels("where")

    def test_walk_query_covers_data_clauses_by_default_and_the_join_only_when_named(self):
        """The join's key Columns are alignment metadata, walked only on request."""
        raw_join = {
            "left": {"field": "alternative"},
            "right": {"field": "cell_id", "table_name": "t"},
            "how": "left",
        }
        out = Query(column="a", join=raw_join)

        assert {c.field for c in out.walk_query(expr_type=Column)} == {"a"}
        assert len(out) == 1
        pairs = [(c.field, c.table_name) for c in out.walk_query("join", expr_type=Column)]
        assert pairs == [("alternative", None), ("cell_id", "t")]

    def test_as_string_summarizes_referenced_columns(self):
        """The summary names the fields and leaves IR internals out."""
        text = Query(column="phenotype").as_string()
        assert "phenotype" in text
        assert "kind" not in text

    def test_with_columns_rebinds_every_column_without_flattening_the_map(self):
        """Binding a generic query to one element rewrites all its columns, same source."""
        original = Query(where={"and": [{"a": 1}, {"b": 2}]})
        out = original.with_columns(dtype="rna")

        assert isinstance(out.map.where, Logical)
        assert {column.dtype for column in out.walk_query(expr_type=Column)} == {"rna"}
        assert out.source_token == original.source_token

    def test_a_built_select_contributes_the_clause_it_is_read_as(self):
        """A built plan nested in a clause hands over that clause's field."""
        plan = Select(
            column=(col("a"), col("b")),
            where=dsl_where(field="w", value=1),
            groupby=(col("g"),),
        )
        assert Query(plan).map == plan
        assert Query(column=plan).map.column == plan.column
        assert Query(where=plan).map.where == plan.where
        assert Query(groupby=plan).map.groupby == plan.groupby


class TestQueryIdentity:
    """Provenance separates equal configs from shared ones."""

    def test_provenance_survives_reuse_but_not_re_declaration(self):
        """Two independent configs are two sources, even when identical."""
        first, second = Query("phenotype"), Query("phenotype")
        assert first == second
        assert first.source_token != second.source_token
        #
        assert QueryNormalizer(query=first).query.source_token == first.source_token
        assert Query(first).source_token == first.source_token

    def test_with_join_keeps_source_token(self):
        """Binding a join to a query keeps its identity, like ``with_columns``."""
        original = Query(column="a")
        out = original.with_join(Join(how=JoinType.LEFT))
        assert out.join == Join(how=JoinType.LEFT)
        assert out.source_token == original.source_token


class TestQuerySerialization:
    """A configuration must survive a round-trip."""

    def test_round_trips_through_json_and_exposes_the_map(self):
        """A query reconstructs from its serialized form.

        Node-type preservation is ``test__expr``'s job.
        """
        original = Query(column={"score": {"agg": "mean"}}, groupby="phenotype")
        assert Query.model_validate_json(original.model_dump_json()) == original
        exp = "phenotype"
        assert Query(column="phenotype").model_dump()["root"]["column"][0]["field"] == exp

    def test_expression_operands_round_trip(self):
        """A query whose where-value is a node rebuilds with the same concrete node."""
        right = Column(field="b")
        original = Query(where=Where(field="left", value=right, operator="gt"))
        for rebuilt in (
            Query.model_validate(original.model_dump()),
            Query.model_validate_json(original.model_dump_json()),
        ):
            assert rebuilt == original
            assert type(rebuilt.map.where.value) is type(right)

    def test_a_bound_join_round_trips(self):
        """A query whose join is fully bound survives a JSON round trip."""
        bound_join = Join(
            left=Column(field="cell_id"),
            right=Column(field="cell_id", table_name="t"),
            how="left",
        )
        original = Query(column="a", join=bound_join)
        assert Query.model_validate_json(original.model_dump_json()) == original


class TestDataFromQuery:
    """The behavior ``data_from_query`` and ``execute`` add over the engine."""

    def test_column_added_to_an_existing_where_is_filtered_by_it(self, mock_adata: AnnData):
        """A column added through ``data_from_query`` is filtered by the query's where."""
        out = Query(where={"group": "A"}).data_from_query(mock_adata, column="score")
        np.testing.assert_array_equal(np.asarray(out), [1, 3])

    def test_a_supplied_mask_narrows_the_selection(self, mock_adata: AnnData):
        """A mask aligned to the axis passes through to the engine and narrows the read."""
        mask = np.array([True, False, True, False])
        out = Query(field="group").data_from_query(mock_adata, mask=mask)
        assert np.asarray(out).tolist() == ["A", "A"]

    def test_execute_runs_the_root_against_the_table(self, mock_adata: AnnData):
        """The facade routes the whole plan to the engine; evaluation is backend-owned."""
        out = Query(column="score", where={"group": "A"}).execute(mock_adata)
        assert np.asarray(out).tolist() == [1, 3]


class TestMasksFromQuery:
    """Building axis-aligned masks from a where query via ``masks_from_query``."""

    @pytest.mark.parametrize(
        ("where", "axis", "expected"),
        [
            pytest.param({"group": "A"}, "obs", [True, False, True, False], id="obs"),
            pytest.param({"feature_type": "rna"}, "var", [True, False, True], id="var"),
        ],
    )
    def test_returns_axis_aligned_mask(self, mock_adata: AnnData, where, axis, expected):
        """A mask has one entry per entity on the join axis, labeled by it."""
        mask = Query(where=where).masks_from_query(mock_adata, axis=axis)
        np.testing.assert_array_equal(mask, expected)

    def test_where_and_value_kwargs_fold_into_the_existing_filter(self, mock_adata: AnnData):
        """``where=``/``value=`` build one added predicate AND-joined onto the query's own."""
        from_kwargs = Query(where={"group": "A"}).masks_from_query(
            mock_adata, where="score", value=3, operator="ge"
        )
        joined = {"and": [{"group": "A"}, {"score": {"value": 3, "operator": "ge"}}]}
        from_mapping = Query(where=joined).masks_from_query(mock_adata)
        np.testing.assert_array_equal(from_kwargs, from_mapping)
        np.testing.assert_array_equal(from_kwargs, [False, False, True, False])


class TestMasksFromQuerySample:
    """Sample constraints are added only when they apply."""

    @pytest.mark.parametrize(
        ("where", "expected"),
        [
            (None, [True, True, True, True]),
            ({"group": "A"}, [True, False, True, False]),
        ],
        ids=[
            "the-sample-is-the-whole-filter",
            "anded-onto-an-existing-filter",
        ],
    )
    def test_adds_a_sample_constraint(self, mock_adata: AnnData, where, expected):
        """A sampleid the table carries becomes a constraint anded onto the sample key."""
        mask = Query(where=where).masks_from_query(mock_adata, sampleid="test")
        assert mask is not None
        np.testing.assert_array_equal(mask, expected)

    def test_ignores_an_unknown_sample(self, mock_adata: AnnData):
        """A sampleid the table does not carry adds no constraint."""
        mask = Query().masks_from_query(mock_adata, sampleid="absent")
        assert mask is None

    def test_ignores_a_sample_when_the_table_has_no_sample_column(self, mock_adata: AnnData):
        """A table without the sample key is filtered as if none were given."""
        sample_key = mock_adata.uns["sidus_attrs"]["sampleid_key"]
        del mock_adata.obs[sample_key]
        mask = Query(where={"group": "A"}).masks_from_query(mock_adata, sampleid="test")
        np.testing.assert_array_equal(mask, [True, False, True, False])

    def test_keeps_an_explicit_sample_predicate(self, mock_adata: AnnData):
        """An existing constraint on the sample key is not duplicated."""
        sample_key = mock_adata.uns["sidus_attrs"]["sampleid_key"]
        out = Query(where={sample_key: "test"})
        assert out.map.where == dsl_where(field=sample_key, value="test")

        with_sampleid = out.masks_from_query(mock_adata, sampleid="test")
        without_sampleid = out.masks_from_query(mock_adata)
        np.testing.assert_array_equal(with_sampleid, without_sampleid)


class TestQueryNormalizer:
    """Splitting a flat request into query and configuration."""

    @pytest.mark.parametrize(
        "config",
        [
            {"column": "phenotype", "where": {"a": 1}, "table": "cells"},
            {"column": "phenotype", "where": {"a": 1}, "base_config": {"table": "cells"}},
        ],
        ids=["flat", "nested-base-config"],
    )
    def test_splits_query_keys_from_configuration(self, config):
        """Query keys go to the query; everything else is configuration.

        An explicit ``base_config`` merges with sibling keys rather than replacing them.
        """
        out = QueryNormalizer(**config)

        assert out.query.fields == ("phenotype",)
        assert out.base_config == {"table": "cells"}

    def test_empty_input_and_a_mutable_configuration(self):
        """No input is an empty query and an empty, plain-mutable config."""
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

    def test_how_alone_is_routed_to_the_query_as_a_policy_only_join(self):
        """A bare ``how=`` key builds a policy-only join on the split-off query."""
        out = QueryNormalizer(how="left", bbox=(0, 0, 1, 1))
        assert out.query.join == Join(how=JoinType.LEFT)
        assert out.base_config == {"bbox": (0, 0, 1, 1)}

    def test_an_explicit_join_mapping_is_routed_to_the_query(self):
        """A raw ``join=`` mapping is routed to the query like any other clause."""
        raw_join = {"left": {"field": "cell_id"}, "right": {"field": "cell_id"}, "how": "left"}
        out = QueryNormalizer(join=raw_join, bbox=(0, 0, 1, 1))
        assert out.query.join == Join.model_validate(raw_join)
        assert out.base_config == {"bbox": (0, 0, 1, 1)}

    def test_rejects_a_base_config_or_an_outer_value_that_is_not_a_mapping(self):
        """``base_config`` must be a mapping, and so must the whole input."""
        with pytest.raises(TypeError, match="must be None or a mapping"):
            QueryNormalizer(column="phenotype", base_config=123)
        with pytest.raises(ValueError, match="valid dictionary"):
            QueryNormalizer.model_validate(123)

    def test_rejects_a_prebuilt_query_combined_with_a_query_key(self):
        """A whole ``query=`` cannot be combined with a clause keyword naming the same plan."""
        with pytest.raises(TypeError, match="cannot be combined"):
            QueryNormalizer(query=Query(column="a"), where={"b": 1})
