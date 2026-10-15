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

    def test_the_query_is_falsy_when_no_configuration_is_given(self):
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
    def test_the_keyword_lands_in_the_clause_it_names_when_given_to_the_query(
        self, config, projected, filtered, grouped
    ):
        """Each keyword lands in the map clause it names, and only that one."""
        out = Query(**config)
        expected_columns = tuple(col(field, **kwargs) for field, kwargs in projected)

        assert out.map.column == expected_columns
        assert tuple(column.field for column in out.map.groupby) == grouped
        assert (None if out.map.where is None else out.map.where.column.field) == filtered

    def test_the_field_becomes_a_column_when_given_as_a_bare_name(self):
        """A bare field name is accepted as a column."""
        q = Query("phenotype")
        assert q.map == Select(column=col(field="phenotype"))

    def test_the_map_is_accepted_when_a_prebuilt_plan_is_given_positionally(self):
        """A prebuilt map is accepted as a column."""
        q = Query(select(field="group", value=["A"]))
        assert q.map == select(field="group", value=["A"])

    def test_the_map_is_accepted_when_a_prebuilt_plan_is_given_as_root(self):
        """A prebuilt map is accepted as a column."""
        q = Query(root=select(field="group", value=["A"]))
        assert q.map == select(field="group", value=["A"])

    def test_the_where_clause_is_accepted_when_a_prebuilt_predicate_is_given(self):
        """A prebuilt where is accepted as a where clause."""
        q = Query(where=dsl_where(field="a", value=1))
        assert q.map == Select(where=dsl_where(field="a", value=1))

    def test_the_column_is_accepted_when_another_query_is_given(self):
        """Another query is accepted as a column."""
        q = Query(Query(column="a"))
        assert q.map == Select(column=(col("a"),))

    def test_the_config_is_rejected_when_root_shares_a_mapping_with_other_keys(self):
        """A ``root`` key sharing one config with other keys cannot be split.

        ``root`` names a whole prebuilt plan, so any other key given
        alongside it in the same mapping has nothing left to configure.
        """
        with pytest.raises(TypeError, match="not both"):
            Query({"root": Select(column=(col("a"),)), "column": "b"})

    def test_the_factory_matches_the_constructor_when_given_the_same_keywords(self):
        """The module-level helper is a thin wrapper over the keyword form."""
        assert query(column="phenotype") == Query(column="phenotype")

    def test_a_policy_only_join_is_built_when_how_is_given_alone(self):
        """``how=`` builds a join with no keys yet, ready for the resolver to bind."""
        out = Query(how="left")
        assert out.join.how is JoinType.LEFT
        assert (out.join.left, out.join.right) == (None, None)

    def test_the_join_stays_unresolved_when_raw_grammar_pins_no_table(self):
        """Raw join grammar with every slot stays unresolved until a table is pinned."""
        raw_join = {
            "left": {"field": "alternative"},
            "left_on": "alternative",
            "right": {"field": "cell_id", "region_key": "regions"},
            "right_on": "cell_id",
            "how": "left",
        }
        out = Query(join=raw_join).join
        assert out.is_resolved is False
        assert (out.left_on, out.right_on) == ("alternative", "cell_id")

    def test_the_config_is_rejected_when_root_is_combined_with_how(self):
        """A ``root`` key sharing one config with ``how`` cannot be split.

        Mirrors the existing rule for ``root`` combined with any other key.
        """
        with pytest.raises(TypeError, match="not both"):
            Query({"root": Select(), "how": "left"})

    def test_the_query_is_truthy_when_it_carries_only_a_join(self):
        """A policy-only join alone makes the query truthy, so it reaches the resolver."""
        assert bool(Query(how="left"))


class TestQueryIntrospection:
    """The surface that element resolution depends on."""

    def test_every_clause_contributes_a_referenced_column_when_the_query_is_walked(self):
        """Columns reached through a filter or grouping count as referenced.

        ``fields`` is the narrower question -- what is *selected* -- so it names
        only the projection.
        """
        out = Query(column="a", where={"b": 1}, groupby="c")

        assert {column.field for column in out.walk_query(expr_type=Column)} == {"a", "b", "c"}
        assert len(out) == 3
        assert out.fields == ("a",)

    def test_labels_uses_the_alias_and_fields_the_field_when_a_projection_is_aliased(self):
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
    def test_get_labels_reads_across_logical_nodes_and_reductions_when_given_where(
        self, where, expected
    ):
        """A where clause reads its labels across logical nodes and reductions, in order."""
        assert Query(where=where).get_labels("where") == expected

    def test_get_labels_uses_the_alias_when_the_where_column_is_aliased(self):
        """An aliased predicate column labels by the alias, not the field beneath it."""
        predicate = Where(column=Alias(expression=Column(field="score"), label="s"), value=1)
        assert Query(where=predicate).get_labels("where") == ("s",)

    def test_get_labels_ignores_the_right_side_when_the_comparison_has_one(self):
        """The right side of a comparison never contributes a label."""
        predicate = Where(column=Column(field="a"), value=Column(field="b"), operator="gt")
        assert Query(where=predicate).get_labels("where") == ("a",)

    def test_labels_surfaces_the_inner_column_when_the_reduction_is_unaliased(self):
        """An unaliased reduction now labels by the column it reduces, matching the frame."""
        assert Query(column={"score": {"agg": "mean"}}).labels == ("score",)

    def test_get_labels_uses_the_shared_rule_when_given_groupby(self):
        """Groupby entries resolve through the shared label rule too."""
        assert Query(groupby="g").get_labels("groupby") == ("g",)

    def test_walk_query_yields_only_matching_columns_when_filtered_by_attribute(self):
        """Only columns carrying an attribute are yielded when asked."""
        out = Query(column=[{"field": "a", "table_name": "t"}, "b"])
        assert [c.field for c in out.walk_query(expr_type=Column, attr="table_name")] == ["a"]

    def test_walk_query_yields_nothing_when_the_where_clause_is_absent(self):
        """Asking for the where clause of an unfiltered query yields no walks or labels."""
        assert not list(Query(column="a").walk_query(_SelectClauseT.WHERE))
        assert not Query(column="a").get_labels("where")

    def test_walk_query_reaches_the_join_only_when_that_clause_is_named(self):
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

    def test_as_string_names_the_fields_and_omits_ir_internals_when_summarizing(self):
        """The summary names the fields and leaves IR internals out."""
        text = Query(column="phenotype").as_string()
        assert "phenotype" in text
        assert "kind" not in text

    def test_with_columns_rebinds_every_column_when_the_map_stays_nested(self):
        """Binding a generic query to one element rewrites all its columns, same source."""
        original = Query(where={"and": [{"a": 1}, {"b": 2}]})
        out = original.with_columns(dtype="rna")

        assert isinstance(out.map.where, Logical)
        assert {column.dtype for column in out.walk_query(expr_type=Column)} == {"rna"}
        assert out.source_token == original.source_token

    def test_the_plan_contributes_its_matching_clause_when_nested_in_a_clause(self):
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

    def test_provenance_survives_when_a_query_is_reused_but_not_re_declared(self):
        """Two independent configs are two sources, even when identical."""
        first, second = Query("phenotype"), Query("phenotype")
        assert first == second
        assert first.source_token != second.source_token
        #
        assert QueryNormalizer(query=first).query.source_token == first.source_token
        assert Query(first).source_token == first.source_token

    def test_with_join_keeps_the_source_token_when_it_binds_a_join(self):
        """Binding a join to a query keeps its identity, like ``with_columns``."""
        original = Query(column="a")
        out = original.with_join(Join(how=JoinType.LEFT))
        assert out.join == Join(how=JoinType.LEFT)
        assert out.source_token == original.source_token


class TestQuerySerialization:
    """A configuration must survive a round-trip."""

    def test_the_query_reconstructs_when_round_tripped_through_json(self):
        """A query reconstructs from its serialized form.

        Node-type preservation is ``test__expr``'s job.
        """
        original = Query(column={"score": {"agg": "mean"}}, groupby="phenotype")
        assert Query.model_validate_json(original.model_dump_json()) == original
        exp = "phenotype"
        assert Query(column="phenotype").model_dump()["root"]["column"][0]["field"] == exp

    def test_the_operand_keeps_its_concrete_node_when_the_query_round_trips(self):
        """A query whose where-value is a node rebuilds with the same concrete node."""
        right = Column(field="b")
        original = Query(where=Where(field="left", value=right, operator="gt"))
        for rebuilt in (
            Query.model_validate(original.model_dump()),
            Query.model_validate_json(original.model_dump_json()),
        ):
            assert rebuilt == original
            assert type(rebuilt.map.where.value) is type(right)

    def test_the_query_survives_a_round_trip_when_its_join_is_resolved(self):
        """A query whose join is fully resolved survives a JSON round trip."""
        resolved_join = Join(
            left=Column(field="cell_id"),
            left_on="cell_id",
            right=Column(field="cell_id", table_name="t"),
            right_on="cell_id",
            how="left",
        )
        original = Query(column="a", join=resolved_join)
        restored = Query.model_validate_json(original.model_dump_json())
        assert restored == original
        assert restored.join.is_resolved is True


class TestDataFromQuery:
    """The behavior ``data_from_query`` and ``execute`` add over the engine."""

    def test_the_added_column_is_filtered_when_the_query_has_a_where(self, adata: AnnData):
        """A column added through ``data_from_query`` is filtered by the query's where."""
        out = Query(where={"group": "A"}).data_from_query(adata, column="score")
        np.testing.assert_array_equal(np.asarray(out), [1, 3])

    def test_the_selection_narrows_when_a_mask_is_supplied(self, adata: AnnData):
        """A mask aligned to the axis passes through to the engine and narrows the read."""
        mask = np.array([True, False, True, False])
        out = Query(field="group").data_from_query(adata, mask=mask)
        assert np.asarray(out).tolist() == ["A", "A"]

    def test_execute_runs_the_whole_plan_when_given_the_table(self, adata: AnnData):
        """The facade routes the whole plan to the engine; evaluation is backend-owned."""
        out = Query(column="score", where={"group": "A"}).execute(adata)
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
    def test_the_mask_has_one_entry_per_entity_when_built_on_an_axis(
        self, adata: AnnData, where, axis, expected
    ):
        """A mask has one entry per entity on the join axis, labeled by it."""
        mask = Query(where=where).masks_from_query(adata, axis=axis)
        np.testing.assert_array_equal(mask, expected)

    def test_the_added_predicate_is_and_joined_when_where_and_value_kwargs_are_given(
        self, adata: AnnData
    ):
        """``where=``/``value=`` build one added predicate AND-joined onto the query's own."""
        from_kwargs = Query(where={"group": "A"}).masks_from_query(
            adata, where="score", value=3, operator="ge"
        )
        joined = {"and": [{"group": "A"}, {"score": {"value": 3, "operator": "ge"}}]}
        from_mapping = Query(where=joined).masks_from_query(adata)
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
    def test_the_sample_constraint_is_added_when_the_table_carries_the_sampleid(
        self, adata: AnnData, where, expected
    ):
        """A sampleid the table carries becomes a constraint anded onto the sample key."""
        mask = Query(where=where).masks_from_query(adata, sampleid="test")
        assert mask is not None
        np.testing.assert_array_equal(mask, expected)

    def test_no_constraint_is_added_when_the_sampleid_is_unknown(self, adata: AnnData):
        """A sampleid the table does not carry adds no constraint."""
        mask = Query().masks_from_query(adata, sampleid="absent")
        assert mask is None

    def test_ignores_a_sample_when_the_table_has_no_sample_column(self, adata: AnnData):
        """A table without the sample key is filtered as if none were given."""
        sample_key = adata.uns["sidus_attrs"]["sampleid_key"]
        del adata.obs[sample_key]
        mask = Query(where={"group": "A"}).masks_from_query(adata, sampleid="test")
        np.testing.assert_array_equal(mask, [True, False, True, False])

    def test_the_predicate_is_not_duplicated_when_the_sample_key_is_already_filtered(
        self, adata: AnnData
    ):
        """An existing constraint on the sample key is not duplicated."""
        sample_key = adata.uns["sidus_attrs"]["sampleid_key"]
        out = Query(where={sample_key: "test"})
        assert out.map.where == dsl_where(field=sample_key, value="test")

        with_sampleid = out.masks_from_query(adata, sampleid="test")
        without_sampleid = out.masks_from_query(adata)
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
    def test_query_keys_split_from_configuration_when_a_flat_request_is_given(self, config):
        """Query keys go to the query; everything else is configuration.

        An explicit ``base_config`` merges with sibling keys rather than replacing them.
        """
        out = QueryNormalizer(**config)

        assert out.query.fields == ("phenotype",)
        assert out.base_config == {"table": "cells"}

    def test_the_config_is_empty_and_mutable_when_no_input_is_given(self):
        """No input is an empty query and an empty, plain-mutable config."""
        out = QueryNormalizer()
        assert not out.query
        assert not out.base_config
        #
        out = QueryNormalizer(column="phenotype", base_config={"table": "cells"})
        out.base_config["layer"] = "raw"
        assert out.base_config == {"table": "cells", "layer": "raw"}

    def test_the_query_is_used_directly_when_it_is_already_built(self):
        """An existing query is used directly."""
        built = Query(column="phenotype")
        assert QueryNormalizer(query=built, table="cells").query == built

    def test_a_policy_only_join_lands_on_the_query_when_how_is_given_alone(self):
        """A bare ``how=`` key builds a policy-only join on the split-off query."""
        out = QueryNormalizer(how="left", bbox=(0, 0, 1, 1))
        assert out.query.join == Join(how=JoinType.LEFT)
        assert out.base_config == {"bbox": (0, 0, 1, 1)}

    def test_the_join_lands_on_the_query_when_a_raw_mapping_is_given(self):
        """A raw ``join=`` mapping is routed to the query like any other clause."""
        raw_join = {"left": {"field": "cell_id"}, "right": {"field": "cell_id"}, "how": "left"}
        out = QueryNormalizer(join=raw_join, bbox=(0, 0, 1, 1))
        assert out.query.join == Join.model_validate(raw_join)
        assert out.base_config == {"bbox": (0, 0, 1, 1)}

    def test_the_input_is_rejected_when_it_or_base_config_is_not_a_mapping(self):
        """``base_config`` must be a mapping, and so must the whole input."""
        with pytest.raises(TypeError, match="must be None or a mapping"):
            QueryNormalizer(column="phenotype", base_config=123)
        with pytest.raises(ValueError, match="valid dictionary"):
            QueryNormalizer.model_validate(123)

    def test_the_input_is_rejected_when_a_prebuilt_query_meets_a_clause_keyword(self):
        """A whole ``query=`` cannot be combined with a clause keyword naming the same plan."""
        with pytest.raises(TypeError, match="cannot be combined"):
            QueryNormalizer(query=Query(column="a"), where={"b": 1})
