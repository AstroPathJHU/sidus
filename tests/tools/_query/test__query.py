"""Tests for the user-facing query configuration.

``Query`` wraps a ``Select`` map and carries the provenance the element
resolver depends on; ``QueryNormalizer`` splits a flat request into its query
and its other settings. Sample and region restriction are the engine's, pinned
in ``backends/test__anndata.py``; here the facade is checked to forward them.
"""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sidus.tools._query import agg, col, groupby, select
from sidus.tools._query import where as dsl_where
from sidus.tools._query._expr import Alias, Column, Join, Logical, Select, Where
from sidus.tools._query._query import Query, QueryNormalizer
from sidus.tools._query._types import JoinType, _SelectClauseT


class TestQueryConstruction:
    """Building a query from the shapes users write."""

    def test_the_query_is_truthy_only_when_it_configures_something(self):
        """No configuration projects and filters nothing; a policy-only join alone counts."""
        out = Query()
        assert not out
        assert out.map == Select()
        assert not out.fields
        assert bool(Query(how="left"))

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
                {"column": "phenotype", "groupby": "phenotype"},
                (("phenotype", {}),),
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
        assert out.get_labels("groupby") == grouped
        assert (None if out.map.where is None else out.map.where.column.field) == filtered

    def test_the_root_is_taken_whole_when_a_plan_or_another_query_is_given(self):
        """A prebuilt plan, positional or as ``root``, and another query each become the root."""
        plan = select(field="group", value=["A"])
        assert Query(plan).map == plan
        assert Query(root=plan).map == plan
        assert Query(Query(plan)).map == plan

    def test_each_clause_takes_a_name_a_predicate_or_a_plans_matching_clause_when_given(self):
        """A name is a column, a predicate a filter, a nested plan hands over its clause."""
        plan = Select(
            column=(col("a"), col("b")),
            where=dsl_where(field="w", value=1),
            groupby=groupby(col("a"), col("b")),
        )
        assert Query("phenotype").map == Select(column=col(field="phenotype"))
        assert Query(where=dsl_where(field="a", value=1)).map == Select(
            where=dsl_where(field="a", value=1)
        )
        assert Query(column=plan).map.column == (col("a"), col("b"))
        assert Query(where=plan).map.where == dsl_where(field="w", value=1)
        assert Query(groupby=plan).map.groupby == plan.groupby
        assert Query(root=plan).map == plan

    def test_a_plan_under_select_merges_with_the_clause_keys_when_both_are_given(self):
        """``select`` is a whole plan: alone it is the root, with clauses it merges first."""
        plan = Select(column=(col("a"),), where=dsl_where(field="w", value=1))
        assert Query(select=plan).map == plan
        merged = Query(select=plan, column="b", where={"v": 2}).map
        assert merged.column == (col("a"), Column(field="b"))
        assert merged.where == Logical(
            operator="and",
            operands=(dsl_where(field="w", value=1), Where(column=Column(field="v"), value=2)),
        )

    def test_the_config_is_rejected_when_root_shares_a_mapping_with_other_keys(self):
        """A ``root`` key sharing one config with other keys cannot be split.

        ``root`` names a whole prebuilt plan, so any other key given
        alongside it in the same mapping has nothing left to configure.
        """
        with pytest.raises(TypeError, match="not both"):
            Query({"root": Select(column=(col("a"),)), "column": "b"})

    def test_the_join_keywords_reach_the_root_when_given_as_how_or_raw_grammar(self):
        """``how`` builds a policy-only join; raw grammar validates into the join it spells."""
        raw_join = {
            "left": {"field": "alternative"},
            "left_on": "alternative",
            "right": {"field": "cell_id", "region_key": "regions"},
            "right_on": "cell_id",
            "how": "left",
        }
        assert Query(how="left").join == Join(how=JoinType.LEFT)
        assert Query(join=raw_join).join == Join(
            left=Column(field="alternative"),
            left_on="alternative",
            right=Column(field="cell_id", region_key="regions"),
            right_on="cell_id",
            how="left",
        )


class TestQueryIntrospection:
    """The surface that element resolution depends on."""

    def test_labels_follow_the_alias_then_field_rule_when_read_from_any_clause(self):
        """An alias labels by its label, a bare or reduced column by its field, in every clause.

        ``fields`` names the input field beneath each projection instead.
        """
        q = Query(
            column=[
                agg("gene", "mean").alias("g"),
                Column(field="other"),
                {"score": {"agg": "mean"}},
            ],
            groupby="other",
        )
        assert q.fields == ("gene", "other", "score")
        assert q.labels == ("g", "other", "score")
        assert q.get_labels("groupby") == ("other",)
        assert not q.get_labels("where")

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

    def test_get_labels_uses_the_aliased_left_side_and_never_the_right_when_comparing(self):
        """An aliased predicate column labels by the alias; the right side never contributes."""
        aliased = Where(column=Alias(expression=Column(field="score"), label="s"), value=1)
        compared = Where(column=Column(field="a"), value=Column(field="b"), operator="gt")
        assert Query(where=aliased).get_labels("where") == ("s",)
        assert Query(where=compared).get_labels("where") == ("a",)

    def test_walk_query_reaches_every_data_clause_and_the_join_only_when_named(self):
        """Columns in every data clause are referenced; the join's keys only on request.

        ``fields`` is the narrower question -- what is *selected* -- so it names
        only the projection.
        """
        raw_join = {
            "left": {"field": "alternative"},
            "right": {"field": "cell_id", "table_name": "t"},
            "how": "left",
        }
        out = Query(
            column=[{"field": "a", "table_name": "t", "agg": "mean"}, "b"],
            where={"c": 1},
            groupby="b",
            join=raw_join,
        )
        assert [c.field for c in out.walk_query(expr_type=Column)] == ["a", "b", "c", "b"]
        assert len(out) == 4
        assert out.fields == ("a", "b")
        assert [c.field for c in out.walk_query(expr_type=Column, attr="table_name")] == ["a"]
        pairs = [(c.field, c.table_name) for c in out.walk_query("join", expr_type=Column)]
        assert pairs == [("alternative", None), ("cell_id", "t")]
        assert not list(Query(column="a").walk_query(_SelectClauseT.WHERE))

    def test_as_string_names_the_fields_and_omits_ir_internals_when_summarizing(self):
        """The summary names the fields and leaves IR internals out."""
        text = Query(column="phenotype").as_string()
        assert "phenotype" in text
        assert "kind" not in text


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

    def test_the_source_token_is_kept_when_columns_or_a_join_are_rebound(self):
        """Binding a query to one element rewrites its columns or sets its join, same source."""
        original = Query(where={"and": [{"a": 1}, {"b": 2}]})
        rebound = original.with_columns(dtype="rna")
        joined = original.with_join(Join(how=JoinType.LEFT))
        assert isinstance(rebound.map.where, Logical)
        assert {column.dtype for column in rebound.walk_query(expr_type=Column)} == {"rna"}
        assert joined.join == Join(how=JoinType.LEFT)
        assert rebound.source_token == joined.source_token == original.source_token


class TestQuerySerialization:
    """A configuration must survive a round-trip."""

    def test_the_query_reconstructs_with_its_nodes_intact_when_round_tripped(self):
        """A query rebuilds from its dump and its JSON, operand, grouping, and join intact.

        Node-type preservation inside the tree is ``test__expr``'s job.
        """
        resolved_join = Join(
            left=Column(field="cell_id"),
            left_on="cell_id",
            right=Column(field="cell_id", table_name="t"),
            right_on="cell_id",
            how="left",
        )
        original = Query(
            column={"score": {"agg": "mean"}},
            where=Where(field="left", value=Column(field="b"), operator="gt"),
            groupby=groupby(
                "phenotype", "region", groups=[["CD8", "CD4"], ["r1"]], order="first_seen"
            ),
            join=resolved_join,
        )
        assert original.model_dump()["root"]["groupby"]["keys"][0]["field"] == "phenotype"
        for rebuilt in (
            Query.model_validate(original.model_dump()),
            Query.model_validate_json(original.model_dump_json()),
        ):
            assert rebuilt == original
            assert isinstance(rebuilt.map.where.value, Column)
            assert rebuilt.join.is_resolved is True
            assert (rebuilt.map.groupby.groups, rebuilt.map.groupby.order) == (
                (("CD8", "CD4"), ("r1",)),
                "first_seen",
            )

    def test_the_grouping_order_inputs_survive_when_the_query_is_rebound(self):
        """Binding columns to a table or setting the join keeps the sequence and the order."""
        original = Query(
            column=agg("score", "mean"), groupby=groupby("g", groups=["x"], order="first_seen")
        )
        for rebound in (original.with_columns(table_name="t"), original.with_join(None)):
            assert (rebound.map.groupby.groups, rebound.map.groupby.order) == (
                (("x",),),
                "first_seen",
            )
        assert original.with_columns(table_name="t").map.groupby.keys[0].table_name == "t"


class TestDataFromQuery:
    """The behavior ``data_from_query`` and ``execute`` add over the engine."""

    def test_the_plan_reaches_the_engine_when_data_or_the_whole_query_is_requested(
        self, adata: AnnData
    ):
        """An added column is filtered by the query's where; ``execute`` runs the whole plan."""
        added = Query(where={"group": "A"}).data_from_query(adata, column="score")
        assert np.asarray(added).tolist() == [1, 3]
        whole = Query(column="score", where={"group": "A"}).execute(adata)
        assert np.asarray(whole).tolist() == [1, 3]


class TestTableFromQuery:
    """The behavior ``table_from_query`` adds over the engine's table selection."""

    def test_the_plan_reaches_the_engine_when_the_subset_table_is_requested(
        self, adata: AnnData
    ):
        """The query's filter keeps the rows and its projection narrows the columns."""
        out = Query(column="score", where={"group": "A"}).table_from_query(adata)
        assert list(out.obs_names) == ["obs1", "obs3"]
        assert list(out.obs.columns) == ["score", "cell_id", "regions", "sampleid"]


class TestSampleForwarding:
    """The data and table forms forward the sample to the engine like the mask form."""

    @pytest.mark.parametrize(
        ("sampleid", "rows", "scores"),
        [
            pytest.param("test", ["obs1", "obs2"], [1, 2], id="carried"),
            pytest.param(
                "absent", ["obs1", "obs2", "obs3", "obs4"], [1, 2, 3, 4], id="not-carried"
            ),
        ],
    )
    def test_the_sample_restricts_the_values_and_the_table_when_the_table_carries_it(
        self, adata: AnnData, sampleid, rows, scores
    ):
        """A carried sample keeps its rows in both forms; an unknown one restricts nothing."""
        adata.obs["sampleid"] = pd.Categorical(["test", "test", "other", "other"])
        values = Query().data_from_query(adata, sampleid=sampleid, column="score")
        table = Query().table_from_query(adata, sampleid=sampleid)
        assert np.asarray(values).tolist() == scores
        assert list(table.obs_names) == rows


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

    def test_the_sample_is_forwarded_to_the_engine_when_given(self, adata: AnnData):
        """A carried sample is the whole filter of an empty query; an unknown one adds nothing."""
        np.testing.assert_array_equal(
            Query().masks_from_query(adata, sampleid="test"), [True] * 4
        )
        assert Query().masks_from_query(adata, sampleid="absent") is None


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

    def test_a_built_query_a_how_or_a_join_lands_on_the_query_when_given(self):
        """``query=``, ``how=`` and ``join=`` are query keys; the rest stays configuration."""
        built = Query(column="phenotype")
        raw_join = {"left": {"field": "cell_id"}, "right": {"field": "cell_id"}, "how": "left"}
        assert QueryNormalizer(query=built, table="cells").query == built
        policy = QueryNormalizer(how="left", bbox=(0, 0, 1, 1))
        assert policy.query.join == Join(how=JoinType.LEFT)
        assert policy.base_config == {"bbox": (0, 0, 1, 1)}
        explicit = QueryNormalizer(join=raw_join, bbox=(0, 0, 1, 1))
        assert explicit.query.join == Join(
            left=Column(field="cell_id"), right=Column(field="cell_id"), how="left"
        )
        assert explicit.base_config == {"bbox": (0, 0, 1, 1)}

    def test_the_input_is_rejected_when_it_is_not_a_mapping_or_mixes_a_query_with_a_clause(
        self,
    ):
        """``base_config`` and the whole input must be mappings; ``query=`` is given alone."""
        with pytest.raises(TypeError, match="must be None or a mapping"):
            QueryNormalizer(column="phenotype", base_config=123)
        with pytest.raises(ValueError, match="valid dictionary"):
            QueryNormalizer.model_validate(123)
        with pytest.raises(TypeError, match="cannot be combined"):
            QueryNormalizer(query=Query(column="a"), where={"b": 1})
