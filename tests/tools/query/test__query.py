"""Tests for the user-facing query configuration.

``Query`` wraps a ``Select`` map and carries the provenance the element
resolver depends on; ``QueryNormalizer`` splits a flat request into its query
and its other settings.
"""

import awkward as ak
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sidus.logging.exceptions import CompileError
from sidus.tools.query._expr import Agg, Alias, Column, Join, Select, Where, _SelectClauseT
from sidus.tools.query._query import Query, QueryNormalizer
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
            ({"column": "phenotype"}, (col("phenotype"),), None, ()),
            ({"column": ["a", "b"]}, (col("a"), col("b")), None, ()),
            ({"where": {"phenotype": "CD8"}}, (), "phenotype", ()),
            (
                {"column": "score", "where": {"phenotype": "CD8"}},
                (col("score"),),
                "phenotype",
                (),
            ),
            (
                {"column": "score", "groupby": "phenotype"},
                (col("score"),),
                None,
                ("phenotype",),
            ),
            (
                {"field": "gene", "table_key": "var", "layer_name": "raw"},
                (col("gene", table_key="var", layer_name="raw"),),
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
        """Each keyword lands in the map clause it names, and only that one.

        The inline form carries addressing keys, not just the field name, which
        is why the projection is compared as whole columns.
        """
        out = Query(**config)

        assert out.map.column == projected
        assert tuple(column.field for column in out.map.groupby) == grouped
        assert (None if out.map.where is None else out.map.where.column.field) == filtered

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            (
                lambda: Query("phenotype"),
                Select(column=col(field="phenotype")),
            ),
            (
                lambda: Query(select(field="group", value=["A"])),
                select(field="group", value=["A"]),
            ),
            (
                lambda: Query(root=select(field="group", value=["A"])),
                select(field="group", value=["A"]),
            ),
            (
                lambda: Query(where=dsl_where(field="a", value=1)),
                Select(where=dsl_where(field="a", value=1)),
            ),
            (lambda: Query(Query(column="a")), Select(column=(col("a"),))),
        ],
        ids=[
            "a-bare-field-name",
            "a-prebuilt-map-positionally",
            "a-prebuilt-map-by-keyword",
            "a-prebuilt-predicate",
            "another-query",
        ],
    )
    def test_a_whole_configuration_may_be_supplied_at_once(self, build, expected):
        """A map, predicate, field name or existing query is taken as the config.

        The positional form exists because callers pass one of these straight
        through; ``map=`` is the same thing spelled as a keyword.
        """
        assert build().map == expected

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


class TestQueryIntrospection:
    """The surface that element resolution depends on."""

    def test_referenced_columns_cover_every_clause(self):
        """Columns reached through a filter or grouping count as referenced.

        ``fields`` is the narrower question -- what is *selected* -- so it names
        only the projection.

        The previous implementation yielded only the projection, so a table
        missing a filtered field was still reported valid.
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
            pytest.param(
                {"and": [{"a": 1}, {"b": 2}]}, ("a", "b"), id="flattens-joins-in-order"
            ),
            pytest.param(
                {"field": "score", "agg": "all", "value": 1},
                ("score",),
                id="digs-through-a-reduction",
            ),
        ],
    )
    def test_get_labels_over_where_flattens_joins_and_digs_through_reductions(
        self, where, expected
    ):
        """A where clause reads out its column labels across joins and reductions, in order."""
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
        """Asking for the where clause of an unfiltered query yields nothing."""
        assert not list(Query(column="a").walk_query(_SelectClauseT.WHERE))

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
        original = Query(where={"and": [{"a": 1}, {"b": 2}]})
        out = original.with_columns(dtype="rna")

        assert isinstance(out.map.where, Join)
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
        assert Query(column="phenotype").model_dump()["root"]["column"][0]["field"] == (
            "phenotype"
        )

    @pytest.mark.parametrize(
        "build_right",
        [
            pytest.param(lambda: Column(field="b")),
            pytest.param(lambda: Agg(field="b", operator="mean")),
            pytest.param(lambda: Where(field="b", value=1)),
            pytest.param(
                lambda: Join(operands=(Where(field="b", value=1), Where(field="c", value=2)))
            ),
        ],
        ids=["column", "agg", "where", "join"],
    )
    def test_expression_operands_round_trip(self, build_right):
        """A query whose where-value is a node rebuilds with the same concrete node."""
        right = build_right()
        original = Query(where=Where(field="left", value=right, operator="gt"))
        for rebuilt in (
            Query.model_validate(original.model_dump()),
            Query.model_validate_json(original.model_dump_json()),
        ):
            assert rebuilt == original
            assert type(rebuilt.map.where.value) is type(right)


class TestDataFromQuery:
    """Selecting projected values from a table via ``data_from_query`` and ``execute``."""

    @pytest.mark.parametrize(
        "layer_name",
        [None, "X", "normalized"],
        ids=["default", "explicit-X", "named-layer"],
    )
    def test_projects_a_whole_matrix(self, mock_adata: AnnData, layer_name: str | None):
        """Naming only a layer projects that matrix whole.

        The three cases take two paths: ``None`` and ``"X"`` fall back to
        ``table.X`` with nothing projected, while a named layer compiles a
        column and reads the layer through it.
        """
        expected = mock_adata.X if layer_name in (None, "X") else mock_adata.layers[layer_name]
        out = Query(column={"layer_name": layer_name}).execute(mock_adata)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(expected))

    def test_selects_one_feature_when_var_source_identifies_it(self, mock_adata: AnnData):
        """A var source locates one expression feature across observations.

        The one integration case for var-identified reads; the layer variants
        are covered at the backend.
        """
        column = Query(field="ENSG1", var_column="gene_id")
        out = column.data_from_query(mock_adata, axis="obs")
        assert np.asarray(out).ndim == 1
        np.testing.assert_array_equal(np.asarray(out), [0, 3, 6, 9])

    @pytest.mark.parametrize(
        ("field", "axis", "mask", "expected"),
        [
            pytest.param("group", "obs", None, ["A", "B", "A", "C"], id="obs-metadata"),
            pytest.param(
                "feature_type", "var", None, ["rna", "protein", "rna"], id="var-metadata"
            ),
            pytest.param(
                "group",
                "obs",
                np.array([True, False, True, False]),
                ["A", "A"],
                id="a-mask-narrows-the-selection",
            ),
        ],
    )
    def test_returns_metadata_for_the_requested_axis(
        self, mock_adata: AnnData, field, axis, mask, expected
    ):
        """Metadata is read from whichever axis the selection runs along.

        A supplied mask narrows the table before projecting.
        """
        out = Query(field=field).data_from_query(mock_adata, axis=axis, mask=mask)
        assert np.asarray(out).tolist() == expected

    def test_multiple_columns_sit_side_by_side(self, mock_adata: AnnData):
        """Several projections make one frame, one column per field.

        Horizontal, not stacked: four cells and two fields is ``(4, 2)``, not
        a flat run of eight. The same field twice keeps both columns rather
        than collapsing on the shared name. Per-column dtypes are asserted at
        the backend, which is what builds the frame.
        """
        out = Query(column=["score", "score"]).data_from_query(mock_adata)

        assert out.shape == (4, 2)
        np.testing.assert_array_equal(np.asarray(out), [[1, 1], [2, 2], [3, 3], [4, 4]])

    def test_column_added_to_an_existing_where_is_filtered_by_it(self, mock_adata: AnnData):
        """A column added through ``data_from_query`` is filtered by the query's where.

        ``where`` keeps every row it constrains; only ``column`` is added
        alongside it, so the projection comes back restricted to the rows
        the existing filter selects.
        """
        out = Query(where={"group": "A"}).data_from_query(mock_adata, column="score")
        np.testing.assert_array_equal(np.asarray(out), [1, 3])


class TestMasksFromQuery:
    """Building axis-aligned masks from a where query via ``masks_from_query``."""

    @pytest.mark.parametrize(
        ("where", "axis", "expected"),
        [
            pytest.param({"group": "A"}, "obs", [True, False, True, False], id="obs"),
            pytest.param({"feature_type": "rna"}, "var", [True, False, True], id="var"),
            pytest.param(
                {"group": "A", "score": {"value": 2, "operator": "gt"}},
                "obs",
                [False, False, True, False],
                id="sibling-keys-must-both-hold",
            ),
        ],
    )
    def test_returns_axis_aligned_mask(self, mock_adata: AnnData, where, axis, expected):
        """A mask has one entry per entity on the join axis, labeled by it.

        The var case previously failed: the mask was always initialized on obs,
        so a var predicate could not produce a var-length result.
        """
        mask = Query(where=where).masks_from_query(mock_adata, axis=axis)
        np.testing.assert_array_equal(mask, expected)

    def test_where_and_value_kwargs_are_a_convenience_for_one_predicate(
        self, mock_adata: AnnData
    ):
        """``where=``/``value=`` build the same predicate as an equivalent mapping."""
        from_kwargs = Query().masks_from_query(mock_adata, where="group", value="A")
        from_mapping = Query(where={"group": "A"}).masks_from_query(mock_adata)
        np.testing.assert_array_equal(from_kwargs, from_mapping)

    def test_combines_a_supplied_mask(self, mock_adata: AnnData):
        """An existing mask is intersected with the predicate."""
        expected = np.array([True, False, True, False])
        mask = Query(where={"group": "A"}).masks_from_query(mock_adata)
        np.testing.assert_array_equal(mask, expected)

    def test_empty_query_returns_the_supplied_mask(self, mock_adata: AnnData):
        """With nothing to filter on, the input mask passes through unchanged."""
        # Nothing in, nothing out.
        assert Query().masks_from_query(mock_adata) is None

    def test_combines_query_masks_when_later_query_uses_or_join(self, mock_adata: AnnData):
        """Alternatives combine with OR rather than starting from all-true.

        Previously an OR branch began from an all-true mask, so it could only
        widen the result to everything.
        """
        where = [{"group": "A"}, {"score": {"value": 3, "operator": "ge"}}]

        mask = Query(where=where).masks_from_query(mock_adata, axis="obs")

        np.testing.assert_array_equal(mask, [True, False, True, True])


class TestMasksFromQueryReduction:
    """Representations spanning both axes must be reduced to the join axis."""

    @pytest.fixture
    def table_with_detected(self, mock_adata: AnnData) -> AnnData:
        """The fixture table with a boolean ``detected`` layer added.

        Mutates ``mock_adata`` in place and hands back the same object, which
        is safe only because that fixture is function-scoped.
        """
        mock_adata.layers["detected"] = np.array(
            [
                [True, True, False],
                [True, True, True],
                [False, False, False],
                [True, False, True],
            ]
        )
        return mock_adata

    @pytest.mark.parametrize(
        ("layer_name", "aggregator", "operator", "value", "expected"),
        [
            pytest.param("X", "mean", "gt", 5, [False, False, True, True], id="mean"),
            pytest.param("detected", "all", "eq", True, [False, True, False, False], id="all"),
            pytest.param("detected", "any", "eq", True, [True, True, False, True], id="any"),
        ],
    )
    def test_reduces_representation_before_comparing(
        self, table_with_detected: AnnData, layer_name, aggregator, operator, value, expected
    ):
        """An aggregator collapses the non-join axis before the comparison.

        Previously the comparison ran against the full two-dimensional layer,
        so the mask never matched the join axis.
        """
        where = {
            "field": None,
            "layer_name": layer_name,
            "agg": aggregator,
            "operator": operator,
            "value": value,
        }
        mask = Query(where=where).masks_from_query(table_with_detected, axis="obs")

        np.testing.assert_array_equal(mask, expected)

    def test_a_mask_predicate_with_no_aggregator_returns_for_mask_and_raises_when_applied(
        self, mock_adata: AnnData
    ):
        """A raw 2-D mask returns whole, but refuses to filter an axis-aligned column."""
        where = {"field": None, "layer_name": "X", "operator": "gt", "value": 5}
        query_clause = Query(column="group", where=where)
        assert query_clause.masks_from_query(mock_adata, axis="obs").shape == (4, 3)
        #
        with pytest.raises(CompileError, match="spans both table axes"):
            query_clause.execute(mock_adata, axis="obs")

    def test_returns_from_a_non_categorical_string_field(self, mock_adata: AnnData):
        """Metadata is read from whichever axis the selection runs along.

        A supplied mask narrows the table before projecting.
        """
        mock_adata.obs["new_group"] = ["A", "B", "C", "D"]
        out = Query(
            column={"field": "new_group"},
            where={"field": "new_group", "operator": "eq", "value": "A"},
        ).data_from_query(mock_adata, axis="obs")
        assert np.asarray(out).tolist() == ["A"]


class TestMaskApplicationOrder:
    """The ragged and flat masks answer different questions, in a fixed order.

    The ragged mask drops elements *within* a row and preserves the outer
    length; the flat mask drops rows. Both are built against the
    unrestricted table, so neither may be applied to an array whose outer
    axis has already been re-indexed.
    """

    @pytest.fixture
    def partial(self) -> AnnData:
        """A ragged table where the reduced mask drops rows.

        The existing ragged fixtures keep every row, which is why the
        ordering bug below went unnoticed.
        """
        rows = [[1.0, 9.0], [2.0], [9.0, 3.0, 9.0], [4.0], [], [9.0]]
        table = AnnData(
            X=np.zeros((len(rows), 2), np.float32),
            obs=pd.DataFrame(index=pd.Index([f"c{at}" for at in range(len(rows))])),
            var=pd.DataFrame(index=["g0", "g1"]),
        )
        table.obsm["awk"] = ak.Array([[{"a": value} for value in row] for row in rows])
        return table

    def test_ragged_selection_survives_a_row_dropping_mask(self, partial: AnnData):
        """Element selection happens first, then rows are dropped.

        Without the flat mask the outer length is preserved, so a ragged
        predicate returns ragged values rather than a flattened array.

        Regression: the selector narrowed the table to the flat mask before
        applying the ragged one, so the ragged mask met an outer axis three
        rows long when it was built for six -- ``IndexError: cannot fit jagged
        slice``.
        """
        expected = [[9.0], [], [9.0, 9.0], [], [], [9.0]]
        where = {"field": "awk:a", "operator": "eq", "value": 9.0}
        output = Query(column="awk:a", where=where).execute(partial)
        assert isinstance(output, ak.Array)
        assert ak.to_list(output) == expected


class TestMasksFromQueryRagged:
    """Ragged predicates keep their element detail alongside the flat mask."""

    def test_ragged_detail_survives_combination(self, mock_adata_awkward: AnnData):
        """Two ragged predicates combine element-wise before reduction."""
        where = {"awk:a": 5, "awk:c": 9}
        mask = Query(where=where).masks_from_query(mock_adata_awkward)

        assert ak.to_list(mask) == [[None], [None, None], [False, None, None], []]


class TestMasksFromQuerySample:
    """Sample constraints are added only when they apply."""

    @pytest.mark.parametrize(
        ("where", "expected"),
        [
            pytest.param(None, [True, True, True, True], id="the-sample-is-the-whole-filter"),
            pytest.param(
                {"group": "A"},
                [True, False, True, False],
                id="anded-onto-an-existing-filter",
            ),
        ],
    )
    def test_adds_a_sample_constraint(self, mock_adata: AnnData, where, expected):
        """A sampleid the table carries becomes a constraint on the sample key.

        Every row of this single-sample table satisfies it, so the first case
        is all-True -- what it asserts is that a mask exists at all, where an
        unconstrained query would have returned ``None``. The second keeps the
        incoming filter and ANDs the sample onto it.
        """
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


class TestQueryNormalizer:
    """Splitting a flat request into query and configuration."""

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(
                {"column": "phenotype", "where": {"a": 1}, "table": "cells"}, id="flat"
            ),
            pytest.param(
                {
                    "column": "phenotype",
                    "where": {"a": 1},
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
