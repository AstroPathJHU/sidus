"""Test the constructs module."""

import pytest
from pydantic import ValidationError

from sidus.tools.query._expr import Agg, Column, Join, Select, Where
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.tools.query.dsl import agg, and_, col, not_, or_, select, where


class TestColumnConstruction:
    """A column names a field plus the coordinates that locate it."""

    def test_col_factory_populates_every_field(self):
        """The factory is a faithful shorthand for the model."""
        column = col(
            field="gene",
            layer_name="raw",
            var_column="gene_id",
            table_name="cells",
            table_key="var",
            dtype="rna",
            instance_key="cell_id",
            namespace="ns",
        )
        assert column.field == "gene"
        assert column.layer_name == "raw"
        assert column.var_column == "gene_id"
        assert column.table_name == "cells"
        assert column.table_key == "var"
        assert column.dtype == "rna"
        assert column.instance_key == "cell_id"
        assert column.namespace == "ns"

    def test_column_key_resolves_var_column_override(self):
        """Var column input overrides when building the column key."""
        column = col("ENSG1", var_column="gene_id")
        assert column.column_key == "gene_id"

    def test_column_key_resolves_plain_key(self):
        """Plain key resolves when building the column key."""
        column = col("score", table_key="obs")
        assert column.column_key == "score"

    @pytest.mark.parametrize(
        ("column", "expected"),
        [
            pytest.param({"layer_name": "X", "table_key": "layers"}, None, id="primary-layer"),
            pytest.param(
                {"layer_name": "raw", "table_key": "layers"}, "raw", id="named-layer"
            ),
            pytest.param(
                {"layer_name": "raw", "table_key": "X"}, "raw", id="layer-under-another-key"
            ),
        ],
    )
    def test_column_key_resolves_the_lookup(self, column: Column, expected: str | None):
        """The key identifying a column is derived from its coordinates.

        The rule is backend-neutral on purpose: ``var``/``obs``/``layers``/``X``
        must mean the same thing everywhere, so a column query always addresses
        the same underlying data whichever backend resolves it. The primary
        layer resolves to ``None`` rather than to ``"X"``.
        """
        column = col(**column)
        assert column.column_key == expected

    def test_column_key_reports_a_malformed_lookup(self):
        """Coordinates that address nothing name themselves in the error."""
        column = col(table_key="A.obs")
        with pytest.raises(ValueError, match=r"'A.obs'"):
            _ = column.column_key


class TestJoinConstruction:
    """Predicates combine into joins, whose arity the operator decides."""

    @pytest.mark.parametrize(
        ("dunder", "expected"),
        [
            pytest.param(lambda a, b: a & b, LogicalOperator.AND, id="and"),
            pytest.param(lambda a, b: a | b, LogicalOperator.OR, id="or"),
            pytest.param(lambda a, _: ~a, LogicalOperator.NOT, id="not"),
        ],
    )
    def test_operators_and_helpers_build_the_same_join(self, dunder, expected):
        """``&``/``|``/``~`` compose predicates, and the helpers are equivalent.

        Joining a join keeps its children discriminated, so the tree stays made
        of concrete node types rather than collapsing to the base model.
        """
        left, right = where(field="a", value=1), where(field="b", value=2)
        assert dunder(left, right).operator == expected
        if expected == LogicalOperator.NOT:
            assert not_(left) == dunder(left, right)
        elif expected == LogicalOperator.AND:
            assert and_(left, right) == dunder(left, right)
        elif expected == LogicalOperator.OR:
            assert or_(left, right) == dunder(left, right)
        #
        nested = or_(dunder(left, right), right)
        assert isinstance(nested.operands[0], Join)
        assert isinstance(nested.operands[1], Where)

    def test_raises_typeerror_when_predicate_truth_testing(self):
        """A bare ``and``/``or`` on a predicate is a mistake, not a mask."""
        with pytest.raises(TypeError, match="Use &"):
            bool(where(field="a", value=1))


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    @pytest.mark.parametrize(
        ("build", "expected_operator", "expected_column"),
        [
            pytest.param(("a", "all"), "all", "a", id="all"),
            pytest.param((None, "any"), "any", None, id="any-over-an-unnamed-column"),
            pytest.param(("c", "mean"), "mean", "c", id="operator-from-string"),
        ],
    )
    def test_aggregator_normalizes_and_accepts_any_value_expression(
        self, build, expected_operator, expected_column
    ):
        """The operator normalizes, and ``Agg.column`` is a full expression.

        A ``None`` field is legal: it reduces whatever the other coordinates
        address, such as a whole layer. The aliased is checked in the following
        test. A reduction is a predicate as well as a
        value, so every one of these composes with ``&``.
        """
        reduction = agg(*build)
        assert reduction.operator == expected_operator
        assert reduction.column == col(expected_column)
        #
        combined = reduction & where(field="score", value=1)
        assert isinstance(combined, Join)
        assert Select(where=combined).where == combined


class TestSelectConstruction:
    """The plan node holds a projection, a filter, and a grouping."""

    @pytest.mark.parametrize(
        "reduction",
        [
            pytest.param(None, id="no-agg-projects-the-column"),
            pytest.param(AggregateOperator.MEAN, id="agg-replaces-the-column"),
            pytest.param(
                ("score", AggregateOperator.MEAN), id="a-prebuilt-agg-passes-through"
            ),
        ],
    )
    def test_agg_is_projected_rather_than_flagged(self, reduction):
        """``agg=`` replaces the projected column instead of sitting beside it.

        ``SELECT mean(x)`` rather than ``SELECT x`` plus an aggregation flag.
        A caller already holding the reduction may supply it whole.
        """
        if reduction is None:
            expected = col("score")
        else:
            expected = Agg(column=col("score"), operator=AggregateOperator.MEAN)
        #
        if isinstance(reduction, tuple):
            reduction = agg(*reduction)
        #
        plan = select(field="score", agg=reduction)
        assert plan.column == (expected,)

    def test_value_builds_the_filter(self):
        """A built predicate is the filter itself."""
        plan = select(field="group", value=["A", "B"])
        expected = Where(column=col("group"), value=["A", "B"], operator="in")
        assert plan.where == expected

    def test_value_supplies_the_filter(self):
        """A literal becomes a comparison; a built predicate is the filter itself.

        Wrapping a ``Join`` in ``Where(value=<Join>)`` creates a multi-clause filter.
        The filter produced is what the user requested.
        """
        plan = select(
            field="a",
            value=and_(where(field="a", value=1), where(field="b", value=2)),
        )
        expected = and_(where(field="a", value=1), where(field="b", value=2))
        assert plan.where.value == expected

    def test_column_with_condition_becomes_column_and_where(self):
        """A column with a condition is split into a projection and a filter."""
        s = select(column={"score": 5})
        assert s.column == (col("score"),)
        assert s.where == Where(column=col("score"), value=5, operator="eq")


class TestWhereConstruction:
    """Comparisons canonicalize their operator and value on construction."""

    def test_where_function_canonicalizes_the_operator_value_and_column(self):
        """Where can be constructed with a field."""
        clause = where(field="gene", value=0, operator="in", table_key="var")
        assert clause.column == col(field="gene", table_key="var")
        assert clause.operator == Operator.IN
        assert clause.value == [0]
        assert clause.is_noop() is False

    def test_rejects_config_renaming_its_own_key_awkward_shapes(self):
        """Construction rejects unknown keys, unknown operators, and bad arity.

        Should reject a config that renames, tries to imply alongside field
        input arguments, or supplies a flat key.
        """
        # a nested field with a flat alias is ambiguous
        with pytest.raises(ValidationError, match="received both a named"):
            select(where={"score": {"field": "other", "value": 1}})
        # a flat alias cannot be used alongside column fields
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            select(where={"field": "score", "value": 2, "group": "A"})
        # misspelled keys are extra keys, not a column name.
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            select(where={"field": "score", "tabel_key": "obs"})
        # if either primary key is a column field, all fields are read as a single
        # column, so a nested field is an extra key.
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            select(
                where={
                    "layer_name": "raw",
                    "score": {"layer_name": "normalized", "value": 2},
                }
            )
        # column field cannot be used alongside a field alias
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            select(where={"layer_name": "raw", "phenotype": "CD8"})


class TestParseSelectWhere:
    """Single-entry inputs."""

    def test_field_name_is_an_unconstrained_predicate(self):
        """A bare field name names a column without filtering it."""
        out = select(where="phenotype")
        assert out.where.column == col("phenotype")
        assert out.where.is_noop() is True
        #
        out = select(where=col("phenotype", table_key="obs"))
        assert out.where.column.table_key == "obs"
        assert out.where.is_noop() is True

    def test_built_predicates_where_pass_through_untouched(self):
        """Already-built predicates are returned as-is."""
        raw = where(field="a", value=1)
        assert select(where=raw).where is raw

    def test_built_predicates_joined_become_values_in_where(self):
        """Already-built predicates are added as value fields in the where clause."""
        raw = and_(where(field="a", value=1), where(field="b", value=2))
        assert select(where={"score:": raw}).where.value is raw

    def test_built_predicates_aggregated_pass_through_untouched(self):
        """Already-built predicates are returned as-is."""
        raw = where("score", agg("a", AggregateOperator.ANY))
        assert select(where=raw).where == raw

    @pytest.mark.parametrize(
        ("raw", "operator", "value", "expected_column"),
        [
            ({"phenotype": ["CD8", "Treg"]}, Operator.IN, ["CD8", "Treg"], "phenotype"),
            ({"phenotype": "CD8"}, Operator.EQ, "CD8", "phenotype"),
            ({"phenotype": None}, Operator.EQ, None, "phenotype"),
            ({"score": {"value": 2, "operator": "gt"}}, Operator.GT, 2, "score"),
            ({"score": {"field": "score", "value": 2}}, Operator.EQ, 2, "score"),
        ],
        ids=[
            "sequence-implies-in",
            "scalar-implies-eq",
            "none-is-unconstrained",
            "nested-config",
            "nested-config-restating-its-field",
        ],
    )
    def test_entry_builds_one_comparison(self, raw, operator, value, expected_column):
        """Each single-field shape names its column and infers its comparison.

        Column-addressing keys reach the column, not the comparison, whichever
        of the two ways the field is named.
        """
        out = select(where=raw).where
        assert out.column == col(expected_column)
        assert out.operator == operator
        assert out.value == value

    def test_entry_builds_one_comparison_from_named_keys(self):
        """Each single-field shape names its column and infers its comparison.

        Column-addressing keys reach the column, not the comparison, whichever
        of the two ways the field is named.
        """
        raw = ({"field": "gene", "value": "A", "table_key": "var", "layer_name": "raw"},)
        operator = Operator.EQ
        value = "A"
        expected_column = col("gene", table_key="var", layer_name="raw")
        out = select(where=raw).where
        assert out.column == expected_column
        assert out.operator == operator
        assert out.value == value

    def test_rejects_an_unsupported_entry_type(self):
        """A non-string, non-mapping, non-sequence entry is a mistake."""
        with pytest.raises(TypeError, match="Expected a string, mapping"):
            select(column=123)


class TestParseWhereLogicalGroups:
    """Explicit ``and``/``or``/``not``/``xor`` groupings."""

    @pytest.mark.parametrize(
        ("raw", "expected", "operand_operators"),
        [
            ({"and": [{"a": 1}, {"b": 2}]}, LogicalOperator.AND, (None, None)),
            ({"or": [{"a": 1}, {"b": 2}]}, LogicalOperator.OR, (None, None)),
            ({"xor": [{"a": 1}, {"b": 2}]}, LogicalOperator.XOR, (None, None)),
            (
                {"and": [{"a": 1}, {"or": [{"b": 2}, {"c": 3}]}]},
                LogicalOperator.AND,
                (None, LogicalOperator.OR),
            ),
        ],
        ids=["and", "or", "xor", "groupings-nest-to-any-depth"],
    )
    def test_groupings_combine_their_operands(self, raw, expected, operand_operators):
        """A logical key groups its contents; a bare sequence is an alternative.

        Input shapes may be mixed within one sequence -- a bare name, a mapping
        and an already-built predicate all normalize before combining.
        """
        out = select(where=raw).where
        assert out.operator == expected
        assert (
            tuple(
                (operand.operator if isinstance(operand, Join) else None)
                for operand in out.operands
            )
            == operand_operators
        )

    def test_groupings_combine_their_operands_sequences_of_mixed_shapes_as_or(self):
        """A logical key groups its contents; a bare sequence is an alternative.

        Input shapes may be mixed within one sequence -- a bare name, a mapping
        and an already-built predicate all normalize before combining.
        """
        raw = ["a", {"b": 2}, where(field="c", value=3)]
        expected = LogicalOperator.OR
        operand_operators = (None, None, None)
        out = select(where=raw).where
        assert out.operator == expected
        assert (
            tuple(
                (operand.operator if isinstance(operand, Join) else None)
                for operand in out.operands
            )
            == operand_operators
        )

    def test_one_operand_behavior(self):
        """A single operand is returned as-is, not wrapped in a Join."""
        # ``not`` inverts a single predicate.
        selected = select(where={"not": {"a": 1}})
        out = selected.where
        assert out.operator == LogicalOperator.NOT
        assert len(out.operands) == 1
        # single and returns the operand itself, not a Join.
        out = select(where={"and": [{"a": 1}]}).where
        assert not isinstance(out, Join)
        assert out.column == col("a")
        # sequence of one and returns the operand itself, not a Join.
        out = select(where=[{"a": 1}]).where
        assert not isinstance(out, Join)
        assert out.column == col("a")
        # none entries are dropped
        selected = select(where=[{"a": 1}, None])
        out = selected.where
        assert not isinstance(out, Join)
        assert out.column == col("a")
        #
        out = select(where=col("a")).where
        assert not isinstance(out, Join)
        assert out.column == col("a")

    def test_a_field_named_like_an_operator_still_groups(self):
        """A single logical key is always read as a grouping.

        Documented consequence: a column literally named ``and`` must be
        addressed through the flat ``{"field": "and"}`` form.
        """
        assert select(where={"field": "and", "value": 1}).where.column == col("and")


class TestParseColumn:
    """Projection lists name what to select, not what to filter."""

    def test_projection_shapes_name_column(self):
        """Names, sequences and empty inputs all resolve to a column tuple."""
        assert select(column="phenotype").column == (col("phenotype"),)
        assert select(column=["a", "b"]).column == (col("a"), col("b"))
        # A non-mapping value of None is ignored; the key is the column.
        assert select(column={"score": None}).column == (col("score"),)

    def test_built_projections_pass_through(self):
        """Columns, aggregations and aliases are all valid projections."""
        built = agg("a")
        assert select(column=built).column == (built,)
        built = agg("a", AggregateOperator.MEAN)
        assert select(column=built).column == (built,)
        built = agg("a", AggregateOperator.MEAN).alias("s")
        assert select(column=built).column == (built,)

    def test_mapping_value_adds_a_filter_and_a_column(self):
        """A mapping value configures the column instead of comparing against it.

        The same input in the filter position would become a comparison with no column;
        this is the one place the two positions read an identical shape differently.
        """
        built = select(column={"score": {"table_key": "var", "value": [1, 2]}})
        assert built.column == (col("score", table_key="var"),)
        assert built.where == where(field="score", table_key="var", value=[1, 2])

    def test_agg_key_wraps_the_column(self):
        """``agg`` in a column config projects a reduction.

        The flat form below is the other spelling: a column addressed through a
        ``field`` key rather than through the mapping key.
        """
        (projection,) = select(column={"score": {"agg": "mean"}}).column
        assert isinstance(projection, Agg)
        assert projection.operator == AggregateOperator.MEAN
        assert projection.column == col("score")
        #
        assert select(column={"field": "gene", "table_key": "var"}).column == (
            col("gene", table_key="var"),
        )

    def test_a_sequence_of_sequences_in_a_column_is_not_allowed(self):
        """A sequence of sequences in a column is not allowed."""
        with pytest.raises(TypeError, match="a string, mapping, or list/tuple"):
            select(column=[["a"], ["b", "c"]])


class TestPlanSerialization:
    """A plan must survive a round-trip to be handed to another process."""

    @pytest.mark.parametrize(
        "raw",
        [
            ({"where": "phenotype"}),
            ({"where": {"immune": True, "phenotype": "CD8"}}),
            ({"where": {"and": [{"a": 1}, {"not": {"b": 2}}]}}),
            ({"where": {"layer_name": "X", "agg": "mean", "value": 5}}),
            ({"column": ["a", {"score": {"agg": "mean"}}], "groupby": "phenotype"}),
        ],
        ids=[
            "unconstrained-where",
            "sibling-and",
            "nested-join-with-not",
            "aggregated-comparison-widen-left-side",
            "projection-with-agg-and-groupby",
        ],
    )
    def test_json_round_trip_preserves_the_tree(self, raw):
        """Whatever the parser builds must survive a serialization boundary.

        The ``kind`` discriminators are what reconstruct subclasses rather than
        the base model, so this is also the assertion that parser output is
        ordinary IR: every node revalidates in the union its clause declares.
        """
        plan = select(**raw)
        assert Select.model_validate_json(plan.model_dump_json()) == plan

    def test_json_round_trip_preserves_the_tree_with_alias(self):
        """Whatever the parser builds must survive a serialization boundary.

        The ``kind`` discriminators are what reconstruct subclasses rather than
        the base model, so this is also the assertion that parser output is
        ordinary IR: every node revalidates in the union its clause declares.
        """
        raw = {
            "column": col("score").alias("s"),
            "where": {
                "or": [
                    {"group": "A"},
                    {"score": {"value": [1, 2], "operator": "between"}},
                ]
            },
        }
        plan = select(**raw)
        assert Select.model_validate_json(plan.model_dump_json()) == plan


class TestFlatConfigDisambiguation:
    """Telling a column *configuration* from a mapping that *names* column.

    ``{"layer_name": "raw"}`` addresses one column; ``{"phenotype": "CD8"}``
    names one and gives it a value. They are distinguished by whether every key
    is a recognized addressing key, which is unambiguous only when the mapping
    is entirely one or entirely the other.
    """

    @pytest.mark.parametrize(
        ("raw", "expected_value", "expected_operator"),
        [
            pytest.param({"layer_name": "raw"}, None, Operator.EQ, id="addressing-only"),
            pytest.param(
                {"layer_name": "raw", "value": 1, "operator": "gt"},
                1,
                Operator.GT,
                id="addressing-plus-comparison",
            ),
        ],
    )
    def test_addressing_keys_configure_a_column(self, raw, expected_value, expected_operator):
        """A mapping of only addressing keys describes one column.

        Value and operator are addressing keys too, not field names, so a
        comparison may ride along without turning either into a column.
        """
        out = select(where=raw).where
        assert out.column.layer_name == "raw"
        assert out.column.field is None
        assert (out.value, out.operator) == (expected_value, expected_operator)

    def test_the_same_rules_apply_to_projections(self):
        """The projection position disambiguates and shares context identically."""
        (configured,) = select(column={"layer_name": "raw"}).column
        (named,) = select(column={"phenotype": {}}).column
        assert (configured.field, configured.layer_name) == (None, "raw")
        assert named.field == "phenotype"
        #
        out = select(
            column={
                "gene_id": {"table_key": "var"},
                "feature_type": {"table_key": "var"},
            }
        ).column
        assert {column.field for column in out} == {"gene_id", "feature_type"}
        assert {column.table_key for column in out} == {"var"}


class TestAggregatedComparisons:
    """``agg`` in a flat configuration reduces before comparing."""

    def test_agg_reduces_the_left_side_of_a_comparison(self):
        """``mean(X) > 5`` compares the reduction, not the raw values."""
        raw = {"layer_name": "X", "agg": "mean", "operator": "gt", "value": 5}
        expected_column = Agg(column=col(layer_name="X"), operator=AggregateOperator.MEAN)
        out = select(where=raw).where
        assert out.column == expected_column
        assert (out.operator, out.value) == (Operator.GT, 5)

    def test_agg_reduces_the_left_side_of_a_comparison_reduction_is_opt_in(self):
        """``mean(X) > 5`` compares the reduction, not the raw values."""
        raw = {"layer_name": "X", "operator": "gt", "value": 5}
        expected_column = col(layer_name="X")
        out = select(where=raw).where
        assert out.column == expected_column
        assert (out.operator, out.value) == (Operator.GT, 5)

    def test_a_projected_reduction_matches_a_filtered_one(self):
        """The same reduction node serves as a projection or a filter's left side.

        What differs is the clause it lands in, not the node.
        """
        (projection,) = select(column={"field": "score", "agg": "mean"}).column
        predicate = select(where={"field": "score", "agg": "mean", "value": 5})
        assert isinstance(projection, Agg)
        assert isinstance(predicate.where.column, Agg)
        assert projection == predicate.where.column
