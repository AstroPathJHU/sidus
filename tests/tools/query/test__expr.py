"""Tests for the query expression IR in ``sidus.tools.query._expr``.

Node construction and validation only -- no evaluation.

Every class from ``TestParseSelectWhere`` down covers the parsers --
``Select.parse`` and the ``_parse_*`` clause helpers -- which build the IR from
the raw grammar users write. Every input shape is exercised there, including
the degenerate ones (empty mappings, single-element sequences, sibling keys)
that would otherwise trip the arity checks on ``Join``.
"""

import numpy as np
import pytest
from pydantic import ValidationError

from sidus.tools.query._constructs import agg, and_, col, where
from sidus.tools.query._expr import Agg, Alias, Join, Select, Where
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator


class TestJoinConstruction:
    """Predicates combine into joins, whose arity the operator decides."""

    def test_builds_join_expressions(self):
        """A join keeps the operator it was given and its operands in order.

        Construction only -- nothing is evaluated here, so no mask exists. The
        unary ``not`` is built with one operand and the rest with two, which is
        what their arity checks require.
        """
        for join in ("and", "or", "xor", "not"):
            operands = [Where(value=2), Where(value=2)] if join != "not" else [Where(value=2)]
            out = Join(operator=join, operands=operands)
            assert out.operator == LogicalOperator(join)
            assert out.operands == tuple(operands)

    @pytest.mark.parametrize(
        ("operator", "operands", "expected"),
        [
            (("not",), 2, "requires exactly one operand"),
            (("and", "or"), 1, "requires at least two operands"),
        ],
    )
    def test_raises_when_invalid_operand_counts(self, operator, operands, expected):
        """Operand arity is validated against the logical operator."""
        for op in operator:
            with pytest.raises(ValidationError, match=expected):
                Join(operator=op, operands=[Where(value=2)] * operands)

    def test_raises_typeerror_when_predicate_truth_testing(self):
        """A bare ``and``/``or`` on a predicate is a mistake, not a mask."""
        with pytest.raises(TypeError, match="Use &"):
            bool(where(field="a", value=1))


class TestWhereConstruction:
    """Comparisons canonicalize their operator and value on construction."""

    @pytest.mark.parametrize(
        ("build", "expected_operator", "expected_value", "expected_column"),
        [
            ({"value": ["CD8"]}, Operator.IN, ["CD8"], None),
            ({"value": ["CD8"], "operator": "eq"}, Operator.EQ, "CD8", None),
            ({"value": "CD8", "operator": "in"}, Operator.IN, ["CD8"], None),
            ({"value": 2}, Operator.EQ, 2, None),
            ({"value": 0, "operator": "in"}, Operator.IN, [0], None),
        ],
        ids=[
            "bare-sequence-implies-in",
            "one-item-sequence-with-eq-unwraps",
            "scalar-with-in-wraps",
            "scalar-implies-eq",
            "falsy-value-is-a-constraint-model",
        ],
    )
    def test_canonicalizes_the_operator_value_and_column(
        self,
        build,
        expected_operator,
        expected_value,
        expected_column,
    ):
        """Operator and value are coerced to their expected types when not explicit.

        The last two rows are a regression: the previous implementation read
        ``value or self.value`` and resolved the operator through the class, so
        ``0`` raised ``AttributeError`` during validation. Both entry points are
        covered because the factory reconciles its own keywords before handing
        them to the model, and it is also where ``**kwargs`` become the column's
        coordinates.
        """
        clause = Where(**build)
        assert clause.operator == expected_operator
        assert clause.value == expected_value
        assert clause.is_noop() is False
        assert clause.column == col(expected_column)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, True),
            ("*", True),
            ("CD8", False),
            (0, False),
            ([[np.array([1, 2])]], False),
        ],
    )
    def test_is_noop_identifies_unconstrained_values(self, value, expected):
        """``None`` and the wildcard are no-ops; any other value constrains.

        The nested-array case is the reason the wildcard test is a string
        comparison: an array operand compares element-wise, and the result of
        that has no truth value.
        """
        assert Where(value=value).is_noop() is expected

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            ({"value": "CD8", "unknown": True}, "Extra inputs are not permitted"),
            ({"value": "CD8", "operator": "not"}, "Invalid query operator 'not'"),
            ({"value": ["CD8", "CD4"], "operator": "eq"}, "a single scalar value"),
            ({"value": "high", "operator": "gt"}, "a single numeric value"),
            ({"value": "1,2", "operator": "between"}, "sequence of two"),
            ({"value": [1, 2, 3], "operator": "between"}, "sequence of two"),
        ],
        ids=[
            "unknown-key",
            "unknown-operator",
            "eq-wants-a-scalar",
            "gt-wants-a-number",
            "between-wants-a-sequence",
            "between-wants-exactly-two",
        ],
    )
    def test_rejects_an_invalid_operator_or_value_shape(self, build, expected):
        """Construction rejects unknown keys, unknown operators, and bad arity.

        Most of these are value shapes rather than operators: ``eq``/``ne``
        want a scalar, the numerical operators want a number, and ``between``
        wants exactly two numbers.
        """
        with pytest.raises(ValidationError, match=expected):
            Where(**build)

    def test_rejects_config_renaming_its_own_key_awkward_shapes(self):
        """Construction rejects unknown keys, unknown operators, and bad arity.

        Should reject a config that renames, tries to imply alongside field
        input arguments, or supplies a flat key.
        """
        with pytest.raises(ValidationError, match="received both a named"):
            Select.parse({"where": {"score": {"field": "other", "value": 1}}})
        #
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            Select.parse({"where": {"field": "score", "value": 2, "group": "A"}})
        #
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            Select.parse({"where": {"field": "score", "tabel_key": "obs"}})

        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            Select.parse(
                {
                    "where": {
                        "layer_name": "raw",
                        "score": {"layer_name": "normalized", "value": 2},
                    }
                }
            )

        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            Select.parse({"where": {"layer_name": "raw", "phenotype": "CD8"}})


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    def test_aggregator_normalizes_and_alias(self):
        """The operator normalizes, and ``Agg.column`` is a full expression.

        The aliased row is also where ``Expr.alias`` is pinned. It must bind
        the name it was given to the expression it was called on. A reduction
        is a predicate as well as a value, so it composes with ``&``.
        """
        reduction = Agg(column=col("score").alias("s"), operator="mean")
        expected_operator = AggregateOperator("mean")
        expected_column = Alias(expression=col("score"), name="s")
        assert reduction.operator == expected_operator
        assert reduction.column == expected_column
        #
        combined = reduction & where(field="score", value=1)
        assert isinstance(combined, Join)
        assert Select(where=combined).where == combined


class TestSelectConstruction:
    """The plan node holds a projection, a filter, and a grouping."""

    def test_empty_select_is_falsy_and_rejects_a_bare_column_as_a_filter(self):
        """A default Select projects nothing, and ``where`` must be a predicate.

        A bare column has no truth value, so it cannot stand in for a filter --
        the discriminated union is what refuses it.
        """
        plan = Select()
        assert (plan.columns, plan.where, plan.groupby) == ((), None, ())
        with pytest.raises(ValidationError):
            Select(where=col("group"))


class TestParseSelectWhere:
    """Single-entry inputs."""

    def test_none_or_empty_constrains_nothing(self):
        """``None`` is the absence of a filter."""
        assert Select.parse(None).where is None
        # An empty list is the same as no filter.
        assert Select.parse([]).where is None
        # An empty mapping is the same as no filter.
        assert Select.parse({"where": {}}).where is None

    def test_field_name_is_an_unconstrained_predicate(self):
        """A bare field name names a column without filtering it."""
        out = Select.parse("phenotype")
        assert out.where.column == col("phenotype")
        assert out.where.is_noop() is True
        #
        out = Select.parse(col("phenotype", table_key="obs"))
        assert out.where.column.table_key == "obs"
        assert out.where.is_noop() is True

    def test_built_predicates_where_pass_through_untouched(self):
        """Already-built predicates are returned as-is, bare or under a field key."""
        raw = where(field="a", value=1)
        assert Select.parse({"where": {"score": raw}}).where is raw

    def test_built_predicates_joined_pass_through_untouched(self):
        """Already-built predicates are returned as-is, bare or under a field key."""
        raw = and_(where(field="a", value=1), where(field="b", value=2))
        assert Select.parse({"where": {"score": raw}}).where is raw

    def test_built_predicates_aggregated_pass_through_untouched(self):
        """Already-built predicates are returned as-is, bare or under a field key."""
        raw = agg("a", AggregateOperator.ANY)
        assert Select.parse({"where": {"score": raw}}).where is raw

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
        out = Select.parse({"where": raw}).where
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
        out = Select.parse({"where": raw}).where
        assert out.column == expected_column
        assert out.operator == operator
        assert out.value == value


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
        out = Select.parse({"where": raw}).where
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
        out = Select.parse({"where": raw}).where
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
        selected = Select.parse({"where": {"not": {"a": 1}}})
        out = selected.where
        assert out.operator == LogicalOperator.NOT
        assert len(out.operands) == 1
        # single and returns the operand itself, not a Join.
        out = Select.parse({"where": {"and": [{"a": 1}]}}).where
        assert not isinstance(out, Join)
        assert out.column == col("a")
        # sequence of one and returns the operand itself, not a Join.
        out = Select.parse({"where": [{"a": 1}]}).where
        assert not isinstance(out, Join)
        assert out.column == col("a")
        # none entries are dropped
        selected = Select.parse({"where": [{"a": 1}, None]})
        out = selected.where
        assert not isinstance(out, Join)
        assert out.column == col("a")
        #
        out = Select.parse({"where": col("a")}).where
        assert not isinstance(out, Join)
        assert out.column == col("a")

    def test_a_field_named_like_an_operator_still_groups(self):
        """A single logical key is always read as a grouping.

        Documented consequence: a column literally named ``and`` must be
        addressed through the flat ``{"field": "and"}`` form.
        """
        assert Select.parse({"where": {"field": "and", "value": 1}}).where.column == col("and")


class TestParseColumns:
    """Projection lists name what to select, not what to filter."""

    def test_projection_shapes_name_columns(self):
        """Names, sequences and empty inputs all resolve to a column tuple."""
        assert Select.parse({"columns": "phenotype"}).columns == (col("phenotype"),)
        assert Select.parse({"columns": ["a", "b"]}).columns == (col("a"), col("b"))
        # A non-mapping value is ignored; the key is the column.
        assert Select.parse({"columns": {"score": None}}).columns == (col("score"),)
        # Sequences of sequences flatten in order.
        assert Select.parse({"columns": [["a"], ["b", "c"]]}).columns == (
            col("a"),
            col("b"),
            col("c"),
        )
        # No projection is empty, not a one-item tuple holding None.
        assert Select.parse({"columns": None}).columns == ()
        assert Select.parse({"columns": []}).columns == ()
        assert Select.parse({"columns": {}}).columns == ()

    @pytest.mark.parametrize(
        ("func", "params"),
        [
            (col, ("a",)),
            (agg, ("a", AggregateOperator.MEAN)),
        ],
        ids=("column", "agg"),
    )
    def test_built_projections_pass_through(self, func, params):
        """Columns, aggregations and aliases are all valid projections."""
        built = func(*params)
        assert Select.parse({"columns": built}).columns == (built,)

    def test_aliases_are_preserved_in_the_projection(self):
        """An alias is a projection, not a filter, so it is preserved as-is."""
        built = agg("a", AggregateOperator.MEAN).alias("s")
        assert Select.parse({"columns": built}).columns == (built,)

    def test_mapping_value_configures_rather_than_filters(self):
        """A mapping value configures the column instead of comparing against it.

        The same input in the filter position would become a comparison; this
        is the one place the two positions read an identical shape differently.
        """
        assert Select.parse({"columns": {"gene": {"table_key": "var"}}}).columns == (
            col("gene", table_key="var"),
        )

    def test_agg_key_wraps_the_column(self):
        """``agg`` in a column config projects a reduction.

        The flat form below is the other spelling: a column addressed through a
        ``field`` key rather than through the mapping key.
        """
        (projection,) = Select.parse({"columns": {"score": {"agg": "mean"}}}).columns
        assert isinstance(projection, Agg)
        assert projection.operator == AggregateOperator.MEAN
        assert projection.column == col("score")
        #
        assert Select.parse({"columns": {"field": "gene", "table_key": "var"}}).columns == (
            col("gene", table_key="var"),
        )

    def test_a_built_select_contributes_the_clause_it_is_read_as(self):
        """A built plan nested in a clause hands over that clause's field.

        Passed whole to ``parse`` it is returned untouched; nested inside a
        clause key, each position takes the matching field off it -- which is
        how ``Query(column=Query(...))`` narrows a query to one clause.
        """
        plan = Select(
            columns=(col("a"), col("b")),
            where=where(field="w", value=1),
            groupby=(col("g"),),
        )
        assert Select.parse(plan) is plan
        assert Select.parse({"columns": plan}).columns == (col("a"), col("b"))
        assert Select.parse({"where": plan}).where == plan.where
        assert Select.parse({"groupby": plan}).groupby == (col("g"),)


class TestPlanSerialization:
    """A plan must survive a round-trip to be handed to another process."""

    @pytest.mark.parametrize(
        "raw",
        [
            ({"where": "phenotype"}),
            ({"where": {"immune": True, "phenotype": "CD8"}}),
            ({"where": {"and": [{"a": 1}, {"not": {"b": 2}}]}}),
            ({"where": {"layer_name": "X", "agg": "mean", "value": 5}}),
            ({"columns": ["a", {"score": {"agg": "mean"}}], "groupby": "phenotype"}),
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
        plan = Select.parse(raw)
        assert Select.model_validate_json(plan.model_dump_json()) == plan

    def test_json_round_trip_preserves_the_tree_with_alias(self):
        """Whatever the parser builds must survive a serialization boundary.

        The ``kind`` discriminators are what reconstruct subclasses rather than
        the base model, so this is also the assertion that parser output is
        ordinary IR: every node revalidates in the union its clause declares.
        """
        raw = {
            "columns": col("score").alias("s"),
            "where": {
                "or": [
                    {"group": "A"},
                    {"score": {"value": [1, 2], "operator": "between"}},
                ]
            },
        }
        plan = Select.parse(raw)
        assert Select.model_validate_json(plan.model_dump_json()) == plan


class TestFlatConfigDisambiguation:
    """Telling a column *configuration* from a mapping that *names* columns.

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
        out = Select.parse({"where": raw}).where
        assert out.column.layer_name == "raw"
        assert out.column.field is None
        assert (out.value, out.operator) == (expected_value, expected_operator)

    def test_the_same_rules_apply_to_projections(self):
        """The projection position disambiguates and shares context identically."""
        (configured,) = Select.parse({"columns": {"layer_name": "raw"}}).columns
        (named,) = Select.parse({"columns": {"phenotype": {}}}).columns
        assert (configured.field, configured.layer_name) == (None, "raw")
        assert named.field == "phenotype"
        #
        out = Select.parse(
            {
                "columns": {
                    "gene_id": {"table_key": "var"},
                    "feature_type": {"table_key": "var"},
                }
            }
        ).columns
        assert {column.field for column in out} == {"gene_id", "feature_type"}
        assert {column.table_key for column in out} == {"var"}


class TestAggregatedComparisons:
    """``agg`` in a flat configuration reduces before comparing."""

    def test_agg_reduces_the_left_side_of_a_comparison(self):
        """``mean(X) > 5`` compares the reduction, not the raw values."""
        raw = {"layer_name": "X", "agg": "mean", "operator": "gt", "value": 5}
        expected_column = Agg(column=col(layer_name="X"), operator=AggregateOperator.MEAN)
        out = Select.parse({"where": raw}).where
        assert out.column == expected_column
        assert (out.operator, out.value) == (Operator.GT, 5)

    def test_agg_reduces_the_left_side_of_a_comparison_reduction_is_opt_in(self):
        """``mean(X) > 5`` compares the reduction, not the raw values."""
        raw = {"layer_name": "X", "operator": "gt", "value": 5}
        expected_column = col(layer_name="X")
        out = Select.parse({"where": raw}).where
        assert out.column == expected_column
        assert (out.operator, out.value) == (Operator.GT, 5)

    def test_a_projected_reduction_matches_a_filtered_one(self):
        """The same reduction node serves as a projection or a filter's left side.

        What differs is the clause it lands in, not the node.
        """
        (projection,) = Select.parse({"columns": {"field": "score", "agg": "mean"}}).columns
        predicate = Select.parse({"where": {"field": "score", "agg": "mean", "value": 5}})
        assert isinstance(projection, Agg)
        assert isinstance(predicate.where.column, Agg)
        assert projection == predicate.where.column


class TestInputCoercion:
    """Both entry points share one normalization pass but accept different nodes.

    An expression valid in one position is not automatically valid in the
    other, and the shared pass must not blur that.
    """

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param({"where": 123}, id="filter-position"),
            pytest.param({"columns": 123}, id="projection-position"),
            pytest.param({"columns": {"score": 5}}, id="projection-entry-value"),
        ],
    )
    def test_rejects_an_unsupported_entry_type(self, raw):
        """A non-string, non-mapping, non-sequence entry is a mistake.

        In the projection position a plain value is rejected rather than read
        as a comparison, which is what the filter position would do with it.
        """
        with pytest.raises(TypeError, match="Expected a string, mapping"):
            Select.parse(raw)

    def test_a_node_is_rejected_by_the_position_that_cannot_use_it(self):
        """An alias names a value; a comparison produces a mask.

        Neither can stand in for the other, and the message names the position
        rather than the accepted input shapes: the caller passed a built node,
        so "pass a string or mapping" would point them the wrong way.
        """
        raw = {"where": col("a").alias("x")}
        with pytest.raises(TypeError, match="alias expression cannot be used as a where"):
            Select.parse(raw)
        raw = {"where": {"score": col("a").alias("x")}}
        with pytest.raises(TypeError, match="alias expression cannot be used as a where"):
            Select.parse(raw)
        raw = {"column": {"score": where(field="a", value=1)}}
        with pytest.raises(TypeError, match="where expression cannot be used as a column"):
            Select.parse(raw)
