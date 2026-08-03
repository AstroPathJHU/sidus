"""Tests for the query expression IR in ``sidus.tools.query._expr``.

Node construction and validation only -- no evaluation. Structural guarantees
about the IR as a whole (backend neutrality, compiler completeness,
serialization) live in ``test__boundaries.py``.

Every class from ``TestParseWhereScalars`` down covers the parsers --
``Select.parse_where`` and ``Select.parse_columns`` -- which build the IR from
the loose grammar users write. Every input shape is exercised there, including
the degenerate ones (empty mappings, single-element sequences, sibling keys)
that would otherwise trip the arity checks on ``Join``.
"""

import numpy as np
import pytest
from pydantic import ValidationError

from sidus.tools.query._expr import (
    Agg,
    Alias,
    Column,
    Join,
    Select,
    Where,
    agg,
    and_,
    col,
    not_,
    or_,
    select,
    where,
)
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator


class TestWhereConstruction:
    """Comparisons canonicalize their operator and value on construction."""

    @pytest.mark.parametrize(
        ("value", "operator", "expected_operator", "expected_value"),
        [
            pytest.param(["CD8"], None, Operator.IN, ["CD8"], id="bare-sequence-implies-in"),
            pytest.param(["CD8"], "eq", Operator.EQ, "CD8", id="one-item-sequence-with-eq"),
            pytest.param("CD8", "in", Operator.IN, ["CD8"], id="scalar-with-in"),
            pytest.param(2, None, Operator.EQ, 2, id="scalar-implies-eq"),
            pytest.param(2, "eq", Operator.EQ, 2, id="eq"),
            pytest.param(2, "ne", Operator.NE, 2, id="ne"),
            pytest.param(2, "gt", Operator.GT, 2, id="gt"),
            pytest.param(2, "ge", Operator.GE, 2, id="ge"),
            pytest.param(2, "lt", Operator.LT, 2, id="lt"),
            pytest.param(2, "le", Operator.LE, 2, id="le"),
            pytest.param([1, 3], "in", Operator.IN, [1, 3], id="in"),
            pytest.param([1, 3], "not_in", Operator.NOT_IN, [1, 3], id="not_in"),
            pytest.param([1, 2], "between", Operator.BETWEEN, [1, 2], id="between"),
        ],
    )
    def test_canonicalizes_operator_and_value(
        self, value, operator, expected_operator, expected_value
    ):
        """Every operator constructs, reconciling sequence-ness with its arity."""
        clause = Where(value=value, operator=operator)
        assert clause.operator == expected_operator
        assert clause.value == expected_value

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, True), ("*", True), ("CD8", False), ([[np.array([1, 2])]], False)],
    )
    def test_is_noop_identifies_unconstrained_values(self, value, expected):
        """``None`` and the wildcard are no-ops; any other value constrains.

        The nested-array case is the reason the wildcard test is a string
        comparison: an array operand compares element-wise, and the result of
        that has no truth value.
        """
        assert Where(value=value).is_noop() is expected

    @pytest.mark.parametrize(
        "build",
        [
            pytest.param(lambda: Where(value=0, operator="in"), id="model"),
            pytest.param(lambda: where(field="score", value=0, operator="in"), id="factory"),
        ],
    )
    def test_falsy_value_is_a_constraint_not_a_noop(self, build):
        """A falsy-but-real value is a constraint, through either entry point.

        Regression: the previous implementation read ``value or self.value``
        and resolved the operator through the class, so ``0`` raised
        ``AttributeError`` during validation.
        """
        clause = build()
        assert clause.is_noop() is False
        assert clause.value == [0]

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ({"value": "CD8", "unknown": True}, "Extra inputs are not permitted"),
            ({"value": "CD8", "operator": "not"}, "Invalid query operator 'not'"),
            ({"value": ["CD8", "CD4"], "operator": "eq"}, "a single scalar value"),
            ({"value": ["CD8", "CD4"], "operator": "ne"}, "a single scalar value"),
            ({"value": "high", "operator": "gt"}, "a single numeric value"),
            ({"value": ["CD8"], "operator": "between"}, "sequence of two"),
            ({"value": "1,2", "operator": "between"}, "sequence of two"),
            ({"value": [1], "operator": "between"}, "sequence of two"),
            ({"value": [1, 2, 3], "operator": "between"}, "sequence of two"),
        ],
    )
    def test_rejects_an_invalid_operator_or_value_shape(self, value, expected):
        """Construction rejects unknown keys, unknown operators, and bad arity.

        Most of these are value shapes rather than operators: ``eq``/``ne``
        want a scalar, the numerical operators want a number, and ``between``
        wants exactly two numbers.
        """
        with pytest.raises(ValidationError, match=expected):
            Where(**value)

    def test_factory_attaches_the_column(self):
        """``where()`` builds the column from its keyword arguments."""
        clause = where(field="gene", value="A", table_key="var")
        assert clause.column == col(field="gene", table_key="var")


class TestJoinConstruction:
    """Predicates combine into joins, whose arity the operator decides."""

    @pytest.mark.parametrize("join", ["and", "or", "xor", "not"])
    def test_builds_join_expressions(self, join):
        """A join keeps the operator it was given and its operands in order.

        Construction only -- nothing is evaluated here, so no mask exists. The
        unary ``not`` is built with one operand and the rest with two, which is
        what their arity checks require.
        """
        operands = [Where(value=2), Where(value=2)] if join != "not" else [Where(value=2)]
        out = Join(operator=join, operands=operands)
        assert out.operator == LogicalOperator(join)
        assert out.operands == tuple(operands)

    @pytest.mark.parametrize(
        ("operator", "operands", "expected"),
        [
            ("not", 2, "requires exactly one operand"),
            ("and", 1, "requires at least two operands"),
            ("or", 1, "requires at least two operands"),
        ],
    )
    def test_rejects_invalid_operand_counts(self, operator, operands, expected):
        """Operand arity is validated against the logical operator."""
        with pytest.raises(ValidationError, match=expected):
            Join(operator=operator, operands=[Where(value=2)] * operands)

    @pytest.mark.parametrize(
        ("dunder", "helper", "expected"),
        [
            pytest.param(lambda a, b: a & b, and_, LogicalOperator.AND, id="and"),
            pytest.param(lambda a, b: a | b, or_, LogicalOperator.OR, id="or"),
            pytest.param(lambda a, _: ~a, lambda a, _: not_(a), LogicalOperator.NOT, id="not"),
        ],
    )
    def test_operators_and_helpers_build_the_same_join(self, dunder, helper, expected):
        """``&``/``|``/``~`` compose predicates, and the helpers are equivalent."""
        left, right = where(field="a", value=1), where(field="b", value=2)
        assert dunder(left, right).operator == expected
        assert helper(left, right) == dunder(left, right)

    def test_predicates_reject_truth_testing(self):
        """A bare ``and``/``or`` on a predicate is a mistake, not a mask."""
        with pytest.raises(TypeError, match="Use &"):
            bool(where(field="a", value=1))

    def test_nested_joins_preserve_concrete_operand_types(self):
        """A join of joins keeps its children discriminated."""
        inner = and_(where(field="a", value=1), where(field="b", value=2))
        outer = or_(inner, where(field="c", value=3))
        assert isinstance(outer.operands[0], Join)
        assert isinstance(outer.operands[1], Where)


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    @pytest.mark.parametrize(
        ("aggregator", "column", "expected_column"),
        [
            (AggregateOperator.ALL, {"field": "a"}, "a"),
            (AggregateOperator.ANY, {"field": None}, None),
            (AggregateOperator.MEAN, {"field": "c"}, "c"),
        ],
    )
    def test_aggregator_normalizes_its_operator_and_column(
        self, aggregator, column, expected_column
    ):
        """The operator normalizes and the column keeps whatever field it named.

        A ``None`` field is legal: it reduces whatever the other coordinates
        address, such as a whole layer.
        """
        out = agg(**column, operator=aggregator)
        assert out.operator == AggregateOperator(aggregator)
        assert out.column.field == expected_column

    def test_agg_is_usable_as_a_predicate(self):
        """An ``ANY`` reduction composes with other predicates."""
        reduction = agg("group", AggregateOperator.ANY)
        combined = reduction & where(field="score", value=1)
        assert isinstance(combined, Join)
        assert Select(where=combined).where == combined

    def test_agg_accepts_an_aliased_column(self):
        """``Agg.column`` is a full expression, not only a bare column."""
        reduction = Agg(column=col("score").alias("s"), operator=AggregateOperator.MEAN)
        assert isinstance(reduction.column, Alias)

    def test_rejects_unknown_aggregator(self):
        """Unsupported reductions fail at construction."""
        with pytest.raises(ValidationError):
            agg("a", "median")


class TestAliasConstruction:
    """An alias binds any expression to an output name."""

    @pytest.mark.parametrize(
        "expression",
        [
            pytest.param(col("score"), id="column"),
            pytest.param(agg("score", AggregateOperator.MEAN), id="agg"),
        ],
    )
    def test_alias_wraps_any_expression(self, expression):
        """``Expr.alias`` binds a name to whatever it is called on."""
        aliased = expression.alias("s")
        assert isinstance(aliased, Alias)
        assert aliased.name == "s"
        assert aliased.expression == expression


class TestSelectConstruction:
    """The plan node holds a projection, a filter, and a grouping."""

    def test_empty_select_is_falsy_in_content(self):
        """A default Select projects nothing and filters nothing."""
        plan = Select()
        assert plan.columns == ()
        assert plan.where is None
        assert plan.groupby == ()

    def test_select_projects_the_aggregation_rather_than_flagging_it(self):
        """``agg=`` replaces the projected column instead of sitting beside it."""
        plan = select(field="score", agg=AggregateOperator.MEAN)
        assert len(plan.columns) == 1
        assert isinstance(plan.columns[0], Agg)
        assert plan.columns[0].column == col("score")

    def test_select_without_agg_projects_the_column(self):
        """The plain case still projects a bare column."""
        plan = select(field="score")
        assert plan.columns == (col("score"),)

    def test_select_builds_a_where_from_a_scalar_value(self):
        """A value keyword becomes a comparison on the projected column."""
        plan = select(field="group", value=["A", "B"])
        assert isinstance(plan.where, Where)
        assert plan.where.operator == Operator.IN
        assert plan.where.column == col("group")

    def test_select_accepts_a_prebuilt_predicate(self):
        """An explicit predicate is used as-is."""
        predicate = and_(where(field="a", value=1), where(field="b", value=2))
        assert select(field="a", value=predicate).where == predicate

    def test_select_rejects_a_bare_column_as_a_filter(self):
        """``where`` must be a predicate, not an arbitrary expression."""
        with pytest.raises(ValidationError):
            Select(where=col("group"))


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

    def test_rejects_unknown_fields(self):
        """Columns are strict, so typos fail loudly."""
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            Column(field="a", unknown=True)

    def test_nodes_are_frozen(self):
        """Plans are immutable, so a compiled artifact stays valid."""
        with pytest.raises(ValidationError, match="frozen"):
            col("x").field = "y"


class TestParseWhereScalars:
    """Single-entry inputs."""

    def test_none_constrains_nothing(self):
        """``None`` is the absence of a filter."""
        assert Select.parse_where(None) is None

    def test_field_name_is_an_unconstrained_predicate(self):
        """A bare field name names a column without filtering it."""
        out = Select.parse_where("phenotype")
        assert out.column == col("phenotype")
        assert out.is_noop() is True

    def test_bare_column_becomes_an_unconstrained_predicate(self):
        """A built column carries no value, so it constrains nothing."""
        out = Select.parse_where(col("phenotype", table_key="obs"))
        assert out.column.table_key == "obs"
        assert out.is_noop() is True

    @pytest.mark.parametrize(
        "built",
        [
            where(field="a", value=1),
            and_(where(field="a", value=1), where(field="b", value=2)),
            agg("a", AggregateOperator.ANY),
        ],
        ids=("where", "join", "agg"),
    )
    def test_built_predicates_pass_through_untouched(self, built):
        """Already-built predicates are returned as-is."""
        assert Select.parse_where(built) is built


class TestParseWhereMappings:
    """Mapping inputs, both flat and field-keyed."""

    @pytest.mark.parametrize(
        ("raw", "field", "operator", "value"),
        [
            pytest.param(
                {"phenotype": ["CD8", "Treg"]},
                "phenotype",
                Operator.IN,
                ["CD8", "Treg"],
                id="sequence-implies-in",
            ),
            pytest.param(
                {"phenotype": "CD8"}, "phenotype", Operator.EQ, "CD8", id="scalar-implies-eq"
            ),
            pytest.param(
                {"phenotype": None}, "phenotype", Operator.EQ, None, id="none-is-unconstrained"
            ),
            pytest.param(
                {"score": {"value": 2, "operator": "gt"}},
                "score",
                Operator.GT,
                2,
                id="nested-config",
            ),
            pytest.param(
                {"field": "score", "value": 2, "operator": "gt"},
                "score",
                Operator.GT,
                2,
                id="flat-field-key",
            ),
            pytest.param(
                {"score": {"field": "score", "value": 2}},
                "score",
                Operator.EQ,
                2,
                id="nested-config-restating-its-field",
            ),
        ],
    )
    def test_entry_builds_one_comparison(self, raw, field, operator, value):
        """Each single-field shape names its column and infers its comparison."""
        out = Select.parse_where(raw)
        assert out.column == col(field)
        assert out.operator == operator
        assert out.value == value

    def test_flat_mapping_carries_column_metadata(self):
        """Column-addressing keys reach the column, not the comparison."""
        out = Select.parse_where(
            {
                "field": "gene",
                "value": "A",
                "table_key": "var",
                "layer_name": "raw",
            }
        )
        assert out.column.table_key == "var"
        assert out.column.layer_name == "raw"

    def test_sibling_keys_combine_with_and(self):
        """Two fields in one mapping must both hold."""
        out = Select.parse_where({"immune": True, "phenotype": "CD8"})
        assert out.operator == LogicalOperator.AND
        assert {operand.column.field for operand in out.operands} == {
            "immune",
            "phenotype",
        }

    def test_rejects_a_nested_field_contradicting_its_key(self):
        """A nested ``field`` that disagrees with its key is ambiguous."""
        with pytest.raises(ValueError, match="received both"):
            Select.parse_where({"score": {"field": "other", "value": 2}})

    def test_field_mapping_to_a_built_predicate(self):
        """A field may map directly to a built predicate."""
        built = where(field="score", value=2, operator="gt")
        assert Select.parse_where({"score": built}) is built


class TestParseWhereLogicalGroups:
    """Explicit ``and``/``or``/``not``/``xor`` groupings."""

    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("and", LogicalOperator.AND),
            ("or", LogicalOperator.OR),
            ("xor", LogicalOperator.XOR),
        ],
    )
    def test_binary_groupings(self, key, expected):
        """A logical key groups its contents under that operator."""
        out = Select.parse_where({key: [{"a": 1}, {"b": 2}]})
        assert out.operator == expected
        assert len(out.operands) == 2

    def test_not_grouping_wraps_one_operand(self):
        """``not`` inverts a single predicate."""
        out = Select.parse_where({"not": {"a": 1}})
        assert out.operator == LogicalOperator.NOT
        assert len(out.operands) == 1

    def test_logical_keys_are_case_insensitive(self):
        """Config files are not required to lowercase their keys."""
        assert Select.parse_where({"AND": [{"a": 1}, {"b": 2}]}).operator == (
            LogicalOperator.AND
        )

    def test_nested_groupings(self):
        """Groupings compose to arbitrary depth."""
        out = Select.parse_where({"and": [{"a": 1}, {"or": [{"b": 2}, {"c": 3}]}]})
        assert out.operator == LogicalOperator.AND
        assert out.operands[1].operator == LogicalOperator.OR

    def test_single_item_grouping_collapses(self):
        """A one-operand AND is just that operand, not an invalid Join."""
        out = Select.parse_where({"and": [{"a": 1}]})
        assert not isinstance(out, Join)
        assert out.column == col("a")

    def test_a_field_named_like_an_operator_still_groups(self):
        """A single logical key is always read as a grouping.

        Documented consequence: a column literally named ``and`` must be
        addressed through the flat ``{"field": "and"}`` form.
        """
        assert Select.parse_where({"field": "and", "value": 1}).column == col("and")


class TestParseWhereSequences:
    """Sequence inputs combine with OR."""

    def test_sequence_combines_with_or(self):
        """Alternative entries are alternatives."""
        out = Select.parse_where([{"a": 1}, {"b": 2}])
        assert out.operator == LogicalOperator.OR
        assert len(out.operands) == 2

    def test_single_item_sequence_collapses(self):
        """One alternative is not a choice."""
        out = Select.parse_where([{"a": 1}])
        assert not isinstance(out, Join)
        assert out.column == col("a")

    def test_empty_sequence_constrains_nothing(self):
        """An empty list is the same as no filter."""
        assert Select.parse_where([]) is None

    def test_sequence_of_field_names(self):
        """A list of names is a list of unconstrained predicates."""
        out = Select.parse_where(["a", "b"])
        assert out.operator == LogicalOperator.OR
        assert all(operand.is_noop() for operand in out.operands)

    def test_mixed_entry_shapes(self):
        """Entry shapes may be mixed within one sequence."""
        out = Select.parse_where(["a", {"b": 2}, where(field="c", value=3)])
        assert len(out.operands) == 3

    def test_none_entries_are_dropped(self):
        """A None among alternatives is not an alternative."""
        out = Select.parse_where([{"a": 1}, None])
        assert not isinstance(out, Join)
        assert out.column == col("a")


class TestParseColumns:
    """Projection lists name what to select, not what to filter."""

    def test_none_projects_nothing(self):
        """No projection is empty, not a one-item tuple holding None."""
        assert not Select.parse_columns(None)

    def test_field_name(self):
        """A bare name is a column."""
        assert Select.parse_columns("phenotype") == (col("phenotype"),)

    def test_sequence_of_names(self):
        """Order is preserved."""
        assert Select.parse_columns(["a", "b"]) == (col("a"), col("b"))

    @pytest.mark.parametrize(
        "built",
        [col("a"), agg("a", AggregateOperator.MEAN), col("a").alias("x")],
        ids=("column", "agg", "alias"),
    )
    def test_built_projections_pass_through(self, built):
        """Columns, aggregations and aliases are all valid projections."""
        assert Select.parse_columns(built) == (built,)

    def test_flat_mapping_builds_a_column(self):
        """A configuration mapping addresses one column."""
        out = Select.parse_columns({"field": "gene", "table_key": "var"})
        assert out == (col("gene", table_key="var"),)

    def test_mapping_value_configures_rather_than_filters(self):
        """A mapping value configures the column instead of comparing against it.

        The same input in ``parse_where`` would become a comparison; this is
        the one place the two positions read an identical shape differently.
        """
        out = Select.parse_columns({"gene": {"table_key": "var"}})
        assert out == (col("gene", table_key="var"),)

    def test_agg_key_wraps_the_column(self):
        """``agg`` in a column config projects a reduction."""
        (projection,) = Select.parse_columns({"score": {"agg": "mean"}})
        assert isinstance(projection, Agg)
        assert projection.operator == AggregateOperator.MEAN
        assert projection.column == col("score")

    def test_plain_value_names_the_column(self):
        """A non-mapping value is ignored; the key is the column."""
        assert Select.parse_columns({"score": None}) == (col("score"),)

    def test_select_contributes_its_projection(self):
        """A built Select can be reused as a projection source."""
        plan = Select(columns=(col("a"), col("b")))
        assert Select.parse_columns(plan) == (col("a"), col("b"))

    def test_nested_sequences_are_flattened(self):
        """Sequences of sequences flatten in order."""
        assert Select.parse_columns([["a"], ["b", "c"]]) == (
            col("a"),
            col("b"),
            col("c"),
        )

    def test_empty_mapping_projects_nothing(self):
        """An empty config projects nothing."""
        assert Select.parse_columns({}) == ()


class TestParsedOutputIsUsable:
    """Parsed trees must be valid IR, not just structurally similar."""

    @pytest.mark.parametrize(
        "raw",
        [
            "phenotype",
            {"phenotype": ["CD8", "Treg"]},
            {"immune": True, "phenotype": "CD8"},
            {"and": [{"a": 1}, {"not": {"b": 2}}]},
            [{"a": 1}, {"b": 2}],
            # The widened left side of an aggregated comparison.
            {"layer_name": "X", "agg": "mean", "value": 5},
        ],
    )
    def test_parsed_predicates_round_trip_as_ir(self, raw):
        """Whatever the parser builds must survive serialization."""
        parsed = Select.parse_where(raw)
        plan = Select(where=parsed)
        assert Select.model_validate_json(plan.model_dump_json()) == plan

    def test_parsed_predicate_composes_with_operators(self):
        """Parser output is ordinary IR and combines with built predicates."""
        combined = Select.parse_where({"a": 1}) & where(field="b", value=2)
        assert isinstance(combined, Join)
        assert combined.operator == LogicalOperator.AND

    def test_parsed_columns_are_valid_projections(self):
        """Parsed projections are accepted by Select."""
        plan = Select(columns=Select.parse_columns(["a", {"score": {"agg": "mean"}}]))
        assert len(plan.columns) == 2
        assert isinstance(plan.columns[1], Agg)


class TestParseMatchesTheFactories:
    """The DSL and the typed factories must agree."""

    @pytest.mark.parametrize(
        ("raw", "built"),
        [
            ({"a": 1}, where(field="a", value=1)),
            ({"a": ["x", "y"]}, where(field="a", value=["x", "y"])),
            (
                {"a": 1, "b": 2},
                and_(where(field="a", value=1), where(field="b", value=2)),
            ),
            (
                [{"a": 1}, {"b": 2}],
                or_(where(field="a", value=1), where(field="b", value=2)),
            ),
            (
                {"field": "a", "value": 2, "operator": "gt"},
                where(field="a", value=2, operator="gt"),
            ),
        ],
    )
    def test_dsl_matches_the_equivalent_factory_call(self, raw, built):
        """Two spellings of the same query produce the same tree."""
        assert Select.parse_where(raw) == built


class TestFlatConfigDisambiguation:
    """Telling a column *configuration* from a mapping that *names* columns.

    ``{"layer_name": "raw"}`` addresses one column; ``{"phenotype": "CD8"}``
    names one and gives it a value. They are distinguished by whether every key
    is a recognized addressing key, which is unambiguous only when the mapping
    is entirely one or entirely the other.
    """

    def test_addressing_keys_configure_a_column(self):
        """A mapping of only addressing keys describes one column."""
        out = Select.parse_where({"layer_name": "raw"})
        assert out.column.layer_name == "raw"
        assert out.column.field is None

    def test_addressing_keys_may_carry_a_comparison(self):
        """Value and operator are addressing keys too, not field names."""
        out = Select.parse_where({"layer_name": "raw", "value": 1, "operator": "gt"})
        assert out.column.layer_name == "raw"
        assert out.value == 1
        assert out.operator == Operator.GT

    def test_the_same_rule_applies_to_projections(self):
        """``parse_columns`` disambiguates identically."""
        (configured,) = Select.parse_columns({"layer_name": "raw"})
        (named,) = Select.parse_columns({"phenotype": {}})
        assert (configured.field, configured.layer_name) == (None, "raw")
        assert named.field == "phenotype"

    @pytest.mark.parametrize("key", ["dtype", "value", "table_name"])
    def test_a_field_colliding_with_an_addressing_key_is_read_as_configuration(self, key):
        """A column *named* like an addressing key loses to the addressing key.

        This is the documented cost of the heuristic: ``{"dtype": "rna"}``
        configures the column's dtype rather than filtering a field called
        ``dtype``.
        """
        out = Select.parse_where({key: "rna"})
        assert out.column.field is None

    def test_a_field_named_operator_fails_loudly(self):
        """The one collision that cannot pass silently.

        ``{"operator": "rna"}`` is read as configuration like the others, but
        the value must then be a real operator, so this surfaces as a
        validation error rather than a quietly misaddressed column.
        """
        with pytest.raises(ValueError, match="Invalid query operator"):
            Select.parse_where({"operator": "rna"})

    @pytest.mark.parametrize("key", ["dtype", "table_name"])
    def test_the_explicit_field_form_is_the_escape_hatch(self, key):
        """Naming the field explicitly always wins."""
        out = Select.parse_where({"field": key, "value": "rna"})
        assert out.column.field == key
        assert out.value == "rna"

    def test_addressing_keys_are_shared_context_for_named_fields(self):
        """An addressing key beside a field name addresses that field's column.

        ``layer_name`` means the same thing whether it appears alone or beside
        other keys -- it never becomes a field name. So this filters
        ``phenotype`` *on the raw layer*, rather than filtering a field
        literally called ``layer_name``.
        """
        out = Select.parse_where({"layer_name": "raw", "phenotype": "CD8"})

        assert not isinstance(out, Join)
        assert out.column.field == "phenotype"
        assert out.column.layer_name == "raw"
        assert out.value == "CD8"

    def test_shared_context_reaches_every_named_field(self):
        """Sibling fields all inherit the addressing keys."""
        out = Select.parse_where({"table_key": "var", "a": 1, "b": 2})

        assert isinstance(out, Join)
        assert {operand.column.field for operand in out.operands} == {"a", "b"}
        assert {operand.column.table_key for operand in out.operands} == {"var"}

    def test_an_entry_overrides_the_shared_context(self):
        """A field's own configuration wins over the shared keys."""
        out = Select.parse_where(
            {
                "layer_name": "raw",
                "score": {"layer_name": "normalized", "value": 2},
            }
        )
        assert out.column.layer_name == "normalized"

    def test_shared_context_applies_to_projections(self):
        """``parse_columns`` shares addressing keys the same way."""
        out = Select.parse_columns({"table_key": "var", "gene_id": None, "feature_type": None})

        assert {column.field for column in out} == {"gene_id", "feature_type"}
        assert {column.table_key for column in out} == {"var"}

    def test_shared_operator_applies_to_named_fields(self):
        """Predicate keys are shared context too."""
        out = Select.parse_where({"operator": "gt", "score": 2})

        assert out.column.field == "score"
        assert out.operator == Operator.GT
        assert out.value == 2

    def test_empty_mapping_is_not_a_flat_config(self):
        """Nothing to configure means nothing at all."""
        assert Select.parse_where({}) is None
        assert not Select.parse_columns({})


class TestAggregatedComparisons:
    """``agg`` in a flat configuration reduces before comparing."""

    def test_agg_wraps_the_column_of_a_comparison(self):
        """``mean(X) > 5`` compares the reduction, not the raw values."""
        out = Select.parse_where(
            {"layer_name": "X", "agg": "mean", "operator": "gt", "value": 5}
        )
        assert isinstance(out.column, Agg)
        assert out.column.operator == AggregateOperator.MEAN
        assert out.column.column.layer_name == "X"
        assert out.operator == Operator.GT
        assert out.value == 5

    def test_without_agg_the_column_is_compared_directly(self):
        """The reduction is opt-in."""
        out = Select.parse_where({"layer_name": "X", "operator": "gt", "value": 5})
        assert not isinstance(out.column, Agg)

    def test_agg_projection_and_agg_comparison_differ(self):
        """Projecting a reduction is not the same as filtering on one."""
        (projection,) = Select.parse_columns({"field": "score", "agg": "mean"})
        predicate = Select.parse_where({"field": "score", "agg": "mean", "value": 5})
        assert isinstance(projection, Agg)
        assert isinstance(predicate.column, Agg)
        assert projection == predicate.column


class TestEntryCoercion:
    """Both entry points share one normalization pass but accept different nodes.

    An expression valid in one position is not automatically valid in the
    other, and the shared pass must not blur that.
    """

    @pytest.mark.parametrize(
        "parse", [Select.parse_where, Select.parse_columns], ids=("where", "columns")
    )
    def test_rejects_an_unsupported_entry_type(self, parse):
        """A non-string, non-mapping, non-sequence entry is a mistake."""
        with pytest.raises(TypeError, match="must be a string, mapping"):
            parse(123)

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param(col("a").alias("x"), id="bare-alias"),
            pytest.param({"score": col("a").alias("x")}, id="alias-as-entry"),
        ],
    )
    def test_an_alias_is_not_a_predicate(self, raw):
        """An alias names a value; it has no truth value to filter on.

        The message names the position rather than the accepted input shapes:
        the caller passed a built node, so "pass a string or mapping" would
        point them the wrong way.
        """
        with pytest.raises(TypeError, match="alias expression cannot be used as a filter"):
            Select.parse_where(raw)

    def test_a_predicate_is_not_a_projection(self):
        """A comparison produces a mask, so it cannot be selected."""
        with pytest.raises(TypeError, match="where expression cannot be used as a projection"):
            Select.parse_columns({"score": where(field="a", value=1)})

    def test_a_bare_column_is_accepted_in_both_positions(self):
        """A column names a field, which is meaningful either way."""
        assert Select.parse_where(col("a")).column == col("a")
        assert Select.parse_columns(col("a")) == (col("a"),)

    def test_an_aggregation_is_accepted_in_both_positions(self):
        """A reduction is both a value to select and a mask to filter on."""
        reduction = agg("a", AggregateOperator.ANY)
        assert Select.parse_where(reduction) is reduction
        assert Select.parse_columns(reduction) == (reduction,)

    def test_contradicting_field_is_rejected_for_projections_too(self):
        """The nested-field check applies wherever entries are normalized.

        Previously only the predicate path validated this, so the same
        contradiction passed silently when building a projection.
        """
        with pytest.raises(ValueError, match="received both"):
            Select.parse_columns({"score": {"field": "other", "agg": "mean"}})
