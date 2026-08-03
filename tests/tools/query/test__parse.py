"""Tests for building the query IR from loose user input.

Covers every input shape the public entry points accept, including the
degenerate ones -- empty mappings, single-element sequences, sibling keys --
that would otherwise trip the arity checks on ``Join``.
"""

import pytest

from sidus.tools.query._expr import (
    Agg,
    Join,
    Select,
    agg,
    and_,
    col,
    or_,
    where,
)
from sidus.tools.query._parse import parse_columns, parse_predicate
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator


class TestParsePredicateScalars:
    """Single-entry inputs."""

    def test_none_constrains_nothing(self):
        """``None`` is the absence of a filter."""
        assert parse_predicate(None) is None

    def test_field_name_is_an_unconstrained_predicate(self):
        """A bare field name names a column without filtering it."""
        out = parse_predicate("phenotype")
        assert out.column == col("phenotype")
        assert out.is_noop() is True

    def test_bare_column_becomes_an_unconstrained_predicate(self):
        """A built column carries no value, so it constrains nothing."""
        out = parse_predicate(col("phenotype", table_key="obs"))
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
        assert parse_predicate(built) is built

    def test_rejects_an_unsupported_entry_type(self):
        """A non-string, non-mapping, non-sequence entry is a mistake."""
        with pytest.raises(TypeError, match="must be a string, mapping"):
            parse_predicate(123)


class TestParsePredicateMappings:
    """Mapping inputs, both flat and field-keyed."""

    def test_field_to_value_infers_the_operator(self):
        """A sequence value implies IN."""
        out = parse_predicate({"phenotype": ["CD8", "Treg"]})
        assert out.operator == Operator.IN
        assert out.value == ["CD8", "Treg"]
        assert out.column == col("phenotype")

    def test_field_to_scalar_infers_equality(self):
        """A scalar value implies EQ."""
        out = parse_predicate({"phenotype": "CD8"})
        assert out.operator == Operator.EQ
        assert out.value == "CD8"

    def test_field_to_none_is_unconstrained(self):
        """An explicit None value still names the column."""
        out = parse_predicate({"phenotype": None})
        assert out.is_noop() is True
        assert out.column == col("phenotype")

    def test_flat_mapping_with_field_key(self):
        """A flat ``{field, value, operator}`` mapping builds one comparison."""
        out = parse_predicate({"field": "score", "value": 2, "operator": "gt"})
        assert out.operator == Operator.GT
        assert out.value == 2

    def test_flat_mapping_carries_column_metadata(self):
        """Column-addressing keys reach the column, not the comparison."""
        out = parse_predicate(
            {"field": "gene", "value": "A", "table_key": "var", "layer_name": "raw"}
        )
        assert out.column.table_key == "var"
        assert out.column.layer_name == "raw"

    def test_sibling_keys_combine_with_and(self):
        """Two fields in one mapping must both hold."""
        out = parse_predicate({"immune": True, "phenotype": "CD8"})
        assert out.operator == LogicalOperator.AND
        assert {operand.column.field for operand in out.operands} == {
            "immune",
            "phenotype",
        }

    def test_nested_config_mapping_per_field(self):
        """A field may map to a configuration mapping rather than a value."""
        out = parse_predicate({"score": {"value": 2, "operator": "gt"}})
        assert out.column == col("score")
        assert out.operator == Operator.GT

    def test_nested_config_may_restate_its_own_field(self):
        """A redundant but consistent ``field`` key is accepted."""
        out = parse_predicate({"score": {"field": "score", "value": 2}})
        assert out.column == col("score")

    def test_rejects_a_nested_field_contradicting_its_key(self):
        """A nested ``field`` that disagrees with its key is ambiguous."""
        with pytest.raises(ValueError, match="received both"):
            parse_predicate({"score": {"field": "other", "value": 2}})

    def test_empty_mapping_constrains_nothing(self):
        """An empty config is the same as no config."""
        assert parse_predicate({}) is None

    def test_field_mapping_to_a_built_predicate(self):
        """A field may map directly to a built predicate."""
        built = where(field="score", value=2, operator="gt")
        assert parse_predicate({"score": built}) is built


class TestParsePredicateLogicalGroups:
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
        out = parse_predicate({key: [{"a": 1}, {"b": 2}]})
        assert out.operator == expected
        assert len(out.operands) == 2

    def test_not_grouping_wraps_one_operand(self):
        """``not`` inverts a single predicate."""
        out = parse_predicate({"not": {"a": 1}})
        assert out.operator == LogicalOperator.NOT
        assert len(out.operands) == 1

    def test_logical_keys_are_case_insensitive(self):
        """Config files are not required to lowercase their keys."""
        assert parse_predicate({"AND": [{"a": 1}, {"b": 2}]}).operator == (LogicalOperator.AND)

    def test_nested_groupings(self):
        """Groupings compose to arbitrary depth."""
        out = parse_predicate({"and": [{"a": 1}, {"or": [{"b": 2}, {"c": 3}]}]})
        assert out.operator == LogicalOperator.AND
        assert out.operands[1].operator == LogicalOperator.OR

    def test_single_item_grouping_collapses(self):
        """A one-operand AND is just that operand, not an invalid Join."""
        out = parse_predicate({"and": [{"a": 1}]})
        assert not isinstance(out, Join)
        assert out.column == col("a")

    def test_a_field_named_like_an_operator_still_groups(self):
        """A single logical key is always read as a grouping.

        Documented consequence: a column literally named ``and`` must be
        addressed through the flat ``{"field": "and"}`` form.
        """
        assert parse_predicate({"field": "and", "value": 1}).column == col("and")


class TestParsePredicateSequences:
    """Sequence inputs combine with OR."""

    def test_sequence_combines_with_or(self):
        """Alternative entries are alternatives."""
        out = parse_predicate([{"a": 1}, {"b": 2}])
        assert out.operator == LogicalOperator.OR
        assert len(out.operands) == 2

    def test_single_item_sequence_collapses(self):
        """One alternative is not a choice."""
        out = parse_predicate([{"a": 1}])
        assert not isinstance(out, Join)
        assert out.column == col("a")

    def test_empty_sequence_constrains_nothing(self):
        """An empty list is the same as no filter."""
        assert parse_predicate([]) is None

    def test_sequence_of_field_names(self):
        """A list of names is a list of unconstrained predicates."""
        out = parse_predicate(["a", "b"])
        assert out.operator == LogicalOperator.OR
        assert all(operand.is_noop() for operand in out.operands)

    def test_mixed_entry_shapes(self):
        """Entry shapes may be mixed within one sequence."""
        out = parse_predicate(["a", {"b": 2}, where(field="c", value=3)])
        assert len(out.operands) == 3

    def test_none_entries_are_dropped(self):
        """A None among alternatives is not an alternative."""
        out = parse_predicate([{"a": 1}, None])
        assert not isinstance(out, Join)
        assert out.column == col("a")


class TestParseColumns:
    """Projection lists name what to select, not what to filter."""

    def test_none_projects_nothing(self):
        """No projection is an empty tuple, not a one-item tuple of None."""
        assert parse_columns(None) == ()

    def test_field_name(self):
        """A bare name is a column."""
        assert parse_columns("phenotype") == (col("phenotype"),)

    def test_sequence_of_names(self):
        """Order is preserved."""
        assert parse_columns(["a", "b"]) == (col("a"), col("b"))

    @pytest.mark.parametrize(
        "built",
        [col("a"), agg("a", AggregateOperator.MEAN), col("a").alias("x")],
        ids=("column", "agg", "alias"),
    )
    def test_built_projections_pass_through(self, built):
        """Columns, aggregations and aliases are all valid projections."""
        assert parse_columns(built) == (built,)

    def test_flat_mapping_builds_a_column(self):
        """A configuration mapping addresses one column."""
        out = parse_columns({"field": "gene", "table_key": "var"})
        assert out == (col("gene", table_key="var"),)

    def test_mapping_value_configures_rather_than_filters(self):
        """This is the difference from ``parse_predicate``."""
        out = parse_columns({"gene": {"table_key": "var"}})
        assert out == (col("gene", table_key="var"),)

    def test_agg_key_wraps_the_column(self):
        """``agg`` in a column config projects a reduction."""
        (projection,) = parse_columns({"score": {"agg": "mean"}})
        assert isinstance(projection, Agg)
        assert projection.operator == AggregateOperator.MEAN
        assert projection.column == col("score")

    def test_plain_value_names_the_column(self):
        """A non-mapping value is ignored; the key is the column."""
        assert parse_columns({"score": None}) == (col("score"),)

    def test_select_contributes_its_projection(self):
        """A built Select can be reused as a projection source."""
        plan = Select(columns=(col("a"), col("b")))
        assert parse_columns(plan) == (col("a"), col("b"))

    def test_nested_sequences_are_flattened(self):
        """Sequences of sequences flatten in order."""
        assert parse_columns([["a"], ["b", "c"]]) == (col("a"), col("b"), col("c"))

    def test_empty_mapping_projects_nothing(self):
        """An empty config projects nothing."""
        assert parse_columns({}) == ()

    def test_rejects_an_unsupported_entry_type(self):
        """A non-string, non-mapping, non-sequence entry is a mistake."""
        with pytest.raises(TypeError, match="must be a string, mapping"):
            parse_columns(123)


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
        ],
    )
    def test_parsed_predicates_round_trip_as_ir(self, raw):
        """Whatever the parser builds must survive serialization."""
        parsed = parse_predicate(raw)
        plan = Select(where=parsed)
        assert Select.model_validate_json(plan.model_dump_json()) == plan

    def test_parsed_predicate_composes_with_operators(self):
        """Parser output is ordinary IR and combines with built predicates."""
        combined = parse_predicate({"a": 1}) & where(field="b", value=2)
        assert isinstance(combined, Join)
        assert combined.operator == LogicalOperator.AND

    def test_parsed_columns_are_valid_projections(self):
        """Parsed projections are accepted by Select."""
        plan = Select(columns=parse_columns(["a", {"score": {"agg": "mean"}}]))
        assert len(plan.columns) == 2
        assert isinstance(plan.columns[1], Agg)


class TestParsePredicateEquivalence:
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
        assert parse_predicate(raw) == built
