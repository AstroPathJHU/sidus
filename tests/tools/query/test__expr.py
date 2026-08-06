"""Tests for the query expression IR in ``sidus.tools.query._expr``.

Node construction and validation only -- no evaluation.

Every class from ``TestParseSelectWhere`` down covers the parsers --
``Select.parse`` and the ``_parse_*`` clause helpers -- which build the IR from
the raw grammar users write. Every input shape is exercised there, including
the degenerate ones (empty mappings, single-element sequences, sibling keys)
that would otherwise trip the arity checks on ``Join``.
"""

from collections.abc import Callable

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


def _logical(operand: object) -> LogicalOperator | None:
    """Return an operand's logical operator, or ``None`` if it is not a join."""
    return operand.operator if isinstance(operand, Join) else None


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

    @pytest.mark.parametrize(
        ("column", "expected"),
        [
            pytest.param(col("ENSG1", var_column="gene_id"), "gene_id", id="var-column-wins"),
            pytest.param(col(layer_name="X", table_key="layers"), None, id="primary-layer"),
            pytest.param(col(layer_name="raw", table_key="layers"), "raw", id="named-layer"),
            pytest.param(
                col(layer_name="raw", table_key="X"), "raw", id="layer-under-another-key"
            ),
            pytest.param(col("score", table_key="obs"), "score", id="plain-field"),
        ],
    )
    def test_column_key_resolves_the_lookup(self, column: Column, expected: str | None):
        """The key identifying a column is derived from its coordinates.

        The rule is backend-neutral on purpose: ``var``/``obs``/``layers``/``X``
        must mean the same thing everywhere, so a column query always addresses
        the same underlying data whichever backend resolves it. The primary
        layer resolves to ``None`` rather than to ``"X"``.
        """
        assert column.column_key == expected

    def test_column_key_reports_a_malformed_lookup(self):
        """Coordinates that address nothing name themselves in the error."""
        column = col(table_key="A.obs")
        with pytest.raises(ValueError, match=r"'A.obs'"):
            _ = column.column_key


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
        ("dunder", "helper", "expected"),
        [
            pytest.param(lambda a, b: a & b, and_, LogicalOperator.AND, id="and"),
            pytest.param(lambda a, b: a | b, or_, LogicalOperator.OR, id="or"),
            pytest.param(lambda a, _: ~a, lambda a, _: not_(a), LogicalOperator.NOT, id="not"),
        ],
    )
    def test_operators_and_helpers_build_the_same_join(self, dunder, helper, expected):
        """``&``/``|``/``~`` compose predicates, and the helpers are equivalent.

        Joining a join keeps its children discriminated, so the tree stays made
        of concrete node types rather than collapsing to the base model.
        """
        left, right = where(field="a", value=1), where(field="b", value=2)
        assert dunder(left, right).operator == expected
        assert helper(left, right) == dunder(left, right)
        #
        nested = or_(dunder(left, right), right)
        assert isinstance(nested.operands[0], Join)
        assert isinstance(nested.operands[1], Where)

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
            pytest.param(
                lambda: Where(value=["CD8"]),
                Operator.IN,
                ["CD8"],
                None,
                id="bare-sequence-implies-in",
            ),
            pytest.param(
                lambda: Where(value=["CD8"], operator="eq"),
                Operator.EQ,
                "CD8",
                None,
                id="one-item-sequence-with-eq-unwraps",
            ),
            pytest.param(
                lambda: Where(value="CD8", operator="in"),
                Operator.IN,
                ["CD8"],
                None,
                id="scalar-with-in-wraps",
            ),
            pytest.param(lambda: Where(value=2), Operator.EQ, 2, None, id="scalar-implies-eq"),
            pytest.param(
                lambda: Where(value=0, operator="in"),
                Operator.IN,
                [0],
                None,
                id="falsy-value-is-a-constraint-model",
            ),
            pytest.param(
                lambda: where(field="gene", value=0, operator="in", table_key="var"),
                Operator.IN,
                [0],
                col(field="gene", table_key="var"),
                id="falsy-value-is-a-constraint-factory",
            ),
        ],
    )
    def test_canonicalizes_the_operator_value_and_column(
        self,
        build: Callable[[], Where],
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
        clause = build()
        assert clause.operator == expected_operator
        assert clause.value == expected_value
        assert clause.is_noop() is False
        assert clause.column == expected_column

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
            pytest.param(
                lambda: Where(value="CD8", unknown=True),
                "Extra inputs are not permitted",
                id="unknown-key",
            ),
            pytest.param(
                lambda: Where(value="CD8", operator="not"),
                "Invalid query operator 'not'",
                id="unknown-operator",
            ),
            pytest.param(
                lambda: Where(value=["CD8", "CD4"], operator="eq"),
                "a single scalar value",
                id="eq-wants-a-scalar",
            ),
            pytest.param(
                lambda: Where(value="high", operator="gt"),
                "a single numeric value",
                id="gt-wants-a-number",
            ),
            pytest.param(
                lambda: Where(value="1,2", operator="between"),
                "sequence of two",
                id="between-wants-a-sequence",
            ),
            pytest.param(
                lambda: Where(value=[1, 2, 3], operator="between"),
                "sequence of two",
                id="between-wants-exactly-two",
            ),
            pytest.param(
                lambda: Select.parse({"where": {"score": {"field": "other", "value": 1}}}),
                "received both a named",
                id="config-renaming-its-own-key",
            ),
        ],
    )
    def test_rejects_an_invalid_operator_or_value_shape(self, build, expected):
        """Construction rejects unknown keys, unknown operators, and bad arity.

        Most of these are value shapes rather than operators: ``eq``/``ne``
        want a scalar, the numerical operators want a number, and ``between``
        wants exactly two numbers. The last is the other kind of contradiction
        -- an entry keyed under one field whose config names a different one,
        which a merge-first implementation would silently resolve one way.
        """
        with pytest.raises(ValidationError, match=expected):
            build()


class TestAggConstruction:
    """Reductions carry an operator and the expression they reduce."""

    @pytest.mark.parametrize(
        ("build", "expected_operator", "expected_column"),
        [
            pytest.param(
                lambda: agg("a", AggregateOperator.ALL),
                AggregateOperator.ALL,
                col("a"),
                id="all",
            ),
            pytest.param(
                lambda: agg(None, AggregateOperator.ANY),
                AggregateOperator.ANY,
                col(None),
                id="any-over-an-unnamed-column",
            ),
            pytest.param(
                lambda: agg("c", "mean"),
                AggregateOperator.MEAN,
                col("c"),
                id="operator-from-string",
            ),
            pytest.param(
                lambda: Agg(column=col("score").alias("s"), operator=AggregateOperator.MEAN),
                AggregateOperator.MEAN,
                Alias(expression=col("score"), name="s"),
                id="aliased-column",
            ),
        ],
    )
    def test_aggregator_normalizes_and_accepts_any_value_expression(
        self, build, expected_operator, expected_column
    ):
        """The operator normalizes, and ``Agg.column`` is a full expression.

        A ``None`` field is legal: it reduces whatever the other coordinates
        address, such as a whole layer. The aliased row is also where
        ``Expr.alias`` is pinned: it must bind the name it was given to the
        expression it was called on. A reduction is a predicate as well as a
        value, so every one of these composes with ``&``.
        """
        reduction = build()
        assert reduction.operator == expected_operator
        assert reduction.column == expected_column
        #
        combined = reduction & where(field="score", value=1)
        assert isinstance(combined, Join)
        assert Select(where=combined).where == combined


class TestSelectConstruction:
    """The plan node holds a projection, a filter, and a grouping."""

    @pytest.mark.parametrize(
        ("reduction", "expected"),
        [
            pytest.param(None, col("score"), id="no-agg-projects-the-column"),
            pytest.param(
                AggregateOperator.MEAN,
                Agg(column=col("score"), operator=AggregateOperator.MEAN),
                id="agg-replaces-the-column",
            ),
            pytest.param(
                agg("score", AggregateOperator.MEAN),
                Agg(column=col("score"), operator=AggregateOperator.MEAN),
                id="a-prebuilt-agg-passes-through",
            ),
        ],
    )
    def test_agg_is_projected_rather_than_flagged(self, reduction, expected):
        """``agg=`` replaces the projected column instead of sitting beside it.

        ``SELECT mean(x)`` rather than ``SELECT x`` plus an aggregation flag.
        A caller already holding the reduction may supply it whole.
        """
        plan = select(field="score", agg=reduction)
        assert plan.columns == (expected,)

    @pytest.mark.parametrize(
        "build_expected",
        [
            pytest.param(
                lambda: (
                    select(field="group", value=["A", "B"]),
                    Where(column=col("group"), value=["A", "B"], operator="in"),
                ),
                id="a-value-becomes-a-comparison",
            ),
            pytest.param(
                lambda: (
                    (
                        select(
                            field="a",
                            value=and_(where(field="a", value=1), where(field="b", value=2)),
                        ),
                        and_(where(field="a", value=1), where(field="b", value=2)),
                    )
                ),
                id="a-prebuilt-predicate-is-used-as-is",
            ),
        ],
    )
    def test_value_builds_or_supplies_the_filter(self, build_expected):
        """A literal becomes a comparison; a built predicate is the filter itself.

        Wrapping a ``Join`` in ``Where(value=<Join>)`` would be nonsense, so the
        prebuilt case bypasses comparison construction entirely.
        """
        plan, expected = build_expected()
        assert plan.where == expected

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

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param(where(field="a", value=1), id="where"),
            pytest.param(
                and_(where(field="a", value=1), where(field="b", value=2)), id="join"
            ),
            pytest.param(agg("a", AggregateOperator.ANY), id="agg"),
        ],
    )
    def test_built_predicates_pass_through_untouched(self, raw):
        """Already-built predicates are returned as-is, bare or under a field key."""
        assert Select._parse_where(raw) is raw
        assert Select.parse({"where": {"score": raw}}).where is raw

    @pytest.mark.parametrize(
        ("raw", "operator", "value", "expected_column"),
        [
            pytest.param(
                {"phenotype": ["CD8", "Treg"]},
                Operator.IN,
                ["CD8", "Treg"],
                col("phenotype"),
                id="sequence-implies-in",
            ),
            pytest.param(
                {"phenotype": "CD8"},
                Operator.EQ,
                "CD8",
                col("phenotype"),
                id="scalar-implies-eq",
            ),
            pytest.param(
                {"phenotype": None},
                Operator.EQ,
                None,
                col("phenotype"),
                id="none-is-unconstrained",
            ),
            pytest.param(
                {"score": {"value": 2, "operator": "gt"}},
                Operator.GT,
                2,
                col("score"),
                id="nested-config",
            ),
            pytest.param(
                {"field": "gene", "value": "A", "table_key": "var", "layer_name": "raw"},
                Operator.EQ,
                "A",
                col("gene", table_key="var", layer_name="raw"),
                id="flat-field-key-carries-column-metadata",
            ),
            pytest.param(
                {"score": {"field": "score", "value": 2}},
                Operator.EQ,
                2,
                col("score"),
                id="nested-config-restating-its-field",
            ),
        ],
    )
    def test_entry_builds_one_comparison(self, raw, operator, value, expected_column):
        """Each single-field shape names its column and infers its comparison.

        Column-addressing keys reach the column, not the comparison, whichever
        of the two ways the field is named.
        """
        out = Select.parse({"where": raw}).where
        assert out.column == expected_column
        assert out.operator == operator
        assert out.value == value


class TestParseWhereLogicalGroups:
    """Explicit ``and``/``or``/``not``/``xor`` groupings."""

    @pytest.mark.parametrize(
        ("raw", "expected", "operand_operators"),
        [
            pytest.param(
                {"and": [{"a": 1}, {"b": 2}]}, LogicalOperator.AND, (None, None), id="and"
            ),
            pytest.param(
                {"or": [{"a": 1}, {"b": 2}]}, LogicalOperator.OR, (None, None), id="or"
            ),
            pytest.param(
                {"xor": [{"a": 1}, {"b": 2}]}, LogicalOperator.XOR, (None, None), id="xor"
            ),
            pytest.param(
                {"and": [{"a": 1}, {"or": [{"b": 2}, {"c": 3}]}]},
                LogicalOperator.AND,
                (None, LogicalOperator.OR),
                id="groupings-nest-to-any-depth",
            ),
            pytest.param(
                ["a", {"b": 2}, where(field="c", value=3)],
                LogicalOperator.OR,
                (None, None, None),
                id="a-sequence-of-mixed-shapes-is-an-or",
            ),
        ],
    )
    def test_groupings_combine_their_operands(self, raw, expected, operand_operators):
        """A logical key groups its contents; a bare sequence is an alternative.

        Entry shapes may be mixed within one sequence -- a bare name, a mapping
        and an already-built predicate all normalize before combining.
        """
        out = Select.parse({"where": raw}).where
        assert out.operator == expected
        assert tuple(_logical(operand) for operand in out.operands) == operand_operators

    def test_one_operand_behavior(self):
        """A single operand is returned as-is, not wrapped in a Join."""
        # ``not`` inverts a single predicate.
        selected = Select.parse({"where": {"not": {"a": 1}}})
        out = selected.where
        assert out.operator == LogicalOperator.NOT
        assert len(out.operands) == 1
        # single and returns the operand itself, not a Join.
        out = Select._parse_where({"and": [{"a": 1}]})
        assert not isinstance(out, Join)
        assert out.column == col("a")
        # sequence of one and returns the operand itself, not a Join.
        out = Select._parse_where([{"a": 1}])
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
        assert Select._parse_where({"field": "and", "value": 1}).column == col("and")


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
        "built",
        [
            col("a"),
            agg("a", AggregateOperator.MEAN),
            agg("a", AggregateOperator.MEAN).alias("m"),
        ],
        ids=("column", "agg", "alias"),
    )
    def test_built_projections_pass_through(self, built):
        """Columns, aggregations and aliases are all valid projections."""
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
            pytest.param({"where": "phenotype"}, id="unconstrained-where"),
            pytest.param({"where": {"immune": True, "phenotype": "CD8"}}, id="sibling-and"),
            pytest.param(
                {"where": {"and": [{"a": 1}, {"not": {"b": 2}}]}}, id="nested-join-with-not"
            ),
            pytest.param(
                # The widened left side of an aggregated comparison.
                {"where": {"layer_name": "X", "agg": "mean", "value": 5}},
                id="aggregated-comparison",
            ),
            pytest.param(
                {"columns": ["a", {"score": {"agg": "mean"}}], "groupby": "phenotype"},
                id="projection-with-agg-and-groupby",
            ),
            pytest.param(
                {
                    "columns": col("score").alias("s"),
                    "where": {
                        "or": [
                            {"group": "A"},
                            {"score": {"value": [1, 2], "operator": "between"}},
                        ]
                    },
                },
                id="alias-and-nested-join",
            ),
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

    @pytest.mark.parametrize(
        ("raw", "attr", "expected_attr", "expected_operator"),
        [
            pytest.param(
                {"layer_name": "raw", "a": 1, "b": 2},
                "layer_name",
                "raw",
                Operator.EQ,
                id="column-coordinate-is-shared",
            ),
            pytest.param(
                {"table_key": "var", "operator": "gt", "a": 1, "b": 2},
                "table_key",
                "var",
                Operator.GT,
                id="predicate-key-is-shared-too",
            ),
        ],
    )
    def test_shared_context_reaches_every_named_field(
        self, raw, attr, expected_attr, expected_operator
    ):
        """Sibling fields must both hold, and all inherit the addressing keys.

        ``layer_name`` means the same thing whether it appears alone or beside
        other keys -- it never becomes a field name.
        """
        out = Select.parse({"where": raw}).where

        assert isinstance(out, Join)
        assert out.operator == LogicalOperator.AND
        assert {operand.column.field for operand in out.operands} == {"a", "b"}
        assert {getattr(operand.column, attr) for operand in out.operands} == {expected_attr}
        assert {operand.operator for operand in out.operands} == {expected_operator}

    def test_a_lone_named_field_keeps_the_shared_context_without_a_join(self):
        """One named field beside addressing keys is a single comparison.

        This filters ``phenotype`` *on the raw layer*, rather than filtering a
        field literally called ``layer_name``.
        """
        out = Select.parse({"where": {"layer_name": "raw", "phenotype": "CD8"}}).where

        assert not isinstance(out, Join)
        assert out.column.field == "phenotype"
        assert out.column.layer_name == "raw"
        assert out.value == "CD8"

    def test_an_entry_overrides_the_shared_context(self):
        """A field's own configuration wins over the shared keys."""
        out = Select.parse(
            {
                "where": {
                    "layer_name": "raw",
                    "score": {"layer_name": "normalized", "value": 2},
                }
            }
        ).where
        assert out.column.layer_name == "normalized"

    def test_the_same_rules_apply_to_projections(self):
        """The projection position disambiguates and shares context identically."""
        (configured,) = Select.parse({"columns": {"layer_name": "raw"}}).columns
        (named,) = Select.parse({"columns": {"phenotype": {}}}).columns
        assert (configured.field, configured.layer_name) == (None, "raw")
        assert named.field == "phenotype"
        #
        out = Select.parse(
            {"columns": {"table_key": "var", "gene_id": None, "feature_type": None}}
        ).columns
        assert {column.field for column in out} == {"gene_id", "feature_type"}
        assert {column.table_key for column in out} == {"var"}


class TestAggregatedComparisons:
    """``agg`` in a flat configuration reduces before comparing."""

    @pytest.mark.parametrize(
        ("raw", "expected_column"),
        [
            pytest.param(
                {"layer_name": "X", "agg": "mean", "operator": "gt", "value": 5},
                Agg(column=col(layer_name="X"), operator=AggregateOperator.MEAN),
                id="agg-wraps-the-column",
            ),
            pytest.param(
                {"layer_name": "X", "operator": "gt", "value": 5},
                col(layer_name="X"),
                id="the-reduction-is-opt-in",
            ),
        ],
    )
    def test_agg_reduces_the_left_side_of_a_comparison(self, raw, expected_column):
        """``mean(X) > 5`` compares the reduction, not the raw values."""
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


class TestEntryCoercion:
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

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param(
                {"where": col("a").alias("x")},
                "alias expression cannot be used as a filter",
                id="bare-alias-as-a-filter",
            ),
            pytest.param(
                {"where": {"score": col("a").alias("x")}},
                "alias expression cannot be used as a filter",
                id="alias-as-a-filter-entry",
            ),
            pytest.param(
                {"column": {"score": where(field="a", value=1)}},
                "where expression cannot be used as a projection",
                id="predicate-as-a-projection",
            ),
        ],
    )
    def test_a_node_is_rejected_by_the_position_that_cannot_use_it(self, raw, expected):
        """An alias names a value; a comparison produces a mask.

        Neither can stand in for the other, and the message names the position
        rather than the accepted input shapes: the caller passed a built node,
        so "pass a string or mapping" would point them the wrong way.
        """
        with pytest.raises(TypeError, match=expected):
            Select.parse(raw)
