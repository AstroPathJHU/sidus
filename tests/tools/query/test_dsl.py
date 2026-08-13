"""Test the constructs module."""

import pytest
from pydantic import ValidationError

from sidus.tools.query._expr import Agg, Join, Select, Where
from sidus.tools.query._types import AggregateOperator, LogicalOperator, Operator
from sidus.tools.query.dsl import agg, alias, and_, col, join, not_, or_, select, where


class TestColumnConstruction:
    """The ``col`` factory is a shorthand for the column model.

    What a column's field inputs then resolve to is the model's own behavior,
    and is covered by ``test__expr.py``.
    """

    def test_col_factory_populates_every_field(self):
        """The factory is a faithful shorthand for the model."""
        column = col(
            field="gene",
            layer_name="raw",
            id_column="gene_id",
            table_name="cells",
            table_key="var",
            dtype="rna",
            instance_key="cell_id",
            namespace="ns",
        )
        assert column.field == "gene"
        assert column.layer_name == "raw"
        assert column.id_column == "gene_id"
        assert column.table_name == "cells"
        assert column.table_key == "var"
        assert column.dtype == "rna"
        assert column.instance_key == "cell_id"
        assert column.namespace == "ns"

    def test_col_rejects_both_identifying_columns(self):
        """A column has one identifying column; silently preferring one hides a bug."""
        with pytest.raises(
            ValidationError, match="input parameter:'id_column' and alias:'obs_column'"
        ):
            col("Y", id_column="gene_id", obs_column="shared")


class TestAliasConstruction:
    """The ``alias`` factory is a shorthand for the ``Alias`` model."""

    def test_alias_wraps_an_expression_with_a_label(self):
        """The alias factory builds the Alias node the method form builds."""
        assert alias(col("score"), "avg") == col("score").alias("avg")


class TestJoinConstruction:
    """Predicates combine into joins, whose arity the operator decides."""

    def test_join_factory_wraps_safe_join(self):
        """``join`` delegates to :meth:`~.Join.safe_join`, collapsing where it does.

        A ``None`` operand drops out and a lone survivor returns unwrapped; two
        real operands build an ordinary :class:`~.Join`.
        """
        only = where(field="a", value=1)
        assert join((only, None)) is only
        #
        left, right = where(field="a", value=1), where(field="b", value=2)
        combined = join((left, right), "or")
        assert isinstance(combined, Join)
        assert combined.operator == LogicalOperator.OR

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

        A ``None`` field is legal: it reduces whatever the other field inputs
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
        plan = select(field="score", reduction=reduction)
        assert plan.column == (expected,)

    def test_value_builds_the_filter(self):
        """A built predicate is the filter itself."""
        plan = select(field="group", value=["A", "B"])
        expected = Where(column=col("group"), value=["A", "B"], operator="in")
        assert plan.where == expected
        #
        plan = select(agg(field="group"), value=["A", "B"])
        expected = Where(column=agg("group"), value=["A", "B"], operator="in")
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
        with pytest.raises(ValidationError, match="input parameter:'field' and alias:'name'"):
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
        projection = select(column={"field": "score", "agg": "mean"}).column[0]
        predicate = select(where={"field": "score", "agg": "mean", "value": 5})
        assert isinstance(projection, Agg)
        assert isinstance(predicate.where.column, Agg)
        assert projection == predicate.where.column
