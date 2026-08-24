"""Tests for raw-grammar parsing in ``sidus.tools.query._parser``.

Exercises :meth:`~._ParseQueryInput.parse_inputs` through the ``select``
factory in :mod:`~.dsl`, which is a thin wrapper around it -- bare strings,
mappings, sequences, logical groupings, and already-built nodes all reach the
parser this way. The other factories (``where``, ``col``, ``agg``, ``and_``)
build the inputs and expected values; they do not parse grammar themselves.
Node construction and validation are covered in ``test__expr.py``; the dsl
factories' own behavior in ``test_dsl.py``.

Test classes follow the source order of ``_parser.py``, ending with
``TestParseInputs`` for :meth:`~._ParseQueryInput.parse_inputs` itself.
"""

import pytest
from pydantic import ValidationError

from sidus.logging.exceptions._base_exceptions import SidusValueError
from sidus.tools.query._expr import Agg, Column, Join, Logical
from sidus.tools.query._parser import _ParseQueryInput
from sidus.tools.query._types import AggregateOperator, JoinType, LogicalOperator, Operator
from sidus.tools.query.dsl import agg, and_, col, select, where


class TestParseSelectWhere:
    """Single-entry inputs."""

    def test_built_where_pass_through_untouched(self):
        """Already-built where is returned as-is."""
        where_out = where(field="a", value=1)
        assert select(where=where_out).where is where_out

    def test_built_agg_pass_through_untouched(self):
        """Already-built agg is returned as-is."""
        agg_out = agg("score", "any")
        assert select(where=agg_out).where is agg_out

    def test_built_where_with_agg_right_pass_through_untouched(self):
        """Already-built where with agg right is returned as-is."""
        where_agg_right = where("score", agg("a", "any"))
        assert select(where=where_agg_right).where is where_agg_right

    def test_for_joined_where_left_and_right_pass_through_(self):
        """A joined predicate landas as the ``value`` of a ``Where``."""
        where_joined = and_(where(field="a", value=1), where(field="b", value=2))
        assert select(where={"score:": where_joined}).where.value is where_joined

    def test_a_bare_value_expression_is_not_rescued_into_the_where_clause(self):
        """Built non-predicate nodes are judged by Select's unions, not boxed."""
        with pytest.raises(ValidationError, match="does not match"):
            select(where=col("a"))

    @pytest.mark.parametrize(
        ("raw", "operator", "value", "expected_column"),
        [
            ({"phenotype": ["CD8", "Treg"]}, Operator.IN, ["CD8", "Treg"], "phenotype"),
            ({"phenotype": "CD8"}, Operator.EQ, "CD8", "phenotype"),
            ({"phenotype": None}, Operator.EQ, None, "phenotype"),
            ({"score": {"value": 2, "operator": "gt"}}, Operator.GT, 2, "score"),
            ({"score": {"field": "score", "value": 2}}, Operator.EQ, 2, "score"),
            ({"score": 2}, Operator.EQ, 2, "score"),
            ("phenotype", Operator.EQ, None, "phenotype"),
        ],
        ids=[
            "sequence-implies-in",
            "scalar-implies-eq",
            "none-is-unconstrained",
            "nested-config",
            "nested-config-restating-its-field",
            "numeric-scalar-implies-eq",
            "bare-string-is-unconstrained",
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

    def test_rejects_an_unsupported_entry_type(self):
        """A non-string, non-mapping, non-sequence entry is a mistake."""
        with pytest.raises(TypeError, match="Expected a string, mapping"):
            select(column=123)


class TestParseWhereLogicalGroups:
    """Explicit ``and``/``or``/``not`` groupings."""

    @pytest.mark.parametrize(
        ("raws", "expected", "operand_operators"),
        [
            ({"and": [{"a": 1}, {"b": 2}]}, "and", (None, None)),
            ({"or": [{"a": 1}, {"b": 2}]}, "or", (None, None)),
            (
                {"and": [{"a": 1}, {"or": [{"b": 2}, {"c": 3}]}]},
                "and",
                (None, LogicalOperator.OR),
            ),
            ({"immune": True, "phenotype": "CD8"}, "and", (None, None)),
            (["a", {"b": 2}, where(field="c", value=3)], "or", (None, None, None)),
        ],
        ids=[
            "and",
            "or",
            "groupings-nest-to-any-depth",
            "sibling-keys-imply-and",
            "sequence-of-mixed-shapes-becomes-or",
        ],
    )
    def test_groupings_combine_their_operands(self, raws, expected, operand_operators):
        """A logical key groups its contents; a bare sequence is an alternative.

        Input shapes may be mixed within one sequence -- a bare name, a mapping
        and an already-built predicate all normalize before combining. Sibling
        field keys with no logical key of their own imply an ``and``.
        """
        out = select(where=raws).where
        assert out.operator == LogicalOperator(expected)
        assert (
            tuple(
                (operand.operator if isinstance(operand, Logical) else None)
                for operand in out.operands
            )
            == operand_operators
        )

    def test_one_operand_behavior(self):
        """The parser recognizes ``not`` from raw grammar and tolerates None entries."""
        # ``not`` inverts a single predicate.
        out = select(where={"not": {"a": 1}}).where
        assert out.operator == LogicalOperator.NOT
        assert len(out.operands) == 1
        # none entries are dropped from raw input.
        selected = select(where=[{"a": 1}, None])
        out = selected.where
        assert not isinstance(out, Logical)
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
        projection = select(column={"score": {"agg": "mean"}}).column[0]
        assert isinstance(projection, Agg)
        assert projection.operator == AggregateOperator.MEAN
        assert projection.column == col("score")
        #
        assert select(column={"field": "gene", "table_key": "var"}).column == (
            col("gene", table_key="var"),
        )

    def test_a_sequence_of_sequences_in_a_column_is_not_allowed(self):
        """A sequence of sequences in a column is not allowed."""
        with pytest.raises(SidusValueError, match="nested sequence is not allowed in a"):
            select(column=[["a"], ["b", "c"]])


class TestFlatConfigDisambiguation:
    """Telling a column *configuration* from a mapping that *names* column.

    ``{"layer_name": "raw"}`` addresses one column; ``{"phenotype": "CD8"}``
    names one and gives it a value. They are distinguished by whether every key
    is a recognized addressing key, which is unambiguous only when the mapping
    is entirely one or entirely the other.
    """

    @pytest.mark.parametrize(
        ("raw", "column_fields", "expected_value", "expected_operator"),
        [
            ({"layer_name": "raw"}, {"layer_name": "raw"}, None, Operator.EQ),
            (
                {"layer_name": "raw", "value": 1, "operator": "gt"},
                {"layer_name": "raw"},
                1,
                Operator.GT,
            ),
            (
                {"field": "gene", "value": "A", "table_key": "var", "layer_name": "raw"},
                {"field": "gene", "table_key": "var", "layer_name": "raw"},
                "A",
                Operator.EQ,
            ),
        ],
        ids=[
            "addressing-only",
            "addressing-plus-comparison",
            "field-plus-other-addressing-keys",
        ],
    )
    def test_addressing_keys_configure_a_column(
        self, raw, column_fields, expected_value, expected_operator
    ):
        """A mapping of only addressing keys describes one column, whichever keys it uses.

        Value and operator are addressing keys too, not field names, so a
        comparison may ride along without turning any key into a column name.
        """
        out = select(where=raw).where
        assert out.column == Column(**column_fields)
        assert (out.value, out.operator) == (expected_value, expected_operator)

    def test_the_same_rules_apply_to_projections(self):
        """The projection position disambiguates and shares context identically."""
        configured = select(column={"layer_name": "raw"}).column[0]
        named = select(column={"phenotype": {}}).column[0]
        assert (configured.field, configured.layer_name) == (None, "raw")
        assert named.field == "phenotype"
        #
        out = select(column={"gene_id": {"table_key": "var"}}).column[0]
        assert (out.field, out.table_key) == ("gene_id", "var")


class TestParseInputs:
    """:meth:`~._ParseQueryInput.parse_inputs` assembles a whole plan from raw input."""

    def test_where_and_column_are_built_into_their_own_clauses(self):
        """``column`` and ``where`` are each walked into their own clause."""
        plan = _ParseQueryInput.parse_inputs(column="phenotype", where={"a": 1})
        assert plan.column[0].field == "phenotype"
        assert plan.where == where(field="a", value=1)

    def test_groupby_is_built_into_its_own_clause(self):
        """A raw ``groupby`` entry is walked into a column like any other clause."""
        plan = _ParseQueryInput.parse_inputs(groupby="phenotype")
        assert plan.groupby == (col("phenotype"),)

    def test_column_fields_appends_to_an_existing_column(self):
        """A flattened extra column joins the explicit ``column`` tuple, in order."""
        plan = _ParseQueryInput.parse_inputs(column="a", column_fields={"field": "b"})
        assert plan.column == (col("a"), col("b"))


class TestParseJoin:
    """:meth:`~._ParseQueryInput._parse_join` normalizes the relational-join inputs."""

    def test_how_alone_builds_a_policy_only_join(self):
        """``how`` alone builds a join with no keys yet, ready for the resolver."""
        plan = _ParseQueryInput.parse_inputs(how="left")
        assert plan.join == Join(how=JoinType.LEFT)
        assert (plan.join.left, plan.join.right) == (None, None)

    def test_raw_join_grammar_builds_columns_on_both_sides(self):
        """Raw join grammar validates into a join with a Column on each side."""
        raw_join = {
            "left": {"field": "alternative"},
            "right": {"field": "cell_id", "region_key": "regions"},
            "how": "left",
        }
        plan = _ParseQueryInput.parse_inputs(join=raw_join)
        assert plan.join.left == Column(field="alternative")
        assert plan.join.right == Column(field="cell_id", region_key="regions")

    def test_a_built_join_passes_through_untouched(self):
        """An already-built join is not revalidated or rebuilt."""
        built = Join(how="left")
        plan = _ParseQueryInput.parse_inputs(join=built)
        assert plan.join is built

    def test_how_and_join_together_raise(self):
        """Supplying both spellings of the join policy is rejected."""
        with pytest.raises(SidusValueError, match="once"):
            _ParseQueryInput.parse_inputs(join=Join(how="left"), how="left")

    def test_no_join_or_how_leaves_the_plan_unjoined(self):
        """A plan built without join input carries no relational join."""
        plan = _ParseQueryInput.parse_inputs(column="a")
        assert plan.join is None
