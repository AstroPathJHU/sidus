"""Tests for raw-grammar parsing in ``sidus.tools._query._parser``.

Exercises :meth:`~._ParseQueryInput.parse_inputs` through the ``select``
factory in :mod:`~sidus.tools._query._dsl`, which is a thin wrapper around it -- bare strings,
mappings, sequences, logical groupings, and already-built nodes all reach the
parser this way. The other factories (``where``, ``col``, ``agg``, ``and_``)
build the inputs and expected values; they do not parse grammar themselves.
Node construction and validation are covered in ``test__expr.py``; the dsl
factories' own behavior in ``test__dsl.py``.

Test classes follow the source order of ``_parser.py``, ending with
``TestParseInputs`` for :meth:`~._ParseQueryInput.parse_inputs` itself and
``TestMerge`` for :meth:`~._ParseQueryInput.merge`.
"""

import pytest
from pydantic import ValidationError

from sidus.logging.exceptions import QueryPlanShapeError, SidusTypeError, SidusValueError
from sidus.tools._query import agg, and_, col, groupby, select, where
from sidus.tools._query._expr import Column, GroupBy, Join, Logical, Select, Where
from sidus.tools._query._parser import _ParseQueryInput
from sidus.tools._query._types import JoinType, LogicalOperator, Operator


class TestParseSelectWhere:
    """Single-entry inputs."""

    def test_a_built_predicate_passes_through_untouched_when_it_is_the_filter(self):
        """An already-built comparison is the filter itself, never rebuilt."""
        comparison = where(field="a", value=1)
        assert select(where=comparison).where is comparison

    def test_the_predicate_lands_as_the_where_value_when_it_is_a_mapping_value(self):
        """A built predicate given as a field's content is the comparison's value."""
        joined = and_(where(field="a", value=1), where(field="b", value=2))
        assert select(where={"score": joined}).where.value is joined

    def test_validation_rejects_the_plan_when_a_bare_value_expression_is_the_filter(self):
        """Built non-predicate nodes are judged by Select's unions, not boxed."""
        with pytest.raises(ValidationError, match="does not match"):
            select(where=col("a"))

    @pytest.mark.parametrize(
        ("raw", "op", "value", "column"),
        [
            ({"phenotype": "CD8"}, Operator.EQ, "CD8", "phenotype"),
            ({"score": {"value": 2, "operator": "gt"}}, Operator.GT, 2, "score"),
            ("phenotype", Operator.EQ, None, "phenotype"),
        ],
        ids=["scalar-implies-eq", "nested-config", "bare-string-is-unconstrained"],
    )
    def test_comparison_is_built_when_entry_names_one_field(self, raw, op, value, column):
        """Each single-field shape names its column and infers its comparison."""
        out = select(where=raw).where
        assert (out.column, out.operator, out.value) == (col(column), op, value)

    def test_the_entry_is_rejected_when_its_type_is_unsupported(self):
        """A non-string, non-mapping, non-sequence entry is a mistake."""
        with pytest.raises(SidusTypeError, match="Expected a string, mapping"):
            select(column=123)


class TestParseWhereLogicalGroups:
    """Explicit ``and``/``or``/``not`` groupings."""

    @pytest.mark.parametrize(
        ("raws", "op", "operand_ops"),
        [
            ({"and": [{"a": 1}, {"or": [{"b": 2}, {"c": 3}]}]}, "and", (None, "or")),
            ({"immune": True, "phenotype": "CD8"}, "and", (None, None)),
            (["a", {"b": 2}], "or", (None, None)),
            ({"not": {"a": 1}}, "not", (None,)),
        ],
        ids=["nested-groupings", "sibling-keys-imply-and", "sequence-implies-or", "not"],
    )
    def test_operands_combine_when_grouped_by_key_or_sequence(self, raws, op, operand_ops):
        """A logical key groups its contents, sibling keys imply ``and``, a sequence ``or``."""
        out = select(where=raws).where
        ops = tuple(o.operator if isinstance(o, Logical) else None for o in out.operands)
        assert (out.operator, ops) == (LogicalOperator(op), operand_ops)


class TestParseColumn:
    """Projection lists name what to select, not what to filter."""

    def test_column_tuple_is_built_when_the_projection_is_a_sequence(self):
        """A sequence of names becomes a column tuple, in order."""
        assert select(column=["a", "b"]).column == (col("a"), col("b"))

    def test_the_column_is_rejected_when_it_nests_a_sequence_of_sequences(self):
        """A sequence of sequences in a column is not allowed."""
        with pytest.raises(SidusValueError, match="nested sequence is not allowed in a"):
            select(column=[["a"], ["b", "c"]])

    def test_indexed_read_is_built_when_a_config_names_index_fields_and_slots(self):
        """``indexed_by`` and ``slots`` configure the column, projected or filtered."""
        read = col("airr:umi_count", indexed_by="ci:VJ", slots=0)
        config = {"indexed_by": "ci:VJ", "slots": 0}
        projected = select(column={"airr:umi_count": {**config, "agg": "sum"}})
        assert projected.column == (agg(read, "sum"),)
        filtered = select(where={"field": "airr:umi_count", **config, "value": 1})
        assert filtered.where == where(read, 1)


class TestFlatConfigDisambiguation:
    """Any addressing key marks a mapping as configuring one column, not naming columns."""

    @pytest.mark.parametrize(
        ("raw", "fields", "value"),
        [
            ({"layer_name": "raw"}, {"layer_name": "raw"}, None),
            ({"field": "and", "value": 1}, {"field": "and"}, 1),
        ],
        ids=["addressing-only", "column-named-and"],
    )
    def test_mapping_is_one_column_when_any_key_addresses_it(self, raw, fields, value):
        """An addressing key configures one column, which reaches a column named ``and``."""
        out = select(where=raw).where
        assert (out.column, out.value, out.operator) == (Column(**fields), value, Operator.EQ)


class TestParseAggMapping:
    """A raw ``agg`` mapping holds the reduction's own fields, its filter as filter grammar."""

    def test_filtered_reduction_is_built_when_agg_is_a_mapping(self):
        """A keyed entry, a config mapping, and a compared entry each build the reduction."""
        raw = {"operator": "sum", "where": {"locus": ["TRA", "TRB"]}}
        reduced = agg("umi", "sum", where("locus", ["TRA", "TRB"]), table_key="obsm")
        assert select(column={"umi": {"agg": raw, "table_key": "obsm"}}).column == (reduced,)
        config = {"name": "umi", "table_key": "obsm", "agg": raw}
        assert select(column=config).column == (reduced,)
        compared = {"umi": {"agg": raw, "table_key": "obsm", "value": 2, "operator": "gt"}}
        assert select(where=compared).where == where(reduced, 2, "gt")

    def test_agg_mapping_is_refused_when_it_holds_a_column_field(self):
        """Only the reduction's own fields belong in the mapping."""
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            select(column={"umi": {"agg": {"operator": "sum", "table_key": "obsm"}}})


class TestParseGroupby:
    """The groupby position reads plain keys only; a built grouping passes through whole."""

    def test_groupby_wraps_raw_keys_when_given_and_passes_a_built_one_otherwise(self):
        """Raw keys become a grouping with the defaults; a built grouping passes whole."""
        raw = ["leiden", {"sampleid": {"table_key": "obs"}}]
        keys = (col("leiden"), col("sampleid", table_key="obs"))
        built = groupby("leiden", groups=["0", "1"], order="first_seen")
        assert select(groupby=raw).groupby == GroupBy(keys=keys, groups=None, order="sorted")
        assert select(groupby=built).groupby == built

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("g", [("g", None)]),
            ({"g": {"table_key": "obs"}}, [("g", "obs")]),
            (["g", {"h": {"table_key": "obs"}}], [("g", None), ("h", "obs")]),
        ],
        ids=["name", "mapping", "sequence"],
    )
    def test_keys_become_plain_columns_when_raw(self, raw, expected):
        """A name, a locator mapping, or a sequence of them is its plain columns."""
        columns = tuple(col(field, table_key=table_key) for field, table_key in expected)
        assert _ParseQueryInput.parse_keys(raw) == columns

    def test_keys_become_plain_columns_when_built(self):
        """A built column or a no-op comparison is its column, alone or in a sequence."""
        assert _ParseQueryInput.parse_keys(col("g")) == (col("g"),)
        assert _ParseQueryInput.parse_keys(where(field="g")) == (col("g"),)
        mixed = _ParseQueryInput.parse_keys(["g", where(field="h"), col("i")])
        assert mixed == (col("g"), col("h"), col("i"))

    def test_keys_are_refused_naming_each_when_constrained_or_labeled(self):
        """Every key carrying a condition, or else a label, is named in one refusal."""
        constrained = [{"a": 1}, "b", where(field="c", value=2).alias("k")]
        labeled = ["b", col("a").alias("x"), where(field="c").alias("y")]
        for raw, match in ((constrained, "type clause"), (labeled, "Cannot label")):
            with pytest.raises(QueryPlanShapeError, match=match) as raised:
                _ParseQueryInput.parse_keys(raw)
            assert not [name for name in ("'a'", "'c'") if name not in str(raised.value)]


class TestParseJoin:
    """:meth:`~._ParseQueryInput._parse_join` normalizes the relational-join inputs."""

    def test_join_is_filled_from_how_raw_grammar_or_a_node_and_empty_otherwise(self):
        """``how`` alone is policy-only, raw grammar builds both sides, and a node passes."""
        right = {"field": "cell_id", "region_key": "regions"}
        raw = {"left": {"field": "alternative"}, "right": right, "how": "left"}
        expected = Join(left=Column(field="alternative"), right=Column(**right), how="left")
        built = Join(how="left")
        assert _ParseQueryInput.parse_inputs(how="left").join == Join(how=JoinType.LEFT)
        assert _ParseQueryInput.parse_inputs(join=raw).join == expected
        assert _ParseQueryInput.parse_inputs(join=built).join is built
        assert _ParseQueryInput.parse_inputs(column="a").join is None

    def test_the_policy_is_rejected_when_how_and_join_are_both_given(self):
        """Supplying both spellings of the join policy is rejected."""
        with pytest.raises(SidusValueError, match="Supply the join policy once"):
            _ParseQueryInput.parse_inputs(join=Join(how="left"), how="left")


class TestParseInputs:
    """:meth:`~._ParseQueryInput.parse_inputs` assembles a whole plan from raw input."""

    def test_each_clause_is_walked_into_its_own_slot_when_a_whole_plan_is_given(self):
        """Each clause fills its own slot, and a flattened extra column appends in order."""
        plan = _ParseQueryInput.parse_inputs(
            column="g",
            where={"w": 1},
            groupby="g",
            column_fields={"field": "b", "agg": "mean"},
        )
        assert plan.column == (col("g"), agg("b", "mean"))
        assert plan.where == where(field="w", value=1)
        assert plan.groupby == GroupBy(keys=(col("g"),))


class TestMerge:
    """Two plans combine additively: projections append, filters AND, grouping appends."""

    def test_the_clauses_append_and_the_filters_join_when_two_plans_merge(self):
        """The left plan's clauses come first and the filters AND in that order."""
        left_where = Where(column=Column(field="a"), value=1)
        right_where = Where(column=Column(field="b"), value=2)
        left = Select(column=(Column(field="a"),), where=left_where)
        right = Select(column=(Column(field="b"),), where=right_where)
        merged = _ParseQueryInput.merge(left, right)
        assert merged.column == (Column(field="a"), Column(field="b"))
        assert merged.where == Logical(operator="and", operands=(left_where, right_where))

    @pytest.mark.parametrize(
        ("left", "right"),
        [({"order": "first_seen"}, {}), ({}, {"order": "first_seen"})],
        ids=["left-ordered", "right-ordered"],
    )
    def test_keys_append_and_one_sides_order_is_kept_when_groupings_merge(self, left, right):
        """Keys new to the left append after it, and the order set on either side is kept."""
        left_plan = Select(groupby=groupby("g", **left))
        right_plan = Select(groupby=groupby("h", "g", **right))
        merged = _ParseQueryInput.merge(left_plan, right_plan).groupby
        assert merged.keys == (col("g"), col("h"))
        assert (merged.groups, merged.order) == (None, "first_seen")

    @pytest.mark.parametrize(
        ("left", "right"),
        [({"groups": ["x"]}, {}), ({"order": "first_seen"}, {"order": "first_seen"})],
        ids=["listed-groups", "two-orders"],
    )
    def test_merge_is_refused_when_groups_are_listed_or_both_set_order(self, left, right):
        """Listed groups cover no appended key, and two orders have no additive reading."""
        plans = (Select(groupby=groupby("g", **left)), Select(groupby=groupby("h", **right)))
        with pytest.raises(SidusValueError, match="cannot merge two groupings"):
            _ParseQueryInput.merge(*plans)

    def test_a_one_sided_clause_is_kept_when_the_other_plan_lacks_it(self):
        """A clause on one side only is carried as is, so an empty plan changes nothing."""
        where_ = Where(column=Column(field="a"), value=1)
        plan = Select(column=(Column(field="a"),), where=where_, join=Join(how="left"))
        listed = groupby("g", groups=["x"])
        assert _ParseQueryInput.merge(plan, Select()) == plan
        assert _ParseQueryInput.merge(Select(), plan) == plan
        assert _ParseQueryInput.merge(Select(groupby=listed), Select()).groupby == listed

    def test_merge_is_refused_when_both_plans_join(self):
        """Two joins have no additive reading, so the merge raises."""
        plans = (Select(join=Join(how="left")), Select(join=Join(how="inner")))
        with pytest.raises(SidusValueError, match="cannot merge two plans that both join"):
            _ParseQueryInput.merge(*plans)
