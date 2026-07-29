"""tests for sidus.tools._operator.py."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from sidus.tools.query._operator import Aggregator, LogicalOperation, Operation, QueryOperator


class TestQueryOperations:
    """Tests for query and logical operator normalization helpers."""

    @pytest.mark.parametrize(
        ("enum_cls", "raw_operator", "expected"),
        [
            (Operation, "eq", Operation.EQ),
            (Operation, "==", Operation.EQ),
            (Operation, "IN", Operation.IN),
            (Operation, Operation.GT, Operation.GT),
            (LogicalOperation, "and", LogicalOperation.AND),
            (LogicalOperation, "&", LogicalOperation.AND),
            (LogicalOperation, "xor", LogicalOperation.XOR),
            (Aggregator, "all", Aggregator.ALL),
        ],
        ids=[
            "operation - check the value of an enum",
            "operation - check a string value as the first alias",
            "operation - check a string value in upper case (case insensitive)",
            "operation - check an enum value",
            "logical - check the value of an enum",
            "logical - check a string value as the first alias",
            "logical - check a string value for the or not operator",
            "aggregator - check the value of an aggregator enum",
        ],
    )
    def test_operator_normalizes_when_valid_input(self, enum_cls, raw_operator, expected):
        """String, alias, and enum inputs normalize to operators."""
        assert enum_cls(raw_operator) == expected


class TestQueryOperatorConstruction:
    """Tests for query operator validation and mask application."""

    def test_normalizes_explicit_none_defaults(self):
        """Explicit None values use the inferred operation and default join."""
        operator = QueryOperator(value=["CD8"], operation=None, join=None, aggregator=None)
        assert operator.operation == Operation.IN
        assert operator.join == LogicalOperation.AND
        assert operator.aggregator is None

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, True), ("*", True), ("CD8", False), ([[np.array([1, 2])]], False)],
    )
    def test_is_noop_returns_expected_value_for_query_value(self, value, expected):
        """None and wildcard values are unconstrained queries."""
        assert QueryOperator(value=value).is_noop() is expected

    def test_normalizes_scalar_value_to_list_when_operation_is_in(self):
        """Explicit IN queries convert scalar values to one-item lists."""
        operator = QueryOperator(value="CD8", operation="in")
        assert operator.operation == Operation.IN
        assert operator.value == ["CD8"]

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ({"value": "CD8", "unknown": True}, "Extra inputs are not permitted"),
            ({"value": "CD8", "operation": "not"}, "Invalid query operator 'not'"),
            (
                {"value": "CD8", "aggregator": "invalid"},
                "Input should be 'all', 'any' or 'mean'",
            ),
            ({"value": ["CD8", "CD4"], "operation": "eq"}, "a single scalar value"),
            ({"value": ["CD8", "CD4"], "operation": "ne"}, "a single scalar value"),
            ({"value": "high", "operation": "gt"}, "a single numeric value"),
            ({"value": ["CD8"], "operation": "between"}, "sequence of two"),
            ({"value": "1,2", "operation": "between"}, "sequence of two"),
            ({"value": [1], "operation": "between"}, "sequence of two"),
            ({"value": [1, 2, 3], "operation": "between"}, "sequence of two"),
        ],
    )
    def test_raises_expected_error_when_query_operator_is_invalid(self, value, expected):
        """Invalid query operators raise the expected error."""
        with pytest.raises(ValidationError, match=expected):
            QueryOperator(**value)

    @pytest.mark.parametrize("operation", ["bitwise_and", "bitwise_or"])
    def test_raises_not_implemented_error_when_operation_is_bitwise(self, operation):
        """Bitwise query operations are intentionally not implemented."""
        with pytest.raises(NotImplementedError, match="not implemented"):
            QueryOperator(value=1, operation=operation)


class TestQueryOperatorApply:
    """Tests for query operator mask application."""

    @pytest.mark.parametrize(
        "container",
        [
            pytest.param(np.asarray, id="numpy"),
            pytest.param(pd.Series, id="pandas"),
        ],
    )
    @pytest.mark.parametrize(
        ("operation", "value", "expected"),
        [
            ("eq", 2, [False, True, False]),
            ("ne", 2, [True, False, True]),
            ("gt", 2, [False, False, True]),
            ("ge", 2, [False, True, True]),
            ("lt", 2, [True, False, False]),
            ("le", 2, [True, True, False]),
            ("in", [1, 3], [True, False, True]),
            ("not_in", [1, 3], [False, True, False]),
            ("between", [1, 2], [True, True, False]),
        ],
    )
    def test_apply_returns_equivalent_mask_for_supported_containers(
        self,
        container,
        operation,
        value,
        expected,
    ):
        """Supported operations have equivalent NumPy and pandas semantics."""
        values = container([1, 2, 3])

        out = QueryOperator(value=value, operation=operation).apply(values)

        np.testing.assert_array_equal(np.asarray(out), expected)

    @pytest.mark.parametrize(
        ("operation", "value"),
        [
            ("eq", 2),
            ("ne", 2),
            ("gt", 2),
            ("ge", 2),
            ("lt", 2),
            ("le", 2),
            ("in", [1, 3]),
            ("not_in", [1, 3]),
            ("between", [1, 2]),
        ],
    )
    def test_apply_returns_exact_complement_when_include_is_false(
        self,
        operation,
        value,
    ):
        """Exclusion inverts the complete pandas matching mask."""
        values = pd.Series([1, 2, 3], index=["a", "b", "c"])
        included = QueryOperator(value=value, operation=operation).apply(values)
        excluded = QueryOperator(
            value=value,
            operation=operation,
            include=False,
        ).apply(values)

        pd.testing.assert_series_equal(excluded, ~included)

    @pytest.mark.parametrize("value", [None, "*"], ids=["none", "wildcard"])
    def test_apply_noop_preserves_series_index(self, value):
        """No-op pandas queries return an aligned all-true mask."""
        values = pd.Series([1, 2, 3], index=["a", "b", "c"])

        out = QueryOperator(value=value).apply(values)

        expected = pd.Series(data=True, index=values.index)
        pd.testing.assert_series_equal(out, expected)

    @pytest.mark.parametrize(
        "container",
        [
            pytest.param(np.asarray, id="numpy"),
            pytest.param(pd.Series, id="pandas"),
        ],
    )
    def test_apply_does_not_mutate_values_or_query_value(self, container):
        """Applying a collection query leaves caller-owned inputs unchanged."""
        values = container([1, 2, 3])
        values_before = values.copy()
        query_value = [1, 3]
        query_value_before = query_value.copy()

        QueryOperator(value=query_value, operation="in").apply(values)

        np.testing.assert_array_equal(np.asarray(values), np.asarray(values_before))
        assert query_value == query_value_before


class TestQueryOperatorJoins:
    """Tests for query operator join application."""

    @pytest.mark.parametrize(
        ("join", "expected"),
        [
            ("and", [False, False, True]),
            ("or", [True, True, True]),
            ("xor", [True, True, False]),
        ],
    )
    def test_apply_join_returns_expected_mask_for_binary_join(self, join, expected):
        """Binary logical joins combine this and existing query masks."""
        values = np.array([True, False, True])
        other = np.array([False, True, True])
        out = QueryOperator(value=2, join=join).apply_join(values, other)
        np.testing.assert_array_equal(out, np.array(expected))


class TestQueryOperatorAggregator:
    """Tests for query operator join application."""

    @pytest.mark.parametrize(
        ("aggregator", "expected"),
        [
            (Aggregator.ALL, False),
            (Aggregator.ANY, True),
            (Aggregator.MEAN, 0.5),
        ],
    )
    def test_aggregator_numpy_returns_expected_reduction(self, aggregator, expected):
        """Aggregators reduce boolean query matches with their NumPy semantics."""
        out = QueryOperator(value=2, aggregator=aggregator).agg([True, False])
        np.testing.assert_array_equal(out, np.array(expected))
