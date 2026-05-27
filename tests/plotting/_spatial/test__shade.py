"""Unit tests for datashader aggregation style logic."""

import pandas as pd
import pytest

from sidus.plotting._spatial._shade import (
    DataShadeStyle,
    DiscreteDataShadeStyle,
)


class _DummyData:
    """Minimal table-like object used for agg selection tests."""

    def __init__(self, columns: set[str] | None = None):
        self._columns = columns or set()

    def __contains__(self, key: str) -> bool:
        return key in self._columns

    def get(self, key: str):
        """Simulate retrieval of precomputed agg metadata."""
        if key != "agg":
            raise KeyError(key)
        return "precomputed-agg"


class TestDataShadeStyleAgg:
    """Continuous aggregation behavior."""

    def test_should_use_count_when_agg_none_and_no_column(self):
        """Default to count aggregation when no column is provided."""
        style = DataShadeStyle(agg=None)
        agg = style.get_agg_func(_DummyData(), column=None)
        assert "count" in repr(agg).lower()

    def test_should_use_mean_when_agg_none_and_column(self):
        """Default to mean aggregation when a column is provided."""
        style = DataShadeStyle(agg=None)
        agg = style.get_agg_func(_DummyData(), column="value")
        assert "mean" in repr(agg).lower()

    @pytest.mark.parametrize("agg_name", ["mean", "sum"])
    def test_should_require_column_for_numeric_agg(self, agg_name):
        """Raise when numeric agg is requested without an input column."""
        style = DataShadeStyle(agg=agg_name)
        with pytest.raises(ValueError, match="requires a column"):
            style.get_agg_func(_DummyData(), column=None)

    def test_should_support_count_with_or_without_column(self):
        """Allow explicit count agg regardless of column presence."""
        style = DataShadeStyle(agg="count")
        assert "count" in repr(style.get_agg_func(_DummyData(), None)).lower()
        assert (
            "count" in repr(style.get_agg_func(_DummyData(), "value")).lower()
        )

    def test_should_use_precomputed_agg_column_when_present(self):
        """Prefer precomputed agg metadata over style-derived agg selection."""
        style = DataShadeStyle(agg="sum")
        agg = style.get_agg_func(_DummyData(columns={"agg"}), column="value")
        assert agg == "precomputed-agg"

    def test_should_reject_invalid_agg_method(self):
        """Validate agg method names against supported continuous options."""
        with pytest.raises(ValueError, match="Invalid agg method"):
            DataShadeStyle(agg="median")

    def test_should_convert_fractional_alpha_to_255_space(self):
        """Fractional alpha values should convert to 0-255 opacity."""
        style = DataShadeStyle(alpha=0.5)
        assert style.alpha == 127

    def test_should_reject_non_string_non_callable_agg_type(self):
        """Non-string/non-callable agg values should raise a type error."""
        with pytest.raises(TypeError, match="must be a string or a callable"):
            DataShadeStyle(agg=123)

    def test_should_coerce_spread_and_dynspread_from_numeric_or_mapping(self):
        """Spread/dynspread inputs should normalize to style objects."""
        style = DataShadeStyle(
            spread=2, dynspread={"threshold": 0.2, "max_px": 4}
        )
        assert style.spread.px == 2
        assert style.dynspread.threshold == pytest.approx(0.2)
        assert style.dynspread.max_px == 4

    def test_should_reject_invalid_spread_input_type(self):
        """Invalid spread input types should raise a validation error."""
        with pytest.raises(ValueError, match="must be a DataShadeSpread"):
            DataShadeStyle(spread="bad")

    def test_should_compute_canvas_size_from_total_bounds(self, points_gdf):
        """Canvas size should be derived from bounds and canvas scaling."""
        style = DataShadeStyle(canvas_scaling=128)
        height, width, bounds = style.compute_canvas_size(points_gdf)
        assert (height, width) == (2, 2)
        assert tuple(bounds) == (0.0, 0.0, 256.0, 256.0)


class TestDiscreteDataShadeStyleAgg:
    """Discrete aggregation behavior."""

    def test_should_only_allow_count_string(self):
        """Reject unsupported string agg names for discrete aggregation."""
        with pytest.raises(ValueError, match="Invalid agg method"):
            DiscreteDataShadeStyle(agg="mean")

    def test_should_convert_column_to_category_and_return_by_count(self):
        """Coerce non-categorical columns then aggregate with by/count."""
        style = DiscreteDataShadeStyle()
        data = pd.DataFrame({"label": ["a", "b", "a"]})
        agg = style.get_agg_func(data, column="label")
        assert "by" in repr(agg).lower()
        assert "count" in repr(agg).lower()

    def test_should_support_callable_agg(self):
        """Allow a callable to supply a custom discrete reduction."""
        calls = []

        def _callable(column):
            calls.append(column)
            return "custom-agg"

        style = DiscreteDataShadeStyle(agg=_callable)
        data = pd.DataFrame({"label": ["a", "b", "a"]})
        out = style.get_agg_func(data, column="label")
        assert calls == ["label"]
        assert out == "custom-agg"

    def test_should_raise_when_callable_returns_none(self):
        """Discrete callable agg must return a valid datashader reduction."""

        def _callable(_):
            return None

        style = DiscreteDataShadeStyle(agg=_callable)
        data = pd.DataFrame({"label": ["a", "b"]})
        with pytest.raises(
            ValueError, match="must return a datashader reduction"
        ):
            style.get_agg_func(data, column="label")
