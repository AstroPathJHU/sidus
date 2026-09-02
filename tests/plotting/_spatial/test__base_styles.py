"""Unit tests for base spatial plotting style utilities.

Style parsing and merging are covered at the ``SpatialStyleBase`` seam
(``_merge_dicts`` is its stable internal merge policy); figure and axes
handling at the ``PlotContext`` seam. Test classes follow the source order of
``_base_styles.py``.
"""

import matplotlib.pyplot as plt
import pytest

from sidus.plotting._spatial._base_styles import (
    FontSizeStyle,
    PlotContext,
    SpatialAxes,
    SpatialStyleBase,
)
from sidus.plotting._spatial._shapes_styles import GeomStyle
from sidus.tools.elements._elements import BaseElement, SpatialContext
from sidus.tools.query._query import Query
from sidus.utils._spatial import BBox

# pylint: disable=protected-access


class TestSpatialStyleBase:
    """Coverage for generic dataclass style parsing and merging."""

    def test_parse_known_fields_and_preserve_unknown_kwargs(self):
        """Unknown style inputs should remain in kwargs."""
        style = SpatialAxes.from_inputs(axes_visible=False, foo="bar")
        assert style.axes_visible is False
        assert style.kwargs["foo"] == "bar"

    def test_merge_element_and_style_with_subkey_precedence(self):
        """from_element should merge style/element kwargs with precedence."""
        element = BaseElement.from_inputs(
            name="shape",
            element_id="sampleid_test_shapes",
            element_type="shapes",
            kwargs={"shapes_kwargs": {"lw": 2.0, "alpha": 0.2}},
        )
        style = GeomStyle.from_inputs(
            kwargs={"shapes_kwargs": {"lw": 1.1, "color": "red"}},
            backend="geopandas",
        )

        out = GeomStyle.from_element(element=element, style=style, sub_key="shapes_kwargs")

        assert out.lw == pytest.approx(2.0)
        assert out.color == "red"
        assert out.alpha == pytest.approx(0.2)

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            pytest.param("column", "phenotype", id="str-column"),
            pytest.param("where", {"region": "tumor"}, id="mapping-where"),
        ],
    )
    def test_merge_dicts_keeps_non_empty_values(self, key, value):
        """`_merge_dicts` keeps any non-empty value, not just whitelisted types."""
        assert SpatialStyleBase._merge_dicts({}, {key: value}) == {key: value}

    def test_merge_dicts_keeps_a_where_only_query(self):
        """A query carrying only a filter is non-empty and survives the merge."""
        query = Query({"where": {"region": "tumor"}})
        assert SpatialStyleBase._merge_dicts({}, {"query": query}) == {"query": query}

    def test_merge_dicts_drops_empty_values_and_keeps_prior_ones(self):
        """An empty query or list never overwrites a prior value and adds no key."""
        prior = {"column": Query({"column": "1"})}
        assert SpatialStyleBase._merge_dicts(prior, {"column": Query()}) == prior
        assert SpatialStyleBase._merge_dicts({}, {"column": Query()}) == {}
        #
        prior = {"column": [{"my_col": "1"}]}
        assert SpatialStyleBase._merge_dicts(prior, {"column": []}) == prior
        assert SpatialStyleBase._merge_dicts({}, {"column": []}) == {}


class TestFontSizeStyle:
    """Coverage for font-size derivation and application."""

    def test_derive_relative_fontsizes_from_base_fontsize(self):
        """Relative fontsize attributes should derive from base fontsize."""
        fs = FontSizeStyle(fontsize=10)
        assert fs.x_large == 12
        assert fs.large == 11
        assert fs.medium == 10
        assert fs.small == 9
        assert fs.x_small == 8
        assert fs.xx_small == 7

    def test_skip_derivation_when_fontsize_is_none(self):
        """No derived sizes should be forced when fontsize is disabled."""
        fs = FontSizeStyle(fontsize=None)
        assert fs.medium is None
        assert fs.small is None

    def test_applies_sizes_when_color_is_none(self):
        """Font sizing should not fail when no color override is given."""
        _, ax = plt.subplots()
        ax.set_title("hi")
        fs = FontSizeStyle(fontsize=10)

        fs.handle_fontsizes(ax, color=None)

        assert ax.title.get_fontsize() == pytest.approx(fs.small)


class TestSpatialAxesExtent:
    """Coverage for origin-aware extent conversion."""

    @pytest.mark.parametrize(
        ("origin", "expected"),
        [
            # matplotlib "upper": row 0 at top, so ymin goes in the top slot.
            ("upper", [0.0, 10.0, 8.0, 2.0]),
            # matplotlib "lower": row 0 at bottom, so ymin goes in the bottom slot.
            ("lower", [0.0, 10.0, 2.0, 8.0]),
        ],
    )
    def test_bounds_to_extent_follows_matplotlib_origin(self, origin, expected):
        """Extent should place ymin where imshow draws row 0 for the origin."""
        style = SpatialAxes(origin=origin)
        bbox = BBox(xmin=0.0, xmax=10.0, ymin=2.0, ymax=8.0)
        assert style.bounds_to_extent(bbox) == expected

    def test_bounds_to_extent_raises_for_invalid_origin(self):
        """Unknown origin values should fail fast."""
        style = SpatialAxes(origin="middle")
        with pytest.raises(ValueError, match="Invalid origin 'middle'"):
            style.bounds_to_extent(BBox())


class TestPlotContext:
    """Coverage for figure/axes and font handling context behavior."""

    def test_create_axes_and_toggle_visibility(self):
        """Context should create axes and apply visibility style."""
        context = SpatialContext(
            coordinate_system="global",
            bbox=BBox.from_input((0.0, 0.0, 10.0, 10.0)),
        )
        plot_context = PlotContext(
            context=context,
            axes_kwargs={"axes_visible": False},
            fig_kwargs={"figsize": (2, 3), "dpi": 100},
        )
        plot_context.create_axes()
        assert isinstance(plot_context.figure, plt.Figure)
        assert isinstance(plot_context.ax, plt.Axes)
        #
        plot_context.toggle_axes_visibility()
        assert plot_context.ax.axison is False

    def test_derives_viewport_size_from_figsize_and_dpi(self):
        """Viewport size should use (height, width) pixels."""
        context = SpatialContext(
            coordinate_system="global",
            bbox=BBox.from_input((0.0, 0.0, 1.0, 1.0)),
        )
        plot_context = PlotContext(context=context, fig_kwargs={"figsize": (4, 2), "dpi": 50})
        assert plot_context.fig_style.viewport_size == (100, 200)

    def test_adopts_a_provided_axes_and_its_figure(self):
        """A provided ax is reused along with its parent figure."""
        context = SpatialContext(
            coordinate_system="global",
            bbox=BBox.from_input((0.0, 0.0, 1.0, 1.0)),
        )
        fig, ax = plt.subplots()
        plot_context = PlotContext(context=context, ax=ax)
        plot_context.create_axes()
        assert plot_context.ax is ax
        assert plot_context.figure is fig

    @pytest.mark.parametrize(
        ("origin", "expected_ylim"),
        [("upper", (8.0, 2.0)), ("lower", (2.0, 8.0))],
    )
    def test_set_axes_extent_orients_y_axis_by_origin(self, origin, expected_ylim):
        """Axis limits should run downward for 'upper' and upward for 'lower'."""
        context = SpatialContext(
            coordinate_system="global",
            bbox=BBox(xmin=0.0, xmax=10.0, ymin=2.0, ymax=8.0),
        )
        plot_context = PlotContext(context=context, axes_kwargs={"origin": origin})
        plot_context.set_axes_extent()
        assert plot_context.ax.get_xlim() == pytest.approx((0.0, 10.0))
        assert plot_context.ax.get_ylim() == pytest.approx(expected_ylim)

    def test_colors_tick_labels_to_contrast_a_dark_facecolor(self):
        """handle_fontsizes derives white tick labels from a black figure facecolor."""
        context = SpatialContext(
            coordinate_system="global",
            bbox=BBox(xmin=0.0, xmax=10.0, ymin=2.0, ymax=8.0),
        )
        plot_context = PlotContext(context=context, fig_kwargs={"facecolor": "black"})
        plot_context.set_axes_extent()
        #
        plot_context.handle_fontsizes()
        #
        tick_labels = plot_context.ax.get_xticklabels()
        assert tick_labels
        assert all(label.get_color() == "white" for label in tick_labels)
