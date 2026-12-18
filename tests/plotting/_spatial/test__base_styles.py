"""Unit tests for base spatial plotting style utilities.

Style parsing and merging are covered at the ``SpatialStyleBase`` seam
(``_merge_dicts`` is its stable internal merge policy); figure and axes
handling at the ``PlotContext`` seam. Test classes follow the source order of
``_base_styles.py``.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes

from sidus.plotting._spatial._base_styles import (
    FontSizeStyle,
    PlotContext,
    SpatialAxes,
    SpatialFigure,
    SpatialStyleBase,
)
from sidus.plotting._spatial._shapes_styles import CellsPolygonGeomStyle, GeomStyle, ShapeStyle
from sidus.tools._query._query import Query
from sidus.tools.elements._elements import BaseElement, SpatialContext
from sidus.utils._spatial import BBox


class TestSpatialStyleBase:
    """Coverage for generic dataclass style parsing and merging."""

    def test_from_element_prefers_element_when_subkey_values_collide(self):
        """Under the sub key the element wins collisions, and keys from either side survive."""
        element = BaseElement.from_inputs(
            name="shape",
            element_id="sampleid_test_shapes",
            element_type="shapes",
            kwargs={"shapes_kwargs": {"lw": 2.0, "alpha": 0.2}},
        )
        style = GeomStyle.from_inputs(kwargs={"shapes_kwargs": {"lw": 1.1, "color": "red"}})

        out = GeomStyle.from_element(element=element, style=style, sub_key="shapes_kwargs")

        assert out.lw == pytest.approx(2.0)
        assert out.color == "red"
        assert out.alpha == pytest.approx(0.2)

    @pytest.mark.parametrize("origin", ["layer", "element"])
    @pytest.mark.parametrize(
        ("keys", "expected"),
        [
            ({"lw": 2.0, "cells_kwargs": {"cmap": "magma"}}, {"lw": 2.0, "cmap": "magma"}),
            ({"alpha": 0.9, "cells_kwargs": {"alpha": 0.5}}, {"alpha": 0.5}),
            ({"hatch": "//", "cells_kwargs": {}}, {"hatch": "//"}),
            ({"legend": True, "cells_kwargs": {}}, {"legend": True}),
            ({"alpha": 0.9, "annotations_kwargs": {"alpha": 0.5}}, {"alpha": 0.9}),
        ],
        ids=["general", "own-wins", "hatch", "legend", "other-type"],
    )
    def test_only_own_mapping_overrides_general_keys_when_merged(self, origin, keys, expected):
        """The own mapping lays over general keys from either source; no mapping is exported."""
        sources = {"layer": {}, "element": {}} | {origin: keys}
        element = BaseElement.from_inputs(
            element_type="shapes", element_id="sampleid_test_cells", kwargs=sources["element"]
        )
        style = ShapeStyle.from_inputs(**sources["layer"])
        #
        out = CellsPolygonGeomStyle.from_element(element, style, "cells_kwargs")
        exported = {**out.to_kwargs(), "cmap": out.cmap}
        assert {key: exported[key] for key in expected} == expected
        not_expected = {"annos_kwargs", "cells_kwargs"}
        assert not exported.keys() & set(not_expected)

    @pytest.mark.parametrize(
        ("old", "new", "expected"),
        [
            (None, {"dpi": 100}, None),
            ("white", {"facecolor": None}, None),
            (None, {"facecolor": "white"}, "white"),
        ],
        ids=["existing-none-kept", "new-none-overrides", "new-value-overrides"],
    )
    def test_from_style_takes_new_when_given_and_keeps_old_otherwise(self, old, new, expected):
        """A keyword, ``None`` included, overrides the style; an unset key keeps its value."""
        out = SpatialFigure.from_style(SpatialFigure(facecolor=old), **new)
        assert out.facecolor == expected

    def test_merge_dicts_skips_none_when_key_is_set_and_keeps_it_otherwise(self):
        """A later ``None`` leaves a set key alone and is kept for a new key."""
        merge = SpatialStyleBase._merge_dicts  # pylint: disable=protected-access
        assert merge({"lw": 1.0}, {"lw": None}) == {"lw": 1.0}
        assert merge({"alpha": 0.5}, {"lw": None}) == {"alpha": 0.5, "lw": None}

    def test_merge_dicts_keeps_only_non_empty_values_when_key_is_guarded(self):
        """An empty query or list neither adds a key nor overwrites one; others are kept."""
        merge = SpatialStyleBase._merge_dicts  # pylint: disable=protected-access
        given = {"where": {"region": "tumor"}, "query": Query({"where": {"region": "tumor"}})}
        assert merge({}, given) == given
        #
        prior = {"column": Query({"column": "1"})}
        assert merge(prior, {"column": Query()}) == prior
        assert not merge({}, {"column": Query()})
        #
        prior = {"column": [{"my_col": "1"}]}
        assert merge(prior, {"column": []}) == prior
        assert not merge({}, {"column": []})


class TestFontSizeStyle:
    """Coverage for font-size derivation and application."""

    def test_derives_sizes_and_sizes_title_when_color_is_none(self):
        """Six sizes derive from the base size, and the title takes the small one."""
        _, ax = plt.subplots()
        ax.set_title("hi")
        fs = FontSizeStyle(fontsize=10)

        fs.handle_fontsizes(ax, color=None)

        assert fs.x_large == 12
        assert fs.large == 11
        assert fs.medium == 10
        assert fs.small == 9
        assert fs.x_small == 8
        assert fs.xx_small == 7
        assert ax.title.get_fontsize() == pytest.approx(9.0)

    def test_skip_derivation_when_fontsize_is_none(self):
        """No derived sizes should be forced when fontsize is disabled."""
        fs = FontSizeStyle(fontsize=None)
        assert fs.medium is None
        assert fs.small is None


class TestSpatialAxesExtent:
    """Coverage for origin-aware extent conversion."""

    @pytest.mark.parametrize(
        ("origin", "expected"),
        [("upper", [0.0, 10.0, 8.0, 2.0]), ("lower", [0.0, 10.0, 2.0, 8.0])],
        ids=["upper", "lower"],
    )
    def test_extent_puts_ymin_on_top_when_upper_and_bottom_otherwise(self, origin, expected):
        """The extent places ymin where imshow draws row 0 for the origin."""
        style = SpatialAxes(origin=origin)
        bbox = BBox(xmin=0.0, xmax=10.0, ymin=2.0, ymax=8.0)
        assert style.bounds_to_extent(bbox) == expected

    def test_bounds_to_extent_raises_when_origin_is_invalid(self):
        """An origin other than upper or lower fails fast."""
        style = SpatialAxes(origin="middle")
        with pytest.raises(ValueError, match="Invalid origin"):
            style.bounds_to_extent(BBox())


class TestPlotContext:
    """Coverage for figure/axes and font handling context behavior."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Build a context whose bbox spans x 0 to 10 and y 2 to 8."""
        # pylint: disable=attribute-defined-outside-init
        bbox = BBox(xmin=0.0, xmax=10.0, ymin=2.0, ymax=8.0)
        self.context = SpatialContext(coordinate_system="global", bbox=bbox)

    @staticmethod
    def _read_axes_pixels(ax: Axes) -> tuple[tuple[int, ...], bool, bool]:
        """Draw the figure of ``ax`` and read its centre RGB and its dark pixels.

        Returns the centre RGB and whether a dark pixel, one with a red channel below 255,
        falls inside and outside the title box.
        """
        ax.figure.canvas.draw()
        # rows flipped so a row index is a display y
        rgb = np.asarray(ax.figure.canvas.buffer_rgba())[::-1, :, :3]
        x_mid, y_mid = ax.get_window_extent().get_points().mean(axis=0).astype(int)
        title = ax.title.get_window_extent().padded(2)
        rows, cols = np.indices(rgb.shape[:2])
        in_title = (
            (cols >= title.x0) & (cols <= title.x1) & (rows >= title.y0) & (rows <= title.y1)
        )
        dark = rgb[..., 0] < 255
        return (
            tuple(rgb[y_mid, x_mid]),
            bool(dark[in_title].any()),
            bool(dark[~in_title].any()),
        )

    def test_builds_figure_from_style_when_no_axes_is_given(self):
        """The figure takes the routed size and dpi."""
        fig_kwargs = {"figsize": (4, 2), "dpi": 50}
        plot_context = PlotContext(context=self.context, fig_kwargs=fig_kwargs)
        plot_context.create_axes()

        assert plot_context.fig_style.viewport_size == (100, 200)
        assert tuple(plot_context.figure.get_size_inches()) == (4.0, 2.0)
        assert plot_context.figure.dpi == 50
        assert plot_context.ax.figure is plot_context.figure

    @pytest.mark.parametrize("provided", [False, True], ids=["created", "provided"])
    @pytest.mark.parametrize(
        ("axes_kwargs", "center", "decorated"),
        [
            ({}, (255, 255, 0), False),
            ({"axes_visible": False}, (255, 255, 0), False),
            ({"axes_visible": False, "facecolor": "red"}, (255, 0, 0), False),
            ({"axes_visible": True}, (255, 255, 255), True),
            ({"axes_visible": True, "facecolor": "red"}, (255, 0, 0), True),
        ],
        ids=["default", "hidden", "hidden-red", "visible", "visible-red"],
    )
    def test_draws_face_and_decorations_by_visibility(
        self, provided, axes_kwargs, center, decorated
    ):
        """Hidden axes draw only the title and a set face; visible axes draw ticks and labels.

        Axes are hidden by default. On a yellow figure, black ticks, spines, and labels
        lower the red channel, which a white, red, or yellow pixel keeps at 255.
        """
        fig_kwargs = {"figsize": (2, 2), "dpi": 100, "facecolor": "yellow"}
        ax = plt.subplots(**fig_kwargs)[1] if provided else None
        plot_context = PlotContext(
            context=self.context, ax=ax, fig_kwargs=fig_kwargs, axes_kwargs=axes_kwargs
        )
        plot_context.set_axes_extent()
        plot_context.ax.set(title="title", xlabel="x", ylabel="y")
        plot_context.handle_fontsizes()
        plot_context.toggle_axes_visibility()

        assert self._read_axes_pixels(plot_context.ax) == (center, True, decorated)

    def test_adopts_a_provided_axes_and_its_figure(self):
        """A provided ax is reused along with its parent figure."""
        fig, ax = plt.subplots()
        plot_context = PlotContext(context=self.context, ax=ax)
        plot_context.create_axes()
        assert plot_context.ax is ax
        assert plot_context.figure is fig

    @pytest.mark.parametrize(
        ("origin", "ylim"),
        [("upper", (8.0, 2.0)), ("lower", (2.0, 8.0))],
        ids=["upper", "lower"],
    )
    def test_orients_limits_by_origin_and_labels_white_when_face_is_black(self, origin, ylim):
        """Limits follow the extent for the origin, and tick labels contrast a black face."""
        kwargs = {"fig_kwargs": {"facecolor": "black"}, "axes_kwargs": {"origin": origin}}
        plot_context = PlotContext(context=self.context, **kwargs)
        plot_context.set_axes_extent()
        plot_context.handle_fontsizes()

        assert plot_context.ax.get_xlim() == (0.0, 10.0)
        assert plot_context.ax.get_ylim() == ylim
        tick_labels = plot_context.ax.get_xticklabels()
        assert tick_labels
        assert all(label.get_color() == "white" for label in tick_labels)
