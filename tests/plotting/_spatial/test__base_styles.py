"""Unit tests for base spatial plotting style utilities."""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import pytest

from sidus.plotting._spatial._base_styles import (
    FontSizeStyle,
    PlotContext,
    ShapeStyle,
    SpatialAxes,
    SpatialObjectStyle,
    SpatialStyleBase,
)
from sidus.plotting._spatial._geoms import GeomStyle
from sidus.shared.utils.sdata_utils import BBox
from sidus.tools.elements._elements import (
    BaseElement,
    SpatialContext,
    TargetConfig,
)

# pylint: disable=protected-access


class TestSpatialStyleBase:
    """Coverage for generic dataclass style parsing and merging."""

    def test_should_parse_known_fields_and_preserve_unknown_kwargs(self):
        """Unknown style inputs should remain in kwargs."""
        style = SpatialAxes.from_inputs(axes_visible=False, foo="bar")
        assert style.axes_visible is False
        assert style.kwargs["foo"] == "bar"

    def test_should_merge_element_and_style_with_subkey_precedence(self):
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

        out = GeomStyle.from_element(
            data="data", element=element, style=style, sub_key="shapes_kwargs"
        )

        assert out.lw == pytest.approx(2.0)
        assert out.color == "red"
        assert out.alpha == pytest.approx(0.2)

    def test_should_keep_first_column_mapping_when_new_value_is_index(self):
        """Special-case merge should keep prior column mapping."""
        merged = SpatialStyleBase._merge_dicts(
            {"column": {"my_col": 1}}, {"column": {"index": 1}}
        )
        assert merged["column"] == {"my_col": 1}


class TestFontSizeStyle:
    """Coverage for font-size derivation and application."""

    def test_should_derive_relative_fontsizes_from_base_fontsize(self):
        """Relative fontsize attributes should derive from base fontsize."""
        fs = FontSizeStyle(fontsize=10)
        assert fs.x_large == 12
        assert fs.large == 11
        assert fs.medium == 10
        assert fs.small == 9
        assert fs.x_small == 8
        assert fs.xx_small == 7

    def test_should_skip_derivation_when_fontsize_is_none(self):
        """No derived sizes should be forced when fontsize is disabled."""
        fs = FontSizeStyle(fontsize=None)
        assert fs.medium is None
        assert fs.small is None


class TestPlotContext:
    """Coverage for figure/axes and font handling context behavior."""

    def test_should_create_axes_and_toggle_visibility(self):
        """Context should create axes and apply visibility style."""
        context = SpatialContext(
            coordinate_system="global",
            bbox=BBox.from_input((0.0, 0.0, 10.0, 10.0)),
        )
        plot_context = PlotContext(
            context=context,
            axes_visible=False,
            fig_kwargs={"figsize": (2, 3), "dpi": 100},
        )
        fig, ax = plot_context.get_axes()
        assert fig is plot_context.figure
        assert ax is plot_context.ax
        assert ax.axison is False

    def test_should_reuse_provided_axes_and_set_figure(self):
        """When axes are provided, create_axes should reuse their figure."""
        context = SpatialContext(
            coordinate_system="global",
            bbox=BBox.from_input((0.0, 0.0, 1.0, 1.0)),
        )
        fig, ax = plt.subplots()
        plot_context = PlotContext(context=context, ax=ax)
        plot_context.create_axes()
        assert plot_context.ax is ax
        assert plot_context.figure is fig

    def test_should_compute_viewport_size_from_figsize_and_dpi(self):
        """Viewport size should use (height, width) pixels."""
        context = SpatialContext(
            coordinate_system="global",
            bbox=BBox.from_input((0.0, 0.0, 1.0, 1.0)),
        )
        plot_context = PlotContext(
            context=context, fig_kwargs={"figsize": (4, 2), "dpi": 50}
        )
        assert plot_context.viewport_size == (100, 200)


class TestSpatialObjectStyle:
    """Coverage for plot title generation and deprecated shape options."""

    def test_should_build_plot_title_with_column_and_groups(self):
        """Plot titles should include element label, color key, and filters."""
        style = SpatialObjectStyle()
        element = SimpleNamespace(
            element_id="sampleid_test_shapes",
            column={
                "phenotype": TargetConfig.from_inputs("phenotype", "T-cell")
            },
            groups={
                "region": TargetConfig.from_inputs(
                    "region", ["tumor", "stroma"]
                )
            },
        )
        title = style.plot_title([element])
        assert "Sampleid Test Shapes" in title
        assert "color by" in title
        assert "filtered on" in title

    def test_should_use_sample_fallback_when_no_elements(self):
        """When no elements are present, sample IDs should define the title."""
        style = SpatialObjectStyle()
        title = style.plot_title([], samples=["pt15"])
        assert "Sample ID" in title

    def test_should_set_backend_and_log_when_using_deprecated_backend_flags(
        self, caplog
    ):
        """Deprecated as_datashader/as_geopandas flags should set backend."""
        with caplog.at_level("WARNING", logger="sidus"):
            style = ShapeStyle(as_datashader=True)
        assert style.backend == "datashader"
        assert "deprecated" in caplog.text.lower()
