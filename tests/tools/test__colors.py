"""Tests for Sidus color map normalization utilities."""

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from matplotlib import colormaps
from matplotlib import colors as mcolors

from sidus.logging.exceptions import ColorMapError, SidusTypeError
from sidus.shared._enums import PlotBackend
from sidus.testing import (
    ImageConfig,
    LabelsConfig,
    create_image,
    create_labels,
    refuse_compute,
)
from sidus.tools._colors import (
    Color,
    ColorMapNormalizer,
    ColorSelector,
    ColorTransform,
    LabelsColorTransform,
    MultiChannelAsinhNorm,
    validate_dataframe_cmap,
    validate_image_cmap,
    validate_labels_cmap,
)


class TestColor:
    """`Color.from_color_input` normalizes one colour into float RGB and hex."""

    @pytest.mark.parametrize(
        ("color", "rgb", "hexcode"),
        [
            ("blue", (0.0, 0.0, 1.0), "#0000ff"),
            ((0.0, 1.0, 0.0), (0.0, 1.0, 0.0), "#00ff00"),
            ((0, 0, 255), (0.0, 0.0, 1.0), "#0000ff"),
            ((1.0, 0.0, 0.0, 0.5), (1.0, 0.0, 0.0), "#ff0000"),
        ],
        ids=["named-colour", "float-rgb", "byte-rgb", "float-rgba-drops-alpha"],
    )
    def test_returns_float_rgb_and_hex_when_colour_form_varies(self, color, rgb, hexcode):
        """Names and float or byte tuples land on the same RGB and hex; alpha is dropped."""
        out = Color.from_color_input(color)

        assert out.rgb == pytest.approx(rgb)
        assert out.hex == hexcode

    @pytest.mark.parametrize(
        ("color", "match"),
        [
            pytest.param((1, 2), "must be of size 3 or 4", id="two-components"),
            pytest.param((-1, 0, 0), "cannot contain NaN or negative", id="negative"),
            pytest.param((300, 0, 0), "must be in the range", id="byte-above-255"),
        ],
    )
    def test_raises_when_colour_values_are_invalid(self, color, match):
        """Wrong lengths, negative components, and out-of-range bytes are rejected."""
        with pytest.raises(ValueError, match=match):
            Color.from_color_input(color)

    def test_returns_empty_colour_when_input_is_null(self):
        """``None`` and NaN are missing colours and normalize to empty RGB and hex."""
        assert Color.from_color_input(None) == Color(rgb=None, hex=None)
        assert Color.from_color_input(np.nan) == Color(rgb=None, hex=None)


class TestColorSelector:
    """`ColorSelector.select_distinct_colors` extends a palette from a fallback colormap."""

    @pytest.mark.parametrize(
        "fallback_cmap",
        [
            pytest.param("cet_glasbey", id="matplotlib-registered"),
            pytest.param("glasbey", id="colorcet-name"),
            pytest.param("jet", id="segmented"),
            pytest.param(colormaps["cet_glasbey"], id="colormap-instance"),
        ],
    )
    def test_extends_the_palette_when_the_fallback_form_varies(self, fallback_cmap):
        """Every fallback form supplies hex colours after the base colour, kept as given."""
        selected = ColorSelector().select_distinct_colors(
            3, cmap=["red"], fallback_cmap=fallback_cmap
        )

        assert selected[0] == "red"
        assert len(selected) == 3
        assert all(mcolors.to_hex(color) == color for color in selected[1:])

    @pytest.mark.parametrize("cmap", [None, ["#d70000"]], ids=["no-base", "base-in-colormap"])
    def test_walks_the_colormap_in_order_when_base_is_absent_or_excluded(self, cmap):
        """Selection follows colormap order and skips a base colour drawn from it."""
        selected = ColorSelector().select_distinct_colors(
            3, cmap=cmap, fallback_cmap="cet_glasbey_dark"
        )

        assert selected == ["#d70000", "#8c3cff", "#028800"]

    @pytest.mark.parametrize(
        ("fallback_cmap", "error", "match"),
        [
            pytest.param("no_such_map", ColorMapError, "Unknown colormap", id="unknown-name"),
            pytest.param(3, SidusTypeError, "fallback_cmap", id="not-a-colormap"),
        ],
    )
    def test_raises_when_the_fallback_cannot_be_resolved(self, fallback_cmap, error, match):
        """An unknown name or a non-colormap value is rejected before any colour is drawn."""
        with pytest.raises(error, match=match):
            ColorSelector().select_distinct_colors(
                3, cmap=["#ff0000"], fallback_cmap=fallback_cmap
            )


class TestColorMapNormalizerInputs:
    """Every supported colormap input normalizes to the same ordered colours."""

    @pytest.mark.parametrize(
        ("build", "data", "expected"),
        [
            (pd.DataFrame, {"g": ["b", "a"], "color": ["red", "tan"]}, ["#ff0000", "#d2b48c"]),
            (str, "tab10", ["#1f77b4", "#ff7f0e"]),
            (list, ["red", "blue"], ["#ff0000", "#0000ff"]),
        ],
        ids=["dataframe", "colormap-name", "named-colours"],
    )
    def test_exports_present_colours_when_input_type_varies(self, build, data, expected):
        """A DataFrame, a colormap name, and a colour sequence export in category order."""
        normalizer = ColorMapNormalizer(build(data), categories=("b", "a"), column_name="g")

        assert normalizer.to_bokeh() == expected

    def test_keeps_the_colormap_when_a_column_is_continuous(self):
        """A continuous column keeps a named or instance colormap; bokeh samples it whole."""
        cmap = mcolors.LinearSegmentedColormap.from_list("two", ["red", "blue"])
        named = ColorMapNormalizer("Blues", column_name="score")
        instance = ColorMapNormalizer(cmap, column_name="score")
        hexes = named.to_bokeh()

        assert (named.to_geopandas().name, named.to_datashader().name) == ("Blues", "Blues")
        assert instance.to_geopandas() is cmap
        assert instance.to_datashader() is cmap
        assert (len(hexes), hexes[0], hexes[-1]) == (256, "#f7fbff", "#08306b")

    @pytest.mark.parametrize(
        ("cats", "column", "n_colours", "first"),
        [
            (("b", "a"), "group", 2, "#1f77b4"),
            (None, "score", 256, "#440154"),
            (None, None, 100, "#a2450a"),
        ],
        ids=["categorical", "continuous", "unknown"],
    )
    def test_defaults_by_what_is_known_when_cmap_is_none(self, cats, column, n_colours, first):
        """Categories default to tab10, a column to viridis, neither to a seeded palette."""
        out = ColorMapNormalizer(None, categories=cats, column_name=column).to_bokeh()

        assert (len(out), out[0]) == (n_colours, first)

    @pytest.mark.parametrize(
        "kwargs",
        [{"categories": ("a", "b")}, {"column_name": "score"}],
        ids=["categorical", "continuous"],
    )
    def test_resolves_colorcet_and_rejects_unknown_when_cmap_is_a_name(self, kwargs):
        """A colorcet name resolves and an unknown name raises, categorical or continuous."""
        out = ColorMapNormalizer("glasbey", **kwargs).to_geopandas()

        assert [mcolors.to_hex(color) for color in out([0, 1])] == ["#d70000", "#8c3cff"]
        with pytest.raises(ColorMapError, match="Unknown colormap"):
            ColorMapNormalizer("no_such_map", **kwargs).to_geopandas()

    def test_samples_evenly_when_colormap_is_segmented(self):
        """A segmented colormap yields its endpoints and evenly spaced interior colours."""
        out = ColorMapNormalizer("Blues", categories=("a", "b", "c")).to_bokeh()

        assert out == ["#f7fbff", "#6aaed6", "#08306b"]

    @pytest.mark.parametrize(
        ("build", "data", "column", "present", "match"),
        [
            (pd.DataFrame, {"group": ["a"], "color": ["red"]}, "x", None, "'color' column"),
            (pd.DataFrame, {"group": ["a"], "fill": ["red"]}, "group", None, "'color' column"),
            (list, ["red"], None, None, "does not have enough colors"),
            (dict, {"a": "red"}, None, None, "A color must be provided"),
            (dict, {"a": "red"}, None, ("b",), r"present categories=\['b'\]"),
        ],
        ids=[
            "dataframe-unknown-column",
            "dataframe-lacks-color-column",
            "sequence-too-short",
            "mapping-lacks-a-category",
            "mapping-lists-present-categories",
        ],
    )
    def test_raises_when_cmap_does_not_align(self, build, data, column, present, match):
        """A misaligned colormap is rejected; a mapping error lists the present categories."""
        normalizer = ColorMapNormalizer(
            build(data), categories=("a", "b"), column_name=column, present_cats=present
        )

        with pytest.raises(ValueError, match=match):
            normalizer.to_bokeh()


class TestColorMapNormalizerCategories:
    """Colours follow the declared category order, and every category is accounted for."""

    @pytest.mark.parametrize(
        ("n_colours", "present", "expected"),
        [
            (2, ("b", "c"), [None, "#ff0000", "#008000", None]),
            (3, ("b", "c"), ["#ff0000", "#008000", "#0000ff", None]),
            (5, ("b", "c"), ["#ff0000", "#008000", "#0000ff", "#ffffff"]),
            (3, ("c", "d"), [None, None, "#ff0000", "#008000"]),
        ],
        ids=["present-only", "reaches-present", "drops-extras", "drops-extras-over-present"],
    )
    def test_aligns_sequence_to_declared_when_it_reaches_present_and_present_otherwise(
        self, n_colours, present, expected
    ):
        """Colour k goes to declared category k, or to present category k as a fallback.

        A sequence that cannot reach every present category is laid over the present
        categories instead, still in declared order; extra colours are dropped either way.
        """
        cmap = ["red", "green", "blue", "white", "black"][:n_colours]
        categories = ("a", "b", "c", "d")

        declared = ColorMapNormalizer(cmap, categories=categories, present_cats=present)
        permuted = ColorMapNormalizer(cmap, categories=categories, present_cats=present[::-1])

        assert declared.to_bokeh() == expected
        assert permuted.to_bokeh() == expected

    def test_repeats_listed_colormap_over_declared_when_a_sequence_would_align(self):
        """Two colours repeat over every declared category as a colormap, not as a sequence.

        A sequence of the same colours aligns to the present categories instead.
        """
        cats, present = ("a", "b", "c", "d"), ("b", "c")
        colormap = mcolors.ListedColormap(["red", "blue"])

        repeated = ColorMapNormalizer(colormap, categories=cats, present_cats=present)
        aligned = ColorMapNormalizer(["red", "blue"], categories=cats, present_cats=present)

        assert repeated.to_bokeh() == ["#ff0000", "#0000ff", "#ff0000", "#0000ff"]
        assert aligned.to_bokeh() == [None, "#ff0000", "#0000ff", None]

    def test_orders_mapping_by_declared_when_given_and_sorted_keys_otherwise(self):
        """Declared order wins over insertion order; without categories the keys are sorted."""
        cmap, cats = {"b": "#0000ff", "a": "#ff0000", "extra": "#00ff00"}, ("extra", "b", "a")
        normalizer = ColorMapNormalizer(cmap, categories=cats, present_cats=("b", "a"))

        declared = normalizer.to_datashader()
        unordered = ColorMapNormalizer(cmap).to_datashader()

        red, blue, lime = (255, 0, 0), (0, 0, 255), (0, 255, 0)
        assert list(declared.items()) == [("extra", lime), ("b", blue), ("a", red)]
        assert list(unordered.items()) == [("a", red), ("b", blue), ("extra", lime)]

    def test_exports_a_sequence_as_a_list_when_no_categories_are_given(self):
        """A colour sequence without categories has nothing to key on, so it stays a list."""
        out = ColorMapNormalizer(["red", "blue"]).to_datashader()

        assert out == [(255, 0, 0), (0, 0, 255)]

    def test_exports_span_declared_categories_when_a_mapping_lacks_some(self):
        """Every export spans the declared categories in order, whatever the present order.

        A category without a colour is black in every export but bokeh, which keeps ``None``.
        """
        mapping, cats = {"b": "lime", "c": "blue"}, ("a", "b", "c", "d")
        normalizer = ColorMapNormalizer(mapping, categories=cats, present_cats=("c", "b"))
        geopandas = normalizer.to_geopandas()
        matrix = normalizer.to_image_matrix()

        black, lime, blue = (0, 0, 0), (0, 255, 0), (0, 0, 255)
        hexes = ["#000000", "#00ff00", "#0000ff", "#000000"]
        assert isinstance(geopandas, mcolors.ListedColormap)
        assert [mcolors.to_hex(c) for c in geopandas.colors] == hexes
        assert normalizer.to_datashader() == {"a": black, "b": lime, "c": blue, "d": black}
        assert normalizer.to_bokeh() == [None, "#00ff00", "#0000ff", None]
        assert matrix.dtype == np.float64
        np.testing.assert_array_equal(matrix, [[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])


class TestValidateDataframeCmap:
    """`validate_dataframe_cmap` reads categories from the data and dispatches by backend."""

    def test_reads_categories_from_column_when_it_is_categorical(self):
        """A categorical column's own categories, unobserved ones included, receive colours."""
        frame = pd.DataFrame({"group": pd.Categorical(["a", "b"], categories=["a", "b", "c"])})

        out = validate_dataframe_cmap(
            data_df=frame,
            column_name="group",
            cmap=["red", "lime", "blue"],
            plotting_backend="datashader",
            present_cats=["a", "b"],
        )

        red, lime, blue = (255, 0, 0), (0, 255, 0), (0, 0, 255)
        assert list(out.items()) == [("a", red), ("b", lime), ("c", blue)]

    def test_exports_per_backend_when_column_is_not_categorical(self, dataframe_cmap):
        """A plain column declares the present categories; the backend selects the format."""
        inputs = {
            "cmap": dataframe_cmap,
            "column_name": "group",
            "data_df": pd.DataFrame({"group": ["b", "a"]}),
            "present_cats": ["b", "a"],
        }

        geopandas = validate_dataframe_cmap(**inputs)
        datashader = validate_dataframe_cmap(**inputs, plotting_backend="datashader")
        bokeh = validate_dataframe_cmap(**inputs, plotting_backend=PlotBackend.BOKEH)

        assert isinstance(geopandas, mcolors.ListedColormap)
        assert [mcolors.to_hex(c) for c in geopandas.colors] == ["#0000ff", "#ff0000"]
        assert list(datashader.items()) == [("b", (0, 0, 255)), ("a", (255, 0, 0))]
        assert bokeh == ["#0000ff", "#ff0000"]

    def test_raises_when_a_mapping_has_neither_column_nor_categories(self):
        """A mapping colormap needs a column or present categories to align to."""
        with pytest.raises(ValueError, match="Invalid colormap configuration"):
            validate_dataframe_cmap(
                data_df=pd.DataFrame({"group": ["b", "a"]}), cmap={"a": "red"}
            )


class TestValidateImageCmap:
    """`validate_image_cmap` picks a default palette per channel count and aligns colours."""

    @pytest.mark.parametrize(
        ("channels", "expected"),
        [
            (tuple("abcde"), ["#005592", "#923d00", "#b3b300", "#00ffff", "#fe00fe"]),
            (("DAPI", "CD3", "CD8"), ["#0000ff", "#19bb17", "#c9c012"]),
            ((1, 2, 3), ["#005592", "#11ff00", "#b3b300"]),
            (("1", "2", "3"), ["#005592", "#11ff00", "#b3b300"]),
        ],
        ids=["keyed-count", "names", "integers", "digits"],
    )
    def test_picks_default_palette_when_cmap_is_none(self, channels, expected):
        """A keyed count has its own palette; else names draw eight-key, integers nine-key."""
        out = validate_image_cmap(None, channels=channels)

        assert [mcolors.to_hex(c) for c in out] == expected

    def test_extends_the_default_palette_when_channels_exceed_nine(self):
        """Beyond nine channels the palette is extended with distinct fallback colours."""
        out = validate_image_cmap(None, channels=tuple(range(12)))
        hexes = [mcolors.to_hex(c) for c in out]

        nine_key = "005592 11ff00 b3b300 d10000 923d00 00ffff fe00fe 808080 000000"
        assert out.shape == (12, 3)
        assert len(set(hexes)) == 12
        assert hexes[:9] == [f"#{code}" for code in nine_key.split()]

    def test_raises_when_channels_exceed_nine_without_a_fallback(self):
        """Without a fallback colormap, nine default colours cannot cover ten channels."""
        with pytest.raises(ValueError, match="does not have enough colors"):
            validate_image_cmap(None, channels=tuple(range(10)), fallback_cmap=None)

    def test_aligns_colours_to_channel_order_when_frame_rows_differ(self):
        """A DataFrame's colours follow the channel order, not the frame's row order."""
        frame = pd.DataFrame({"layer": ["b", "a"], "color": ["#0000ff", "#ff0000"]})

        out = validate_image_cmap(frame, channels=("a", "b"))

        np.testing.assert_array_equal(out, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


class TestValidateLabelsCmap:
    """`validate_labels_cmap` turns a label image's `cmap` or `color` into a colour table."""

    def test_defaults_to_glasbey_when_cmap_is_none(self):
        """No `cmap` normalizes to the glasbey table, entry for entry."""
        out = validate_labels_cmap(None)

        np.testing.assert_array_equal(out.rgb, colormaps["cet_glasbey"].colors)
        assert out.values is None

    def test_color_is_a_one_entry_table_when_given_with_cmap(self):
        """`color` is one colour for every labeled pixel and wins over `cmap`."""
        out = validate_labels_cmap({1: "blue"}, color="red")

        assert out.hex == ["#ff0000"]
        assert out.values is None

    @pytest.mark.parametrize(
        ("build", "data", "n_colors", "head"),
        [
            (str, "tab10", 10, ["#1f77b4", "#ff7f0e"]),
            (mcolors.ListedColormap, ["red", "blue"], 2, ["#ff0000", "#0000ff"]),
            (list, ["red", (0, 0, 255)], 2, ["#ff0000", "#0000ff"]),
        ],
        ids=["name", "colormap", "list"],
    )
    def test_is_a_cyclic_table_when_cmap_is_not_a_mapping(self, build, data, n_colors, head):
        """A name, Colormap, or list keeps its entries in order and declares no ids."""
        out = validate_labels_cmap(build(data))

        assert len(out.colors) == n_colors
        assert out.hex[:2] == head
        assert out.values is None

    def test_declares_sorted_keys_when_cmap_is_a_mapping(self):
        """A mapping's Python or numpy integer ids are its sorted keys beside their colours."""
        out = validate_labels_cmap({9: "blue", np.int64(2): "red"})

        assert out.hex == ["#ff0000", "#0000ff"]
        assert out.values == (2, 9)

    @pytest.mark.parametrize(
        ("build", "data", "error", "match"),
        [
            (pd.DataFrame, {"id": [1], "color": ["red"]}, SidusTypeError, "colormap name"),
            (dict, {1: "red", "2": "blue"}, SidusTypeError, "integer label id"),
            (dict, {1.0: "red"}, SidusTypeError, "integer label id"),
            (dict, {True: "red"}, SidusTypeError, "integer label id"),
            (dict, {0: "red", 1: "blue"}, ColorMapError, "0 is unlabeled"),
            (list, [], ColorMapError, "holds no colors"),
            (dict, {}, ColorMapError, "holds no colors"),
            (dict, {5: None}, ColorMapError, "holds a missing color"),
            (list, ["red", None], ColorMapError, "holds a missing color"),
        ],
        ids=[
            "frame",
            "str-key",
            "float-key",
            "bool-key",
            "key-0",
            "empty-list",
            "empty-map",
            "map-none",
            "list-none",
        ],
    )
    def test_raises_when_cmap_cannot_colour_label_ids(self, build, data, error, match):
        """A DataFrame, a non-integer key, id 0, an empty table, and a missing colour fail."""
        with pytest.raises(error, match=match):
            validate_labels_cmap(build(data))


class TestMultiChannelAsinhNorm:
    """Per-channel asinh normalization over a channel axis."""

    @pytest.fixture
    def values(self) -> np.ndarray:
        """A (2, 2, 2) y-x-c array; channel 0 spans 0 to 4 and channel 1 spans 5 to 40."""
        return np.asarray([[[0.0, 5.0], [1.0, 10.0]], [[2.0, 20.0], [4.0, 40.0]]], np.float32)

    def test_normalizes_each_channel_by_own_limits_when_channel_axis_varies(self, values):
        """Each channel is scaled by its own limits, autoscaled or explicit, on either axis."""
        norm = MultiChannelAsinhNorm(linear_width=2.0)
        explicit = MultiChannelAsinhNorm(linear_width=2.0, vmin=[0.0, 5.0], vmax=[4.0, 40.0])
        leading = MultiChannelAsinhNorm(linear_width=2.0, channel_axis=0)

        out = norm(values)
        channels_first = leading(np.moveaxis(values, -1, 0))

        expected = [[[0.0, 0.0], [0.333333, 0.195315]], [[0.610524, 0.537996], [1.0, 1.0]]]
        swapped = [[[0.0, 0.333333], [0.610524, 1.0]], [[0.0, 0.195315], [0.537996, 1.0]]]
        np.testing.assert_allclose(out, expected, atol=1e-6)
        np.testing.assert_allclose(explicit(values), expected, atol=1e-6)
        np.testing.assert_allclose(channels_first, swapped, atol=1e-6)
        np.testing.assert_array_equal(norm.vmin, [0.0, 5.0])
        np.testing.assert_array_equal(norm.vmax, [4.0, 40.0])
        np.testing.assert_array_equal(leading.vmax, [4.0, 40.0])

    @pytest.mark.parametrize(
        ("clip", "expected"),
        [
            (True, [0.0, 0.554562, 0.0, 1.0, 0.152693, 1.0, 0.433035, 1.0]),
            (False, [-0.152693, 0.554562, 0.0, 1.0, 0.152693, 1.487388, 0.433035, 1.9783]),
        ],
        ids=["clipped", "unclipped"],
    )
    def test_applies_scalar_limits_when_clip_is_on_or_off(self, values, clip, expected):
        """Scalar limits apply to all channels; `clip` bounds the output to the unit range."""
        norm = MultiChannelAsinhNorm(linear_width=2.0, vmin=1.0, vmax=10.0, clip=clip)

        np.testing.assert_allclose(norm(values).ravel(), expected, atol=1e-6)

    def test_stays_lazy_when_input_is_dask_and_inverse_recovers_it(self, values):
        """Dask input normalizes and inverts lazily, and the inverse recovers the data."""
        eager = MultiChannelAsinhNorm(linear_width=2.0)
        lazy = MultiChannelAsinhNorm(linear_width=2.0)

        with dask.config.set(scheduler=refuse_compute):
            out = lazy(da.from_array(values, chunks=(1, 2, 2)))
            recovered = lazy.inverse(out)

        expected = [[[0.0, 0.0], [0.333333, 0.195315]], [[0.610524, 0.537996], [1.0, 1.0]]]
        assert isinstance(out, da.Array)
        assert isinstance(recovered, da.Array)
        assert isinstance(lazy.vmax, da.Array)
        np.testing.assert_allclose(out.compute(), expected, atol=1e-6)
        np.testing.assert_allclose(recovered.compute(), values, rtol=1e-5)
        np.testing.assert_allclose(eager.inverse(eager(values)), values, rtol=1e-5)

    def test_maps_constant_channel_to_zero_when_min_equals_max(self):
        """A channel whose min equals its max normalizes to zero, like ``Normalize``."""
        data = np.asarray([[[1.0, 0.0], [1.0, 10.0]], [[1.0, 20.0], [1.0, 40.0]]], np.float32)

        out = MultiChannelAsinhNorm()(data)

        np.testing.assert_array_equal(out[..., 0], np.zeros((2, 2)))

    def test_raises_when_linear_width_is_not_positive(self):
        """The linear width must be strictly positive."""
        with pytest.raises(ValueError, match="'linear_width' must be positive"):
            MultiChannelAsinhNorm(linear_width=0.0)

    def test_raises_when_inverting_before_limits_are_set(self):
        """Inverting needs the limits that a forward pass or explicit values establish."""
        with pytest.raises(ValueError, match="Not invertible until vmin and vmax are set"):
            MultiChannelAsinhNorm().inverse(np.asarray([0.5], np.float32))


class TestColorTransform:
    """`ColorTransform.get_display_image` turns a spatial image into displayable RGB."""

    def test_returns_the_image_itself_when_it_is_grayscale(self):
        """A two-dimensional image needs no colour transformation."""
        image = create_image(ImageConfig(dims=["y", "x"], image_data=np.asarray([[0.0, 1.0]])))

        assert ColorTransform(image=image).get_display_image() is image

    def test_transposes_channels_last_when_channels_are_rgb(self):
        """An r-g-b labelled image is returned as y-x-c with its values untouched."""
        data = np.asarray([[[1, 2], [3, 4]], [[10, 20], [30, 40]], [[100, 110], [120, 130]]])
        image = create_image(ImageConfig(image_data=data, channel_names=["r", "g", "b"]))

        out = ColorTransform(image=image).get_display_image()

        assert out.dims == ("y", "x", "c")
        np.testing.assert_array_equal(
            out.values, [[[1, 10, 100], [2, 20, 110]], [[3, 30, 120], [4, 40, 130]]]
        )

    def test_mixes_with_marker_palette_when_three_channels_are_not_rgb(self):
        """Three marker-labelled channels are mixed with the default marker palette."""
        names = ["CD3", "CD8", "DAPI"]
        image = create_image(ImageConfig(image_data=np.ones((3, 2, 2)), channel_names=names))

        out = ColorTransform(image=image, ctransform="linear").get_display_image()

        assert out.shape == (2, 2, 3)
        np.testing.assert_allclose(out[0, 0], [0.886275, 1.0, 1.0], atol=1e-6)

    @pytest.mark.parametrize(
        ("gamma", "expected"),
        [
            (1.0, [[0.25, 0.25, 0.0], [1.0, 0.125, 0.0], [0.0, 1.0, 0.0]]),
            (2.0, [[0.0625, 0.125, 0.0], [1.0, 0.03125, 0.0], [1.0, 1.0, 0.0]]),
            ([1.0, 2.0], [[0.25, 0.125, 0.0], [1.0, 0.03125, 0.0], [0.0, 1.0, 0.0]]),
        ],
        ids=["linear", "scalar-gamma", "per-channel-gamma"],
    )
    def test_mixes_clipped_dot_product_when_gamma_varies(self, gamma, expected):
        """Channels raised to gamma are mixed by the colour matrix and clipped into [0, 1]."""
        data = np.asarray([[[0.25, 1.0, -1.0]], [[0.5, 0.25, 4.0]]])
        image = create_image(ImageConfig(image_data=data, channel_names=["a", "b"]))
        cmap = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0]])

        transform = ColorTransform(image=image, cmap=cmap, ctransform="linear", gamma=gamma)
        out = transform.get_display_image()

        assert out.dtype == np.float32
        np.testing.assert_array_equal(out, np.asarray([expected], np.float32))

    def test_scales_with_asinh_before_mixing_when_ctransform_is_asinh(self):
        """Channels are asinh-normalized, a legacy `contrast` setting the width, then mixed."""
        data = np.asarray([[[0, 1], [2, 4]], [[1, 2], [3, 6]]])
        image = create_image(ImageConfig(image_data=data, channel_names=["a", "b"]))
        cmap = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        out = ColorTransform(
            image=image, cmap=cmap, ctransform="asinh", contrast=2, epsilon=1e-6
        ).get_display_image()

        expected = [0.0, 0.0, 0.259089, 0.207464, 0.514257, 0.412895, 1.0, 1.0]
        np.testing.assert_allclose(np.asarray(out)[..., :2].ravel(), expected, atol=1e-6)
        np.testing.assert_array_equal(np.asarray(out)[..., 2], np.zeros((2, 2)))

    def test_keeps_explicit_linear_width_when_legacy_contrast_is_given(self):
        """An explicit `linear_width` wins over a legacy `contrast`."""
        transform = ColorTransform(ctransform="asinh", linear_width=2.0, contrast=4)

        assert transform.ctransform_kwargs == {"linear_width": 2.0}

    def test_raises_when_ctransform_is_unsupported(self):
        """Only the asinh and linear transforms are supported."""
        image = create_image(ImageConfig(shape=(1, 2), n_channels=2, channel_names=["a", "b"]))

        with pytest.raises(ValueError, match="Unsupported ctransform"):
            ColorTransform(image=image, ctransform="log").get_display_image()

    def test_stays_lazy_when_image_is_dask_backed(self, image):
        """A dask-backed image produces a dask display array without executing the graph."""
        with dask.config.set(scheduler=refuse_compute):
            out = ColorTransform(image=image).get_display_image()

        assert isinstance(out, da.Array)
        assert out.shape == (64, 128, 3)


class TestLabelsColorTransform:
    """`LabelsColorTransform.get_display_image` colours a label image by instance id."""

    @pytest.mark.parametrize(
        ("cmap", "rows"),
        [
            (["red", "lime", (0.0, 0.0, 1.0, 0.2)], ["none", "red", "lime", "blue", "red"]),
            ({2: "#00ff0033", 4: "blue"}, ["none", "none", "lime", "none", "blue"]),
        ],
        ids=["list", "mapping"],
    )
    def test_colours_each_id_lazily_when_cmap_varies(self, labels, cmap, rows):
        """Ids lazily take their float32 row at `alpha`; 0 and unmapped ids are transparent."""
        table = np.asarray([mcolors.to_rgba(color, 0.5) for color in rows], np.float32)
        with dask.config.set(scheduler=refuse_compute):
            transform = LabelsColorTransform(labels, cmap=cmap, color=None, alpha=0.5)
            out = transform.get_display_image()

        assert isinstance(out, da.Array)
        computed = out.compute()
        assert computed.dtype == np.float32
        np.testing.assert_array_equal(computed, table[labels.values])

    @pytest.mark.parametrize(
        ("values", "dtype", "cmap", "table", "rows"),
        [
            ([0, 1, 256, 258], "int64", "viridis", "viridis", [0, 255, 1]),
            ([0, 1, 100], "uint8", None, "cet_glasbey", [0, 99]),
            ([0, 1, 100], "int8", None, "cet_glasbey", [0, 99]),
            ([0, 2**64 - 1], "uint64", "tab10", "tab10", [4]),
        ],
        ids=["continuous-name", "uint8-default", "int8-default", "uint64-past-int64"],
    )
    def test_cycles_exactly_when_ids_pass_table_end(self, values, dtype, cmap, table, rows):
        """Id ``i`` takes entry ``(i - 1) % n`` of ``n`` colours, whatever the ids' dtype."""
        labels = create_labels(LabelsConfig(labels_data=np.asarray([values], dtype)))
        colors = colormaps[table].colors

        transform = LabelsColorTransform(labels, cmap=cmap, color=None, alpha=1.0)
        out = transform.get_display_image()

        expected = [[0, 0, 0, 0], *([*colors[row], 1] for row in rows)]
        np.testing.assert_array_equal(out.compute(), np.asarray([expected], np.float32))
