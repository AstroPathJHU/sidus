"""Tests for Sidus color map normalization utilities."""

import dask.array as da
import dask.base
import numpy as np
import pandas as pd
import pytest
from matplotlib import colors as mcolors
from xarray import DataArray

from sidus.shared._enums import PlotBackend
from sidus.tools._colors import (
    Color,
    ColorMapNormalizer,
    ColorTransform,
    MultiChannelAsinhNorm,
    validate_dataframe_cmap,
    validate_image_cmap,
)

ALL_CATEGORIES_MODEL = pytest.mark.xfail(
    strict=True,
    reason=(
        "all-categories colour model not implemented: exports must span every declared "
        "category, colour k for category k, and None where the input gives no colour"
    ),
)


@pytest.fixture
def dataframe_cmap() -> pd.DataFrame:
    """A DataFrame colormap keyed on ``group`` and ``layer`` with a hex ``color`` column."""
    return pd.DataFrame(
        {"group": ["b", "a"], "layer": ["b", "a"], "color": ["#0000ff", "#ff0000"]}
    )


class TestColor:
    """`Color.from_color_input` normalizes one colour into float RGB and hex."""

    @pytest.mark.parametrize(
        ("color", "expected_rgb", "expected_hex"),
        [
            ("#ff0000", (1.0, 0.0, 0.0), "#ff0000"),
            ("blue", (0.0, 0.0, 1.0), "#0000ff"),
            ((0.0, 1.0, 0.0), (0.0, 1.0, 0.0), "#00ff00"),
            ((0, 0, 255), (0.0, 0.0, 1.0), "#0000ff"),
            ((1.0, 0.0, 0.0, 0.5), (1.0, 0.0, 0.0), "#ff0000"),
            ((255, 0, 0, 128), (1.0, 0.0, 0.0), "#ff0000"),
            (np.asarray([0.0, 0.0, 1.0]), (0.0, 0.0, 1.0), "#0000ff"),
        ],
        ids=[
            "hex-string",
            "named-colour",
            "float-rgb",
            "byte-rgb",
            "float-rgba-drops-alpha",
            "byte-rgba-drops-alpha",
            "ndarray",
        ],
    )
    def test_returns_float_rgb_and_hex_when_colour_form_varies(
        self, color, expected_rgb, expected_hex
    ):
        """Strings, float or byte tuples, and arrays all land on the same RGB and hex."""
        out = Color.from_color_input(color)

        assert out.rgb == pytest.approx(expected_rgb)
        assert out.hex == expected_hex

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


class TestColorMapNormalizerInputs:
    """Every supported colormap input normalizes to the same ordered colours."""

    @pytest.mark.parametrize(
        ("build", "data", "expected"),
        [
            (
                pd.DataFrame,
                {"group": ["b", "a"], "color": ["#ff0000", "#0000ff"]},
                ["#ff0000", "#0000ff"],
            ),
            (str, "tab10", ["#1f77b4", "#ff7f0e"]),
            (mcolors.ListedColormap, ["red", "blue"], ["#ff0000", "#0000ff"]),
            (list, ["red", "blue"], ["#ff0000", "#0000ff"]),
            (list, [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)], ["#ff0000", "#0000ff"]),
            (tuple, [(255, 0, 0), (0, 0, 255)], ["#ff0000", "#0000ff"]),
            (np.asarray, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], ["#ff0000", "#0000ff"]),
        ],
        ids=[
            "dataframe",
            "colormap-name",
            "listed-colormap",
            "named-colours",
            "float-rgb-list",
            "byte-rgb-tuple",
            "float-rgb-array",
        ],
    )
    def test_exports_present_colours_when_input_type_varies(self, build, data, expected):
        """DataFrame, name, Colormap, and colour sequences all export the same hex list."""
        cmap = build(data)

        out = ColorMapNormalizer(cmap, present_cats=("b", "a"), column_name="group").to_bokeh()

        assert out == expected

    def test_defaults_to_tab10_when_categories_are_present(self):
        """Without a cmap, present categories draw from tab10 in order."""
        assert ColorMapNormalizer(None, present_cats=("b", "a")).to_bokeh() == [
            "#1f77b4",
            "#ff7f0e",
        ]

    def test_defaults_to_viridis_when_a_column_is_continuous(self):
        """Without a cmap or categories, a named column gets the viridis colormap."""
        out = ColorMapNormalizer(None, column_name="score").to_geopandas()

        assert isinstance(out, mcolors.Colormap)
        assert out.name == "viridis"

    def test_defaults_to_a_seeded_random_palette_when_nothing_is_known(self):
        """With neither categories nor a column, the same 100 random colours are drawn."""
        first = ColorMapNormalizer(None).to_bokeh()
        second = ColorMapNormalizer(None).to_bokeh()

        assert len(first) == 100
        assert first == second
        assert first[0] == "#a2450a"

    def test_samples_evenly_when_a_listed_colormap_has_fewer_colours_than_categories(self):
        """A short listed colormap is sampled across its range, repeating its last colour."""
        cmap = mcolors.ListedColormap(["red", "blue"])

        out = ColorMapNormalizer(cmap, present_cats=("a", "b", "c")).to_bokeh()

        assert out == ["#ff0000", "#0000ff", "#0000ff"]

    def test_samples_a_segmented_colormap_across_its_range(self):
        """A segmented colormap yields its endpoints and evenly spaced interior colours."""
        out = ColorMapNormalizer("Blues", present_cats=("a", "b", "c")).to_bokeh()

        assert out == ["#f7fbff", "#6aaed6", "#08306b"]

    def test_repeats_colours_when_categories_exceed_a_listed_palette(self):
        """Twelve categories on tab10 are sampled evenly, so two colours repeat."""
        out = ColorMapNormalizer("tab10", present_cats=tuple(range(12))).to_bokeh()

        assert out == [
            "#1f77b4",
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
            "#17becf",
        ]

    @pytest.mark.xfail(
        strict=True,
        reason="a segmented colormap without categories reads len(None) instead of sampling",
    )
    def test_samples_a_segmented_colormap_when_no_categories_are_given(self):
        """A continuous segmented colormap exports one hex per lookup-table entry."""
        out = ColorMapNormalizer("Blues", column_name="score").to_bokeh()

        assert len(out) == 256
        assert (out[0], out[-1]) == ("#f7fbff", "#08306b")

    @pytest.mark.parametrize(
        ("build", "data", "column_name", "match"),
        [
            (list, ["red"], None, "1 but n_colors=2"),
            (dict, {"a": "red"}, None, "A color must be provided"),
            (pd.DataFrame, {"group": ["a"], "color": ["red"]}, None, "Got column_name=None"),
            (pd.DataFrame, {"group": ["a"], "color": ["red"]}, "x", "Got column_name='x'"),
        ],
        ids=[
            "sequence-too-short",
            "mapping-lacks-a-category",
            "dataframe-no-column-name",
            "dataframe-unknown-column",
        ],
    )
    def test_raises_when_input_cannot_be_aligned_with_present_categories(
        self, build, data, column_name, match
    ):
        """A colormap that cannot be aligned with the present categories is rejected."""
        cmap = build(data)

        with pytest.raises(ValueError, match=match):
            ColorMapNormalizer(
                cmap, present_cats=("a", "b"), column_name=column_name
            ).to_bokeh()

    def test_raises_when_a_dataframe_lacks_the_color_column(self):
        """A DataFrame colormap needs a ``color`` column."""
        cmap = pd.DataFrame({"group": ["a"], "fill": ["#ff0000"]})

        with pytest.raises(ValueError, match="both a 'color' column and a column"):
            ColorMapNormalizer(cmap, present_cats=("a",), column_name="group").to_bokeh()


class TestColorMapNormalizerCategories:
    """Colours follow the category order, and every category is accounted for."""

    def test_orders_mapping_colours_by_present_categories(self):
        """Present order wins over mapping insertion order; unused keys are ignored."""
        cmap = {"a": "#ff0000", "b": "#0000ff", "extra": "#00ff00"}

        out = ColorMapNormalizer(cmap, present_cats=("b", "a")).to_datashader()

        assert out == {"b": (0, 0, 255), "a": (255, 0, 0)}

    def test_sorts_mapping_keys_when_no_categories_are_given(self):
        """Without categories, a mapping is exported in sorted key order."""
        out = ColorMapNormalizer({"b": "#0000ff", "a": "#ff0000"}).to_datashader()

        assert out == {"a": (255, 0, 0), "b": (0, 0, 255)}

    @pytest.mark.parametrize(
        ("build", "data"),
        [
            pytest.param(mcolors.ListedColormap, ["red", "green", "blue"], id="listed"),
            pytest.param(list, ["red", "green", "blue"], id="sequence"),
            pytest.param(dict, {"a": "red", "b": "green", "c": "blue"}, id="mapping"),
        ],
    )
    def test_assigns_colour_k_to_category_k_when_present_matches_all_categories(
        self, build, data
    ):
        """With every category present in declared order, colour k goes to category k."""
        cmap = build(data)

        out = ColorMapNormalizer(
            cmap, categories=("a", "b", "c"), present_cats=("a", "b", "c")
        ).to_datashader()

        assert out == {"a": (255, 0, 0), "b": (0, 128, 0), "c": (0, 0, 255)}

    @pytest.mark.parametrize(
        ("build", "data"),
        [
            pytest.param(mcolors.ListedColormap, ["red", "green", "blue"], id="listed"),
            pytest.param(dict, {"a": "red", "b": "green", "c": "blue"}, id="mapping"),
            pytest.param(
                list, ["red", "green", "blue"], id="sequence", marks=ALL_CATEGORIES_MODEL
            ),
        ],
    )
    def test_keeps_colour_k_on_category_k_when_present_order_is_permuted(self, build, data):
        """A permuted present order re-orders the export but never re-assigns colours."""
        cmap = build(data)

        out = ColorMapNormalizer(
            cmap, categories=("a", "b", "c"), present_cats=("c", "a", "b")
        ).to_datashader()

        assert out == {"c": (0, 0, 255), "a": (255, 0, 0), "b": (0, 128, 0)}

    @pytest.mark.parametrize(
        ("build", "data"),
        [
            pytest.param(list, ["red", "green", "blue", "black"], id="sequence"),
            pytest.param(
                mcolors.ListedColormap,
                ["red", "green", "blue", "black"],
                id="listed",
                marks=ALL_CATEGORIES_MODEL,
            ),
            pytest.param(
                dict,
                {"a": "red", "b": "green", "c": "blue", "d": "black"},
                id="mapping",
                marks=ALL_CATEGORIES_MODEL,
            ),
        ],
    )
    def test_geopandas_colormap_spans_all_categories_when_present_is_a_subset(
        self, build, data
    ):
        """Geopandas colours by category code, so the colormap has one colour per category."""
        cmap = build(data)

        out = ColorMapNormalizer(
            cmap, categories=("a", "b", "c", "d"), present_cats=("b", "c")
        ).to_geopandas()

        assert [mcolors.to_hex(c) for c in out.colors] == [
            "#ff0000",
            "#008000",
            "#0000ff",
            "#000000",
        ]

    @pytest.mark.parametrize(
        ("build", "data", "expected"),
        [
            (
                list,
                ["red", "green", "blue", "black"],
                {"a": (255, 0, 0), "b": (0, 128, 0), "c": (0, 0, 255), "d": (0, 0, 0)},
            ),
            (
                mcolors.ListedColormap,
                ["red", "green", "blue", "black"],
                {"a": (255, 0, 0), "b": (0, 128, 0), "c": (0, 0, 255), "d": (0, 0, 0)},
            ),
            (
                dict,
                {"a": "red", "b": "green", "c": "blue", "d": "black"},
                {"a": (255, 0, 0), "b": (0, 128, 0), "c": (0, 0, 255), "d": (0, 0, 0)},
            ),
            (
                dict,
                {"b": "green", "c": "blue"},
                {"a": None, "b": (0, 128, 0), "c": (0, 0, 255), "d": None},
            ),
        ],
        ids=["sequence", "listed", "mapping", "mapping-present-only"],
    )
    @ALL_CATEGORIES_MODEL
    def test_datashader_key_spans_all_categories_when_present_is_a_subset(
        self, build, data, expected
    ):
        """Datashader needs every declared category keyed; a category without a colour is None."""
        cmap = build(data)

        out = ColorMapNormalizer(
            cmap, categories=("a", "b", "c", "d"), present_cats=("b", "c")
        ).to_datashader()

        assert out == expected


class TestColorMapNormalizerExports:
    """Each backend receives the normalized colours in its own format."""

    def test_geopandas_receives_a_listed_colormap_for_categories(self):
        """Categorical colours become a ``ListedColormap`` in export order."""
        out = ColorMapNormalizer(["red", "blue"], present_cats=("a", "b")).to_geopandas()

        assert isinstance(out, mcolors.ListedColormap)
        assert [mcolors.to_hex(c) for c in out.colors] == ["#ff0000", "#0000ff"]

    def test_geopandas_and_datashader_receive_a_continuous_colormap_unchanged(self):
        """A Colormap for a continuous column is passed through as the same object."""
        cmap = mcolors.LinearSegmentedColormap.from_list("two", ["red", "blue"])
        normalizer = ColorMapNormalizer(cmap, column_name="score")

        assert normalizer.to_geopandas() is cmap
        assert normalizer.to_datashader() is cmap

    def test_resolves_a_colormap_name_for_a_continuous_column(self):
        """A colormap name for a continuous column resolves to that matplotlib colormap."""
        out = ColorMapNormalizer("Blues", column_name="score").to_datashader()

        assert isinstance(out, mcolors.Colormap)
        assert out.name == "Blues"

    def test_datashader_receives_byte_tuples_keyed_by_category(self):
        """Categorical colours become 0-255 RGB tuples keyed by present category."""
        out = ColorMapNormalizer("tab10", present_cats=("b", "a")).to_datashader()

        assert out == {"b": (31, 119, 180), "a": (255, 127, 14)}

    def test_datashader_receives_a_list_when_colours_have_no_categories(self):
        """A colour sequence without categories exports as a plain list of byte tuples."""
        assert ColorMapNormalizer(["red", "blue"]).to_datashader() == [
            (255, 0, 0),
            (0, 0, 255),
        ]

    def test_bokeh_receives_hex_strings(self):
        """Bokeh gets lowercase hex strings in export order."""
        cmap = [(255, 0, 0), (0, 0, 255)]

        assert ColorMapNormalizer(cmap, present_cats=("a", "b")).to_bokeh() == [
            "#ff0000",
            "#0000ff",
        ]

    def test_image_matrix_is_a_float_rgb_array(self):
        """Image mixing gets an ``(n_colors, 3)`` float array in the unit range."""
        out = ColorMapNormalizer(["red", "blue"], present_cats=("a", "b")).to_image_matrix()

        np.testing.assert_array_equal(out, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        assert out.dtype == np.float64


class TestValidateDataframeCmap:
    """`validate_dataframe_cmap` reads categories from the data and dispatches on the backend."""

    def test_reads_declared_categories_from_a_categorical_column(self):
        """A categorical column's own category order drives colour assignment."""
        data = pd.DataFrame({"group": pd.Categorical(["b", "a"], categories=["b", "a"])})

        out = validate_dataframe_cmap(
            cmap=None,
            column_name="group",
            data_df=data,
            present_cats=["b", "a"],
            plotting_backend="datashader",
        )

        assert out == {"b": (31, 119, 180), "a": (255, 127, 14)}

    @ALL_CATEGORIES_MODEL
    def test_keeps_category_colours_when_present_order_differs_from_declared(self):
        """Present order changes the export order, not which colour a category gets."""
        data = pd.DataFrame({"group": pd.Categorical(["b", "a"], categories=["b", "a"])})

        out = validate_dataframe_cmap(
            cmap=None,
            column_name="group",
            data_df=data,
            present_cats=["a", "b"],
            plotting_backend="datashader",
        )

        assert out == {"a": (255, 127, 14), "b": (31, 119, 180)}

    @ALL_CATEGORIES_MODEL
    def test_spans_declared_categories_when_one_is_unobserved(self):
        """An unobserved declared category still gets its positional colour."""
        data = pd.DataFrame({"group": pd.Categorical(["a", "b"], categories=["a", "b", "c"])})

        out = validate_dataframe_cmap(
            cmap=None,
            column_name="group",
            data_df=data,
            present_cats=["a", "b"],
            plotting_backend="datashader",
        )

        assert out == {"a": (31, 119, 180), "b": (255, 127, 14), "c": (44, 160, 44)}

    def test_uses_present_categories_when_the_column_is_not_categorical(self):
        """A plain column declares no categories, so the present ones drive the export."""
        data = pd.DataFrame({"group": ["b", "a"]})

        out = validate_dataframe_cmap(
            cmap=["red", "blue"],
            column_name="group",
            data_df=data,
            present_cats=["b", "a"],
            plotting_backend="bokeh",
        )

        assert out == ["#ff0000", "#0000ff"]

    @pytest.mark.parametrize(
        ("backend", "expected"),
        [
            pytest.param("datashader", {"b": (0, 0, 255), "a": (255, 0, 0)}, id="name"),
            pytest.param(PlotBackend.BOKEH, ["#0000ff", "#ff0000"], id="enum"),
        ],
    )
    def test_dispatches_to_the_backend_export_when_given_a_name_or_enum(
        self, dataframe_cmap, backend, expected
    ):
        """A backend name or enum member selects that backend's export format."""
        data = pd.DataFrame({"group": ["b", "a"]})

        out = validate_dataframe_cmap(
            cmap=dataframe_cmap,
            column_name="group",
            data_df=data,
            present_cats=["b", "a"],
            plotting_backend=backend,
        )

        assert out == expected

    def test_geopandas_backend_returns_a_listed_colormap(self, dataframe_cmap):
        """The geopandas backend exports a ``ListedColormap`` in present order."""
        data = pd.DataFrame({"group": ["b", "a"]})

        out = validate_dataframe_cmap(
            cmap=dataframe_cmap, column_name="group", data_df=data, present_cats=["b", "a"]
        )

        assert isinstance(out, mcolors.ListedColormap)
        assert [mcolors.to_hex(c) for c in out.colors] == ["#0000ff", "#ff0000"]

    def test_raises_when_a_mapping_has_neither_column_nor_categories(self):
        """A mapping colormap needs a column or present categories to align to."""
        with pytest.raises(ValueError, match="Invalid colormap configuration"):
            validate_dataframe_cmap(cmap={"a": "red"})

    def test_raises_when_the_backend_is_unsupported(self, dataframe_cmap):
        """Only the PlotBackend members are valid export targets."""
        with pytest.raises(ValueError, match="Invalid PlotBackend 'unknown'"):
            validate_dataframe_cmap(
                cmap=dataframe_cmap,
                column_name="group",
                data_df=pd.DataFrame({"group": ["b", "a"]}),
                plotting_backend="unknown",
            )


class TestValidateImageCmap:
    """`validate_image_cmap` picks a default palette per channel count and aligns colours."""

    @pytest.mark.parametrize(
        ("n_channels", "first", "last"),
        [
            pytest.param(5, "#005592", "#fe00fe", id="five"),
            pytest.param(7, "#0000ff", "#ff00ff", id="seven"),
            pytest.param(8, "#0000ff", "#808080", id="eight"),
            pytest.param(9, "#005592", "#000000", id="nine"),
        ],
    )
    def test_uses_the_palette_keyed_by_channel_count(self, n_channels, first, last):
        """Channel counts with a dedicated mixing palette use that palette exactly."""
        channels = tuple(f"marker_{i}" for i in range(n_channels))

        out = validate_image_cmap(None, channels=channels)

        assert out.shape == (n_channels, 3)
        assert (mcolors.to_hex(out[0]), mcolors.to_hex(out[-1])) == (first, last)

    @pytest.mark.parametrize(
        ("channels", "expected"),
        [
            pytest.param(
                ("DAPI", "CD3", "CD8"), ["#0000ff", "#19bb17", "#c9c012"], id="names"
            ),
            pytest.param((1, 2, 3), ["#005592", "#11ff00", "#b3b300"], id="integers"),
            pytest.param(("1", "2", "3"), ["#005592", "#11ff00", "#b3b300"], id="digits"),
        ],
    )
    def test_draws_from_the_eight_or_nine_key_palette_when_count_has_no_key(
        self, channels, expected
    ):
        """Marker names draw from the eight-key palette; integer-like names from the nine-key."""
        out = validate_image_cmap(None, channels=channels)

        assert [mcolors.to_hex(c) for c in out] == expected

    def test_extends_the_default_palette_when_channels_exceed_nine(self):
        """Beyond nine channels the palette is extended with distinct fallback colours."""
        out = validate_image_cmap(None, channels=tuple(range(12)))
        hexes = [mcolors.to_hex(c) for c in out]

        assert out.shape == (12, 3)
        assert len(set(hexes)) == 12
        assert hexes[:9] == [
            "#005592",
            "#11ff00",
            "#b3b300",
            "#d10000",
            "#923d00",
            "#00ffff",
            "#fe00fe",
            "#808080",
            "#000000",
        ]

    def test_raises_when_channels_exceed_nine_without_a_fallback(self):
        """Without a fallback colormap, nine default colours cannot cover ten channels."""
        with pytest.raises(ValueError, match="9 but n_colors=10"):
            validate_image_cmap(None, channels=tuple(range(10)), fallback_cmap=None)

    def test_truncates_a_user_palette_to_the_channel_count(self):
        """Extra user colours beyond the channel count are dropped."""
        out = validate_image_cmap(["red", "green", "blue"], channels=("a", "b"))

        assert [mcolors.to_hex(c) for c in out] == ["#ff0000", "#008000"]

    @pytest.mark.parametrize("channels", [("a", "b"), (1, 2)], ids=["strings", "integers"])
    def test_aligns_mapping_and_dataframe_colours_to_the_channel_order(self, channels):
        """Keyed colours follow the channel order, not their own insertion order."""
        mapping = {channels[1]: "#0000ff", channels[0]: "#ff0000"}
        frame = pd.DataFrame(
            {"layer": list(reversed(channels)), "color": ["#0000ff", "#ff0000"]}
        )
        expected = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]

        np.testing.assert_array_equal(
            validate_image_cmap(mapping, channels=channels), expected
        )
        np.testing.assert_array_equal(validate_image_cmap(frame, channels=channels), expected)


class TestMultiChannelAsinhNorm:
    """Per-channel asinh normalization over a channel axis."""

    @pytest.fixture
    def values(self) -> np.ndarray:
        """A (2, 2, 2) y-x-c array; channel 0 spans 0 to 4 and channel 1 spans 5 to 40."""
        return np.asarray([[[0.0, 5.0], [1.0, 10.0]], [[2.0, 20.0], [4.0, 40.0]]], np.float32)

    def test_normalizes_each_channel_by_its_own_limits(self, values):
        """Each channel is scaled by its own min and max before the asinh transform."""
        norm = MultiChannelAsinhNorm(linear_width=2.0)

        out = norm(values)

        expected = [[[0.0, 0.0], [0.333333, 0.195315]], [[0.610524, 0.537996], [1.0, 1.0]]]
        np.testing.assert_allclose(out, expected, atol=1e-6)
        np.testing.assert_array_equal(norm.vmin, [0.0, 5.0])
        np.testing.assert_array_equal(norm.vmax, [4.0, 40.0])

    def test_reads_channels_from_the_configured_axis(self, values):
        """`channel_axis` selects which axis holds the channels."""
        norm = MultiChannelAsinhNorm(linear_width=2.0, channel_axis=0)

        out = norm(np.moveaxis(values, -1, 0))

        expected = [[[0.0, 0.333333], [0.610524, 1.0]], [[0.0, 0.195315], [0.537996, 1.0]]]
        np.testing.assert_allclose(out, expected, atol=1e-6)
        np.testing.assert_array_equal(norm.vmax, [4.0, 40.0])

    @pytest.mark.parametrize(
        ("clip", "expected"),
        [
            (True, [[[0.0, 0.554562], [0.0, 1.0]], [[0.152693, 1.0], [0.433035, 1.0]]]),
            (
                False,
                [
                    [[-0.152693, 0.554562], [0.0, 1.0]],
                    [[0.152693, 1.487388], [0.433035, 1.9783]],
                ],
            ),
        ],
        ids=["clipped", "unclipped"],
    )
    def test_applies_shared_scalar_limits_to_every_channel(self, values, clip, expected):
        """Scalar limits apply to all channels; `clip` bounds the output to the unit range."""
        norm = MultiChannelAsinhNorm(linear_width=2.0, vmin=1.0, vmax=10.0, clip=clip)

        np.testing.assert_allclose(norm(values), expected, atol=1e-6)

    @pytest.mark.xfail(
        strict=True,
        reason="per-channel vmin and vmax are documented but the matplotlib base rejects them",
    )
    def test_accepts_per_channel_limits(self, values):
        """A sequence of limits, one per channel, normalizes like the autoscaled limits."""
        norm = MultiChannelAsinhNorm(linear_width=2.0, vmin=[0.0, 5.0], vmax=[4.0, 40.0])

        expected = [[[0.0, 0.0], [0.333333, 0.195315]], [[0.610524, 0.537996], [1.0, 1.0]]]
        np.testing.assert_allclose(norm(values), expected, atol=1e-6)

    def test_stays_lazy_and_matches_numpy_for_dask_input(self, values, mocker):
        """A dask input yields a dask output and per-channel limits without executing."""
        spy = mocker.spy(dask.base, "compute")
        norm = MultiChannelAsinhNorm(linear_width=2.0)

        out = norm(da.from_array(values, chunks=(1, 2, 2)))

        assert isinstance(out, da.Array)
        assert isinstance(norm.vmax, da.Array)
        spy.assert_not_called()
        expected = [[[0.0, 0.0], [0.333333, 0.195315]], [[0.610524, 0.537996], [1.0, 1.0]]]
        np.testing.assert_allclose(out.compute(), expected, atol=1e-6)

    def test_inverse_recovers_the_input_after_normalization(self, values):
        """The inverse transform maps normalized values back onto the data."""
        norm = MultiChannelAsinhNorm(linear_width=2.0)

        np.testing.assert_allclose(norm.inverse(norm(values)), values, rtol=1e-5)

    def test_inverse_recovers_the_input_lazily_for_dask(self, values):
        """A dask inverse stays lazy and recovers the data on compute."""
        norm = MultiChannelAsinhNorm(linear_width=2.0)

        out = norm.inverse(norm(da.from_array(values, chunks=(1, 2, 2))))

        assert isinstance(out, da.Array)
        np.testing.assert_allclose(out.compute(), values, rtol=1e-5)

    def test_maps_a_constant_channel_to_zero(self):
        """A channel whose min equals its max normalizes to zero, like ``Normalize``."""
        values = np.asarray(
            [[[1.0, 0.0], [1.0, 10.0]], [[1.0, 20.0], [1.0, 40.0]]], np.float32
        )

        out = MultiChannelAsinhNorm()(values)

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
    """`ColorTransform.get_display_image` turns a spatial image into a displayable RGB array."""

    @staticmethod
    def _image(data, channels: list[str]) -> DataArray:
        """A c-y-x image with the given channel names."""
        data = np.asarray(data, dtype=float)
        coords = {"c": channels, "y": range(data.shape[1]), "x": range(data.shape[2])}
        return DataArray(data, dims=("c", "y", "x"), coords=coords)

    def test_returns_the_image_itself_when_it_is_grayscale(self):
        """A two-dimensional image needs no colour transformation."""
        image = DataArray(
            [[0.0, 1.0], [2.0, 3.0]], dims=("y", "x"), coords={"y": [0, 1], "x": [0, 1]}
        )

        assert ColorTransform(image=image).get_display_image() is image

    def test_transposes_channels_last_when_channels_are_rgb(self):
        """An r-g-b labelled image is returned as y-x-c with its values untouched."""
        image = self._image(
            [[[1, 2], [3, 4]], [[10, 20], [30, 40]], [[100, 110], [120, 130]]], ["r", "g", "b"]
        )

        out = ColorTransform(image=image).get_display_image()

        assert out.dims == ("y", "x", "c")
        np.testing.assert_array_equal(
            out.values, [[[1, 10, 100], [2, 20, 110]], [[3, 30, 120], [4, 40, 130]]]
        )

    def test_mixes_three_marker_channels_instead_of_treating_them_as_rgb(self):
        """Three marker-labelled channels are mixed with the default marker palette."""
        image = self._image(np.ones((3, 2, 2)), ["CD3", "CD8", "DAPI"])

        out = ColorTransform(image=image, ctransform="linear").get_display_image()

        assert out.shape == (2, 2, 3)
        np.testing.assert_allclose(out[0, 0], [0.886275, 1.0, 1.0], atol=1e-6)

    def test_mixes_channels_linearly_with_the_colour_matrix(self):
        """Linear mixing is the dot product of channel values with the colour matrix."""
        image = self._image([[[0.1, 0.2], [0.3, 0.4]], [[0.1, 0.2], [0.3, 0.4]]], ["a", "b"])
        cmap = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0]])

        out = ColorTransform(image=image, cmap=cmap, ctransform="linear").get_display_image()

        expected = [[[0.1, 0.05, 0.0], [0.2, 0.1, 0.0]], [[0.3, 0.15, 0.0], [0.4, 0.2, 0.0]]]
        assert out.dtype == np.float32
        np.testing.assert_array_equal(out, np.asarray(expected, np.float32))

    def test_clips_mixed_values_to_the_unit_range(self):
        """Mixed RGB values are clipped into [0, 1]."""
        image = self._image([[[300, -1]], [[2, 400]]], ["a", "b"])
        cmap = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        out = ColorTransform(image=image, cmap=cmap, ctransform="linear").get_display_image()

        np.testing.assert_array_equal(out, np.asarray([[[1, 1, 0], [0, 1, 0]]], np.float32))

    def test_scales_channels_with_asinh_before_mixing(self):
        """The asinh transform normalizes each channel before the colour matrix is applied."""
        image = self._image([[[0, 1], [2, 4]], [[1, 2], [3, 6]]], ["a", "b"])
        cmap = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        out = ColorTransform(
            image=image, cmap=cmap, ctransform="asinh", contrast=2, epsilon=1e-6
        ).get_display_image()

        expected = [
            [[0.0, 0.0, 0.0], [0.259089, 0.207464, 0.0]],
            [[0.514257, 0.412895, 0.0], [1.0, 1.0, 0.0]],
        ]
        np.testing.assert_allclose(out, expected, atol=1e-6)

    @pytest.mark.parametrize(
        ("gamma", "expected"),
        [
            pytest.param(2.0, [[[0.0625, 0.25, 0.0], [1.0, 0.0625, 0.0]]], id="scalar"),
            pytest.param(
                [1.0, 2.0], [[[0.25, 0.25, 0.0], [1.0, 0.0625, 0.0]]], id="per-channel"
            ),
        ],
    )
    def test_applies_gamma_to_channels_before_mixing(self, gamma, expected):
        """A scalar gamma applies to every channel; a vector applies per channel."""
        image = self._image([[[0.25, 1.0]], [[0.5, 0.25]]], ["a", "b"])
        cmap = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        out = ColorTransform(
            image=image, cmap=cmap, ctransform="linear", gamma=gamma
        ).get_display_image()

        np.testing.assert_allclose(out, expected)

    def test_maps_legacy_contrast_to_linear_width_and_drops_epsilon(self):
        """`contrast` becomes its reciprocal linear width; `epsilon` is discarded."""
        image = self._image([[[0, 1]], [[1, 2]]], ["a", "b"])

        transform = ColorTransform(image=image, ctransform="asinh", contrast=4, epsilon=1e-6)

        assert transform.ctransform_kwargs == {"linear_width": 0.25}

    def test_keeps_an_explicit_linear_width_over_contrast(self):
        """An explicit linear width wins when `contrast` is also given."""
        image = self._image([[[0, 1]], [[1, 2]]], ["a", "b"])

        transform = ColorTransform(
            image=image, ctransform="asinh", linear_width=2.0, contrast=4
        )

        assert transform.ctransform_kwargs == {"linear_width": 2.0}

    def test_raises_when_ctransform_is_unsupported(self):
        """Only the asinh and linear transforms are supported."""
        image = self._image([[[0, 1]], [[1, 2]]], ["a", "b"])

        with pytest.raises(ValueError, match="Unsupported ctransform='log'"):
            ColorTransform(image=image, ctransform="log").get_display_image()

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "ImageProperties.from_spatial_image raises a broadcast error on a z-y-x image "
            "before the channel check can report the missing 'c' dimension"
        ),
    )
    def test_raises_when_a_multichannel_image_has_no_channel_dimension(self):
        """A three-dimensional image without a ``c`` dimension reports the missing channels."""
        image = DataArray(np.zeros((2, 2, 2)), dims=("z", "y", "x"))

        with pytest.raises(ValueError, match="Image must have a 'c' dimension"):
            ColorTransform(image=image).get_display_image()

    def test_stays_lazy_for_a_dask_backed_image(self, image, mocker):
        """A dask-backed image produces a dask display array without executing the graph."""
        spy = mocker.spy(dask.base, "compute")

        out = ColorTransform(image=image).get_display_image()

        assert isinstance(out, da.Array)
        assert out.shape == (64, 128, 3)
        spy.assert_not_called()
