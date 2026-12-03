"""Tests for Sidus color map normalization utilities."""

import dask.array as da
import dask.base
import numpy as np
import pandas as pd
import pytest
from matplotlib import colormaps
from matplotlib import colors as mcolors
from xarray import DataArray

from sidus.logging.exceptions import SidusTypeError, SidusValueError
from sidus.shared._enums import PlotBackend
from sidus.testing import LabelsConfig, create_labels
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


@pytest.fixture
def dataframe_cmap() -> pd.DataFrame:
    """A DataFrame colormap keyed on ``group`` and ``layer`` with a hex ``color`` column."""
    return pd.DataFrame(
        {
            "group": pd.Categorical(["b", "a"], categories=["b", "a"]),
            "layer": ["b", "a"],
            "color": ["#0000ff", "#ff0000"],
        }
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
        """Registered, colorcet, segmented, and instance colormaps all supply hex colours."""
        selected = ColorSelector().select_distinct_colors(
            3, cmap=["#ff0000"], fallback_cmap=fallback_cmap
        )

        assert selected[0] == "#ff0000"
        assert len(selected) == 3
        assert all(mcolors.to_hex(color) == color for color in selected[1:])

    @pytest.mark.parametrize(
        "cmap",
        [
            pytest.param(["red"], id="named"),
            pytest.param([np.asarray([1.0, 0.0, 0.0])], id="ndarray"),
        ],
    )
    def test_keeps_base_colours_as_given_when_their_form_varies(self, cmap):
        """Base colours of any form lead the selection and are excluded from the fallback."""
        selected = ColorSelector().select_distinct_colors(
            3, cmap=cmap, fallback_cmap="cet_glasbey"
        )

        assert selected[0] is cmap[0]
        assert len(selected) == 3

    def test_selects_the_leading_colormap_entries_when_no_base_colours_are_given(self):
        """Without base colours the palette is the colormap's first entries, in order."""
        selected = ColorSelector().select_distinct_colors(4, fallback_cmap="cet_glasbey_dark")

        assert selected == ["#d70000", "#8c3cff", "#028800", "#00acc7"]

    def test_walks_the_colormap_in_order_when_a_base_colour_is_excluded(self):
        """A base colour in the colormap is skipped and the walk keeps colormap order."""
        selected = ColorSelector().select_distinct_colors(
            3, cmap=["#d70000"], fallback_cmap="cet_glasbey_dark"
        )

        assert selected == ["#d70000", "#8c3cff", "#028800"]

    @pytest.mark.parametrize(
        ("fallback_cmap", "error", "match"),
        [
            pytest.param("no_such_map", ValueError, "Unknown colormap", id="unknown-name"),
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
            (
                pd.DataFrame,
                {"group": ["b", "a"], "color": ["#ff0000", "#0000ff"]},
                ["#ff0000", "#0000ff"],
            ),
            (str, "tab10", ["#1f77b4", "#ff7f0e"]),
            (mcolors.ListedColormap, ["red", "blue"], ["#ff0000", "#0000ff"]),
            (list, ["red", "blue"], ["#ff0000", "#0000ff"]),
            (tuple, [(255, 0, 0), (0, 0, 255)], ["#ff0000", "#0000ff"]),
            (np.asarray, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], ["#ff0000", "#0000ff"]),
            (None, None, ["#1f77b4", "#ff7f0e"]),
        ],
        ids=[
            "dataframe",
            "colormap-name",
            "listed-colormap",
            "named-colours",
            "byte-rgb-tuple",
            "float-rgb-array",
            "none-input",
        ],
    )
    def test_exports_present_colours_when_input_type_varies(self, build, data, expected):
        """DataFrame, name, Colormap, and colour sequences all export the same hex list."""
        assert (
            ColorMapNormalizer(
                None if build is None else build(data),
                categories=("b", "a"),
                column_name="group",
            ).to_bokeh()
            == expected
        )

    @pytest.mark.parametrize(
        ("cmap", "name", "first", "last"),
        [
            pytest.param(None, "viridis", "#440154", "#fde725", id="default"),
            pytest.param("Blues", "Blues", "#f7fbff", "#08306b", id="named"),
        ],
    )
    def test_preserves_a_named_colormap_when_a_column_is_continuous(
        self, cmap, name, first, last
    ):
        """A continuous column keeps its colormap; bokeh samples the whole lookup table."""
        normalizer = ColorMapNormalizer(cmap, column_name="score")
        hexes = normalizer.to_bokeh()

        assert normalizer.to_geopandas().name == name
        assert normalizer.to_datashader().name == name
        assert len(hexes) == 256
        assert (hexes[0], hexes[-1]) == (first, last)

    def test_passes_a_colormap_instance_through_when_a_column_is_continuous(self):
        """A Colormap for a continuous column is exported as the same object."""
        cmap = mcolors.LinearSegmentedColormap.from_list("two", ["red", "blue"])
        normalizer = ColorMapNormalizer(cmap, column_name="score")

        assert normalizer.to_geopandas() is cmap
        assert normalizer.to_datashader() is cmap

    @pytest.mark.parametrize(
        "kwargs",
        [{"categories": ("a", "b")}, {"column_name": "score"}],
        ids=["categorical", "continuous"],
    )
    def test_resolves_colorcet_and_rejects_unknown_when_cmap_is_a_name(self, kwargs):
        """A colorcet name resolves and an unknown name raises, categorical or continuous."""
        out = ColorMapNormalizer("glasbey", **kwargs).to_geopandas()

        assert [mcolors.to_hex(color) for color in out([0, 1])] == ["#d70000", "#8c3cff"]
        with pytest.raises(SidusValueError, match="Unknown colormap"):
            ColorMapNormalizer("no_such_map", **kwargs).to_geopandas()

    def test_defaults_to_a_seeded_random_palette_when_nothing_is_known(self):
        """With neither categories nor a column, the same 100 random colours are drawn."""
        first = ColorMapNormalizer(None).to_bokeh()
        second = ColorMapNormalizer(None).to_bokeh()

        assert len(first) == 100
        assert first == second
        assert first[0] == "#a2450a"

    def test_samples_a_segmented_colormap_across_its_range(self):
        """A segmented colormap yields its endpoints and evenly spaced interior colours."""
        out = ColorMapNormalizer("Blues", categories=("a", "b", "c")).to_bokeh()

        assert out == ["#f7fbff", "#6aaed6", "#08306b"]

    @pytest.mark.parametrize(
        ("build", "data", "n_categories", "tail"),
        [
            (mcolors.ListedColormap, ["red", "blue"], 3, ["#0000ff", "#ff0000"]),
            (str, "tab10", 12, ["#1f77b4", "#ff7f0e"]),
        ],
        ids=["listed-colormap", "colormap-name"],
    )
    def test_repeats_a_listed_colormap_when_categories_exceed_its_colours(
        self, build, data, n_categories, tail
    ):
        """A listed colormap wraps around, so the category after its last colour takes colour 0."""
        out = ColorMapNormalizer(build(data), categories=tuple(range(n_categories))).to_bokeh()

        assert len(out) == n_categories
        assert out[-2:] == tail

    @pytest.mark.parametrize(
        ("build", "data", "categories", "column_name", "match"),
        [
            (pd.DataFrame, {"group": ["a"], "color": ["red"]}, ("a", "b"), None, "name=None"),
            (pd.DataFrame, {"group": ["a"], "color": ["red"]}, ("a", "b"), "x", "name='x'"),
            (
                pd.DataFrame,
                {"group": ["a"], "fill": ["#ff0000"]},
                ("a",),
                "group",
                "both a 'color' column and a column",
            ),
            (list, ["red"], ("a", "b"), None, "1 but n_colors=2"),
            (dict, {"a": "red"}, ("a", "b"), None, "A color must be provided"),
        ],
        ids=[
            "dataframe-no-column-name",
            "dataframe-unknown-column",
            "dataframe-lacks-color-column",
            "sequence-too-short",
            "mapping-lacks-a-category",
        ],
    )
    def test_raises_when_input_cannot_be_aligned_with_categories(
        self, build, data, categories, column_name, match
    ):
        """A colormap that cannot be aligned with the data or its categories is rejected."""
        with pytest.raises(ValueError, match=match):
            ColorMapNormalizer(
                build(data), categories=categories, column_name=column_name
            ).to_bokeh()


class TestColorMapNormalizerCategories:
    """Colours follow the declared category order, and every category is accounted for."""

    @pytest.mark.parametrize(
        ("n_colours", "expected"),
        [
            pytest.param(2, [None, "#ff0000", "#008000", None], id="present-only"),
            pytest.param(3, ["#ff0000", "#008000", "#0000ff", None], id="reaches-present"),
            pytest.param(4, ["#ff0000", "#008000", "#0000ff", "#ffffff"], id="all-declared"),
            pytest.param(5, ["#ff0000", "#008000", "#0000ff", "#ffffff"], id="drops-extras"),
        ],
    )
    def test_lays_a_sequence_over_declared_categories_or_the_present_ones(
        self, n_colours, expected
    ):
        """Colour k goes to declared category k, or to present category k as a fallback.

        A sequence that cannot reach every present category is laid over the present
        categories instead, still in declared order.
        """
        cmap = ["red", "green", "blue", "white", "black"][:n_colours]
        categories = ("a", "b", "c", "d")

        declared = ColorMapNormalizer(
            cmap, categories=categories, present_cats=("b", "c")
        ).to_bokeh()
        permuted = ColorMapNormalizer(
            cmap, categories=categories, present_cats=("c", "b")
        ).to_bokeh()

        assert declared == expected
        assert permuted == expected

    def test_drops_extra_colours_when_a_sequence_is_laid_over_present_categories(self):
        """Colours beyond the present categories are dropped, as they are for declared ones."""
        out = ColorMapNormalizer(
            ["red", "green", "blue"], categories=("a", "b", "c", "d"), present_cats=("c", "d")
        ).to_bokeh()

        assert out == [None, None, "#ff0000", "#008000"]

    def test_spreads_a_listed_colormap_over_declared_categories_unlike_a_sequence(self):
        """Two colours repeat over every declared category as a colormap, not as a sequence.

        A sequence of the same colours aligns to the present categories instead.
        """
        categories, present_cats = ("a", "b", "c", "d"), ("b", "c")
        colormap = mcolors.ListedColormap(["red", "blue"])

        repeated = ColorMapNormalizer(
            colormap, categories=categories, present_cats=present_cats
        ).to_bokeh()
        aligned = ColorMapNormalizer(
            ["red", "blue"], categories=categories, present_cats=present_cats
        ).to_bokeh()

        assert repeated == ["#ff0000", "#0000ff", "#ff0000", "#0000ff"]
        assert aligned == [None, "#ff0000", "#0000ff", None]

    def test_orders_a_mapping_by_declared_categories_or_sorted_keys(self):
        """Declared order wins over insertion order; without categories the keys are sorted."""
        cmap = {"b": "#0000ff", "a": "#ff0000", "extra": "#00ff00"}

        declared = ColorMapNormalizer(
            cmap, categories=("extra", "b", "a"), present_cats=("b", "a")
        ).to_datashader()
        unordered = ColorMapNormalizer(cmap).to_datashader()

        assert list(declared.items()) == [
            ("extra", (0, 255, 0)),
            ("b", (0, 0, 255)),
            ("a", (255, 0, 0)),
        ]
        assert list(unordered.items()) == [
            ("a", (255, 0, 0)),
            ("b", (0, 0, 255)),
            ("extra", (0, 255, 0)),
        ]

    def test_exports_a_sequence_as_a_list_when_no_categories_are_given(self):
        """A colour sequence without categories has nothing to key on, so it stays a list."""
        assert ColorMapNormalizer(["red", "blue"]).to_datashader() == [
            (255, 0, 0),
            (0, 0, 255),
        ]

    @pytest.mark.parametrize(
        ("build", "data"),
        [
            (list, ["red", "lime", "blue", "white"]),
            (mcolors.ListedColormap, ["red", "lime", "blue", "white"]),
            (dict, {"a": "red", "b": "lime", "c": "blue", "d": "white"}),
        ],
        ids=["sequence", "listed", "mapping"],
    )
    def test_every_export_spans_all_declared_categories_when_present_is_a_subset(
        self, build, data
    ):
        """Each backend gets one colour per declared category, whatever the present order."""
        normalizer = ColorMapNormalizer(
            build(data), categories=("a", "b", "c", "d"), present_cats=("c", "b")
        )
        geopandas = normalizer.to_geopandas()
        matrix = normalizer.to_image_matrix()

        assert isinstance(geopandas, mcolors.ListedColormap)
        assert [mcolors.to_hex(c) for c in geopandas.colors] == [
            "#ff0000",
            "#00ff00",
            "#0000ff",
            "#ffffff",
        ]
        assert normalizer.to_datashader() == {
            "a": (255, 0, 0),
            "b": (0, 255, 0),
            "c": (0, 0, 255),
            "d": (255, 255, 255),
        }
        assert normalizer.to_bokeh() == ["#ff0000", "#00ff00", "#0000ff", "#ffffff"]
        assert matrix.dtype == np.float64
        np.testing.assert_array_equal(matrix, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])

    def test_fills_an_uncoloured_category_when_a_mapping_lacks_it(self):
        """Colour backends fill a category without a colour with black; bokeh keeps a None."""
        normalizer = ColorMapNormalizer(
            {"b": "lime", "c": "blue"},
            categories=("a", "b", "c", "d"),
            present_cats=("b", "c"),
        )

        assert [mcolors.to_hex(c) for c in normalizer.to_geopandas().colors] == [
            "#000000",
            "#00ff00",
            "#0000ff",
            "#000000",
        ]
        assert normalizer.to_datashader() == {
            "a": (0, 0, 0),
            "b": (0, 255, 0),
            "c": (0, 0, 255),
            "d": (0, 0, 0),
        }
        assert normalizer.to_bokeh() == [None, "#00ff00", "#0000ff", None]


class TestValidateDataframeCmap:
    """`validate_dataframe_cmap` reads categories from the data and dispatches on the backend."""

    @pytest.mark.parametrize(
        ("categories", "present_cats", "expected"),
        [
            (["b", "a"], ["b", "a"], {"b": (255, 0, 0), "a": (0, 255, 0)}),
            (
                ["a", "b", "c"],
                ["a", "b"],
                {"a": (255, 0, 0), "b": (0, 255, 0), "c": (0, 0, 255)},
            ),
        ],
        ids=["declared-order", "unobserved"],
    )
    def test_reads_declared_categories_from_a_categorical_column(
        self, categories, present_cats, expected
    ):
        """The column's own category order drives colour assignment and spans unobserved ones."""
        out = validate_dataframe_cmap(
            cmap=["red", "lime", "blue"],
            column_name="group",
            data_df=pd.DataFrame(
                {"group": pd.Categorical(present_cats, categories=categories)}
            ),
            present_cats=present_cats,
            plotting_backend="datashader",
        )

        assert out == expected
        assert list(out) == categories

    def test_dispatches_each_backend_export_when_the_column_is_not_categorical(
        self, dataframe_cmap
    ):
        """A plain column declares the present categories; the backend selects the format."""
        inputs = {
            "cmap": dataframe_cmap,
            "column_name": "group",
            "data_df": pd.DataFrame({"group": ["b", "a"]}),
            "present_cats": ["b", "a"],
        }

        geopandas = validate_dataframe_cmap(**inputs)

        assert isinstance(geopandas, mcolors.ListedColormap)
        assert [mcolors.to_hex(c) for c in geopandas.colors] == ["#0000ff", "#ff0000"]
        assert validate_dataframe_cmap(**inputs, plotting_backend="datashader") == {
            "b": (0, 0, 255),
            "a": (255, 0, 0),
        }
        assert validate_dataframe_cmap(**inputs, plotting_backend=PlotBackend.BOKEH) == [
            "#0000ff",
            "#ff0000",
        ]

    def test_raises_when_a_mapping_has_neither_column_nor_categories(self):
        """A mapping colormap needs a column or present categories to align to."""
        with pytest.raises(ValueError, match="Invalid colormap configuration"):
            validate_dataframe_cmap(
                data_df=pd.DataFrame({"group": ["b", "a"]}), cmap={"a": "red"}
            )

    def test_raises_when_the_backend_is_unsupported(self, dataframe_cmap):
        """Only the PlotBackend members are valid export targets."""
        with pytest.raises(ValueError, match="Invalid PlotBackend 'unknown'"):
            validate_dataframe_cmap(
                data_df=pd.DataFrame({"group": ["b", "a"]}),
                cmap=dataframe_cmap,
                column_name="group",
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

    @pytest.mark.parametrize("channels", [("a", "b"), (1, 2)], ids=["strings", "integers"])
    def test_aligns_mapping_and_dataframe_colours_to_the_channel_order(self, channels):
        """Keyed colours follow the channel order, not their own insertion order."""
        mapping = {channels[1]: "#0000ff", channels[0]: "#ff0000"}
        frame = pd.DataFrame(
            {
                "layer": list(reversed(channels)),
                "color": ["#0000ff", "#ff0000"],
            }
        )
        expected = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]

        np.testing.assert_array_equal(
            validate_image_cmap(mapping, channels=channels), expected
        )
        np.testing.assert_array_equal(validate_image_cmap(frame, channels=channels), expected)


class TestValidateLabelsCmap:
    """`validate_labels_cmap` turns a label image's `cmap` or `color` into a colour table."""

    def test_defaults_to_glasbey_when_cmap_is_none(self):
        """No `cmap` is the glasbey table entry for entry, not the darker shapes fallback."""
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
            (dict, {0: "red", 1: "blue"}, SidusValueError, "0 is unlabeled"),
            (list, [], SidusValueError, "holds no colors"),
            (dict, {}, SidusValueError, "holds no colors"),
        ],
        ids=["frame", "str-key", "float-key", "bool-key", "key-0", "empty-list", "empty-map"],
    )
    def test_raises_when_cmap_cannot_colour_label_ids(self, build, data, error, match):
        """A DataFrame, a non-integer key, the unlabeled id 0, and an empty table fail."""
        with pytest.raises(error, match=match):
            validate_labels_cmap(build(data))


class TestMultiChannelAsinhNorm:
    """Per-channel asinh normalization over a channel axis."""

    @pytest.fixture
    def values(self) -> np.ndarray:
        """A (2, 2, 2) y-x-c array; channel 0 spans 0 to 4 and channel 1 spans 5 to 40."""
        return np.asarray([[[0.0, 5.0], [1.0, 10.0]], [[2.0, 20.0], [4.0, 40.0]]], np.float32)

    def test_normalizes_each_channel_by_its_own_limits(self, values):
        """Each channel is scaled by its own min and max, autoscaled or given explicitly."""
        norm = MultiChannelAsinhNorm(linear_width=2.0)
        explicit = MultiChannelAsinhNorm(linear_width=2.0, vmin=[0.0, 5.0], vmax=[4.0, 40.0])

        out = norm(values)

        expected = [[[0.0, 0.0], [0.333333, 0.195315]], [[0.610524, 0.537996], [1.0, 1.0]]]
        np.testing.assert_allclose(out, expected, atol=1e-6)
        np.testing.assert_allclose(explicit(values), expected, atol=1e-6)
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

    def test_inverse_recovers_the_input_eagerly_and_lazily(self, values):
        """The inverse maps normalized values back onto the data; a dask input stays lazy."""
        eager_norm = MultiChannelAsinhNorm(linear_width=2.0)
        lazy_norm = MultiChannelAsinhNorm(linear_width=2.0)

        eager = eager_norm.inverse(eager_norm(values))
        lazy = lazy_norm.inverse(lazy_norm(da.from_array(values, chunks=(1, 2, 2))))

        np.testing.assert_allclose(eager, values, rtol=1e-5)
        assert isinstance(lazy, da.Array)
        np.testing.assert_allclose(lazy.compute(), values, rtol=1e-5)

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

    def test_mixes_channels_linearly_and_clips_to_the_unit_range(self):
        """Linear mixing is the dot product with the colour matrix, clipped into [0, 1]."""
        cmap = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0]])
        image = self._image([[[0.1, 0.2], [0.3, 0.4]], [[0.1, 0.2], [0.3, 0.4]]], ["a", "b"])
        overflow = self._image([[[300, -1]], [[2, 400]]], ["a", "b"])

        out = ColorTransform(image=image, cmap=cmap, ctransform="linear").get_display_image()
        clipped = ColorTransform(
            image=overflow, cmap=cmap, ctransform="linear"
        ).get_display_image()

        expected = [[[0.1, 0.05, 0.0], [0.2, 0.1, 0.0]], [[0.3, 0.15, 0.0], [0.4, 0.2, 0.0]]]
        assert out.dtype == np.float32
        np.testing.assert_array_equal(out, np.asarray(expected, np.float32))
        np.testing.assert_array_equal(
            clipped, np.asarray([[[1, 1, 0], [0, 1, 0]]], np.float32)
        )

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

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"contrast": 4, "epsilon": 1e-6}, {"linear_width": 0.25}),
            ({"linear_width": 2.0, "contrast": 4}, {"linear_width": 2.0}),
        ],
        ids=["legacy-contrast", "explicit-linear-width"],
    )
    def test_maps_legacy_contrast_to_linear_width_unless_one_is_given(self, kwargs, expected):
        """A legacy `contrast` becomes its reciprocal linear width and `epsilon` is dropped."""
        image = self._image([[[0, 1]], [[1, 2]]], ["a", "b"])

        transform = ColorTransform(image=image, ctransform="asinh", **kwargs)

        assert transform.ctransform_kwargs == expected

    def test_raises_when_ctransform_is_unsupported(self):
        """Only the asinh and linear transforms are supported."""
        image = self._image([[[0, 1]], [[1, 2]]], ["a", "b"])

        with pytest.raises(ValueError, match="Unsupported ctransform='log'"):
            ColorTransform(image=image, ctransform="log").get_display_image()

    def test_stays_lazy_for_a_dask_backed_image(self, image, mocker):
        """A dask-backed image produces a dask display array without executing the graph."""
        spy = mocker.spy(dask.base, "compute")

        out = ColorTransform(image=image).get_display_image()

        assert isinstance(out, da.Array)
        assert out.shape == (64, 128, 3)
        spy.assert_not_called()


class TestLabelsColorTransform:
    """`LabelsColorTransform.get_display_image` colours a label image by instance id."""

    @pytest.mark.parametrize(
        ("cmap", "rows"),
        [
            (
                ["red", "lime", (0.0, 0.0, 1.0, 0.2)],
                [[0, 0, 0, 0], [1, 0, 0, 0.5], [0, 1, 0, 0.5], [0, 0, 1, 0.5], [1, 0, 0, 0.5]],
            ),
            (
                {2: "#00ff0033", np.int64(4): "blue"},
                [[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0.5], [0, 0, 0, 0], [0, 0, 1, 0.5]],
            ),
        ],
        ids=["list", "mapping"],
    )
    def test_colours_each_id_by_its_entry_when_cmap_varies(self, labels, cmap, rows):
        """Each id takes its row at `alpha`; unlabeled and unmapped ids are transparent."""
        transform = LabelsColorTransform(labels, cmap=cmap, color=None, alpha=0.5)
        out = transform.get_display_image()

        expected = np.asarray(rows, np.float32)[labels.values]
        np.testing.assert_array_equal(out.compute(), expected)

    def test_cycles_a_continuous_name_when_an_id_passes_its_end(self):
        """Id ``i`` takes viridis entry ``(i - 1) % 256``: 256 the last, 258 the second."""
        labels = create_labels(LabelsConfig(labels_data=np.asarray([[0, 1, 256, 258]])))
        viridis = colormaps["viridis"].colors

        transform = LabelsColorTransform(labels, cmap="viridis", color=None, alpha=1.0)
        out = transform.get_display_image()

        expected = [[0, 0, 0, 0], [*viridis[0], 1], [*viridis[255], 1], [*viridis[1], 1]]
        np.testing.assert_array_equal(out.compute(), np.asarray([expected], np.float32))

    @pytest.mark.parametrize("dtype", ["uint8", "int8"], ids=["uint8", "int8"])
    def test_cycles_glasbey_when_ids_are_a_small_integer_dtype(self, dtype):
        """Ids too narrow to hold the 256-colour default still cycle: id 100 takes entry 99."""
        labels = create_labels(LabelsConfig(labels_data=np.asarray([[0, 1, 100]], dtype)))
        glasbey = colormaps["cet_glasbey"].colors

        transform = LabelsColorTransform(labels, cmap=None, color=None, alpha=1.0)
        out = transform.get_display_image()

        expected = [[0, 0, 0, 0], [*glasbey[0], 1], [*glasbey[99], 1]]
        np.testing.assert_array_equal(out.compute(), np.asarray([expected], np.float32))

    def test_cycles_uint64_ids_exactly_when_they_pass_the_int64_range(self):
        """Id ``2**64 - 1`` takes entry ``(2**64 - 2) % 3 == 2`` of a three-colour list."""
        raster = np.asarray([[0, 2**64 - 1]], np.uint64)
        labels = create_labels(LabelsConfig(labels_data=raster))
        cmap = ["red", "lime", "blue"]

        transform = LabelsColorTransform(labels, cmap=cmap, color=None, alpha=1.0)
        out = transform.get_display_image()

        expected = [[[0, 0, 0, 0], [0, 0, 1, 1]]]
        np.testing.assert_array_equal(out.compute(), np.asarray(expected, np.float32))

    def test_stays_lazy_for_a_dask_backed_label_image(self, labels, mocker):
        """Building the display array runs no compute; it is float32 shaped ``(y, x, 4)``."""
        spy = mocker.spy(dask.base, "compute")

        transform = LabelsColorTransform(labels, cmap=None, color=None, alpha=0.5)
        out = transform.get_display_image()

        assert isinstance(out, da.Array)
        spy.assert_not_called()
        computed = out.compute()
        assert spy.call_count == 1
        assert computed.dtype == np.float32
        assert computed.shape == (6, 8, 4)
