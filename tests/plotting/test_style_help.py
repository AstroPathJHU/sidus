"""Tests for ``style_help``, which prints the keys each ``SpatialPlot`` keyword takes."""

import re

import pytest

from sidus import plotting as pl
from sidus.logging.exceptions import StyleHelpError

INDEX_KEY = re.compile(r"^ +\|- (\w+)=", re.MULTILINE)
"""The key of each line in the index ``style_help(name)`` prints."""


class TestStyleHelp:
    """The route listing, the index of one keyword, and the full description of one key."""

    def test_lists_each_keyword_with_layer_and_styles_when_called_bare(self, capsys):
        """With no argument each keyword is printed with its layer and its styles."""
        pl.style_help()
        out = capsys.readouterr().out
        assert "imshow_kwargs -> ImageLayer\n  with RasterStyle, ImageStyle\n" in out
        assert "labels_kwargs -> LabelsLayer\n  with RasterStyle, LabelsStyle\n" in out
        assert (
            "shapes_kwargs -> ShapesLayer\n  with SpatialObjectStyle, ShapeStyle, Geom" in out
        )
        assert "AnnoGeomsStyle, CellsPolygonGeomStyle, PointsGeomStyle" in " ".join(
            out.split()
        )
        assert "points_kwargs -> PointsLayer\n" in out
        assert "fig_kwargs -> PlotContext\n  with SpatialFigure\n" in out
        assert "**axes_kwargs -> PlotContext\n  with SpatialAxes\n" in out
        assert "legend_kwargs -> PlotContext\n  with LegendStyle, DiscreteGeomLegend" in out

    @pytest.mark.parametrize(
        ("short", "keyword", "route"),
        [
            ("images", "imshow_kwargs", "imshow_kwargs -> ImageLayer"),
            ("labels", "labels_kwargs", "labels_kwargs -> LabelsLayer"),
            ("shapes", "shapes_kwargs", "shapes_kwargs -> ShapesLayer"),
            ("points", "points_kwargs", "points_kwargs -> PointsLayer"),
            ("figure", "fig_kwargs", "fig_kwargs -> PlotContext"),
            ("legend", "legend_kwargs", "legend_kwargs -> PlotContext"),
        ],
        ids=["images", "labels", "shapes", "points", "figure", "legend"],
    )
    def test_prints_same_index_when_short_word_or_keyword_given(
        self, capsys, short, keyword, route
    ):
        """The short word and the keyword name the same route and print the same index."""
        pl.style_help(short)
        by_short = capsys.readouterr().out
        pl.style_help(keyword)
        assert capsys.readouterr().out == by_short
        assert by_short.startswith(f"{route}\n")

    def test_index_lists_each_key_under_declaring_style_when_name_given(self, capsys):
        """Each key is one line of default and first sentence, under the style declaring it."""
        pl.style_help("images")
        out = capsys.readouterr().out
        scale = "  with RasterStyle:\n      |- scale=None                   Scale level of a"
        assert scale in out
        assert "  with ImageStyle:\n      |- cmap=None " in out
        assert "\n      |- ctransform='asinh' " in out
        footer = 'style_help("images", "<key>") prints the full description of one key.\n'
        assert out.endswith(footer)

    def test_index_names_backend_and_differing_defaults_when_name_given(self, capsys):
        """A backend style says when it applies; subclasses with another default are named."""
        pl.style_help("shapes")
        out = capsys.readouterr().out
        alpha = "      |- alpha=0.75                   Fill opacity for shape elements.\n"
        assert f"  with GeomStyle: geopandas backend\n{alpha}" in out
        assert f"{alpha}           (AnnoGeomsStyle=0.15, CellsPolygonGeomStyle=0.25)\n" in out
        assert "  with DatashaderStyle: datashader backend\n" in out
        assert all(len(line) <= 100 for line in out.splitlines())

    def test_describes_key_under_both_backends_when_both_declare_it(self, capsys):
        """A key two unrelated backend styles declare is described under each of them."""
        pl.style_help("shapes", "alpha")
        out = capsys.readouterr().out
        geom = "  with GeomStyle: geopandas backend\n      |- alpha=0.75\n"
        differing = "           (AnnoGeomsStyle=0.15, CellsPolygonGeomStyle=0.25)\n"
        assert out.startswith(f'shapes_kwargs["alpha"] -> ShapesLayer\n{geom}{differing}')
        datashader = out.split(
            "  with DatashaderStyle: datashader backend\n      |- alpha=255\n"
        )
        assert len([line for line in datashader[1].splitlines() if line.strip()]) > 1

    @pytest.mark.parametrize(
        "name", ["images", "labels", "shapes", "points", "figure", "legend", "axes"]
    )
    def test_every_key_has_plain_description_when_keyword_asked(self, capsys, name):
        """Each key's description is free of Sphinx markup and opens its index line."""
        pl.style_help(name)
        index = capsys.readouterr().out
        keys = INDEX_KEY.findall(index)
        assert keys
        for key in keys:
            pl.style_help(name, key)
            details = [ln for ln in capsys.readouterr().out.splitlines() if ln[:11].isspace()]
            text = [ln.strip() for ln in details if not re.match(r" +\(?\w+Style=", ln)]
            assert text, key
            assert not re.search(r"``|:\w+:`", "\n".join(text)), key
            assert " ".join(text[0].split()[:3]) in " ".join(index.split()), key

    @pytest.mark.parametrize(
        "key", ["query", "legend_cls", "legend_kwds", "as_datashader", "as_geopandas"]
    )
    def test_internal_attribute_absent_when_shapes_keys_listed(self, capsys, key):
        """An attribute a caller never passes is left out of the index and refused as a key."""
        pl.style_help("shapes")
        assert f"|- {key}=" not in capsys.readouterr().out
        with pytest.raises(StyleHelpError, match="takes no key"):
            pl.style_help("shapes", key)

    @pytest.mark.parametrize(
        ("name", "key", "match"),
        [
            ("shape", None, "Unknown style name"),
            ("axes_kwargs", None, "Unknown style name"),
            ("shapes", "alph", "takes no key"),
            (None, "alpha", "needs the name"),
        ],
        ids=["unknown-name", "bare-axes-keyword", "unknown-key", "key-without-name"],
    )
    def test_raises_listing_valid_ones_when_name_or_key_unknown(self, name, key, match):
        """An unknown name or key raises an error that lists the valid ones."""
        with pytest.raises(StyleHelpError, match=match):
            pl.style_help(name, key)


class TestSpatialPlotDocstringKeys:
    """The keys the ``SpatialPlot`` docstring names are keys ``style_help`` lists."""

    @pytest.mark.parametrize(
        ("keyword", "name"),
        [
            ("imshow_kwargs", "images"),
            ("labels_kwargs", "labels"),
            ("fig_kwargs", "figure"),
            ("legend_kwargs", "legend"),
            ("**axes_kwargs", "axes"),
        ],
        ids=["images", "labels", "figure", "legend", "axes"],
    )
    def test_named_key_is_listed_when_spatialplot_entry_names_it(self, capsys, keyword, name):
        """Each key an entry names before its ``any other`` pass-through is a listed key."""
        entry = re.search(
            rf"^( +){re.escape(keyword)}: (.+?)(?=^\1\S|^$)",
            pl.SpatialPlot.__doc__,
            flags=re.MULTILINE | re.DOTALL,
        )
        assert entry, keyword
        declared, passthrough, _ = entry.group(2).partition("any other")
        assert passthrough, keyword
        named = set(re.findall(r"``(\w+)``", declared))
        pl.style_help(name)
        listed = set(INDEX_KEY.findall(capsys.readouterr().out))
        assert named
        assert named <= listed, named - listed
