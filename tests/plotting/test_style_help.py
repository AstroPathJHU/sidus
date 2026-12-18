"""Tests for ``style_help``, which prints the keys each ``SpatialPlot`` keyword takes."""

import re
from typing import Any

import pytest

from sidus import plotting as pl
from sidus.logging.exceptions import StyleHelpError
from sidus.shared._constants.plotconst import StyleHelpLayout

INDEX_KEY = re.compile(r"^ +\|- (\w+)=", re.MULTILINE)
"""The key of each line in the index ``style_help(name)`` prints."""


class TestStyleHelp:
    """The route listing, the index of one keyword, and the full description of one key."""

    @staticmethod
    def _help_sections(out: str) -> dict[str, dict[str, Any]]:
        """Parse printed help into its ``with <Style>:`` sections, each with its note and keys.

        Each key holds its default, the description lines printed with it, and the styles named
        with another default.
        """
        column = len(StyleHelpLayout.DESCRIPTION_INDENT)
        sections = {}
        for line in out.splitlines():
            if heading := re.fullmatch(r" +with (\w+):(.*)", line):
                keys = {}
                sections[heading[1]] = {"applies": heading[2].strip(), "keys": keys}
            elif key := INDEX_KEY.match(line):
                padded = len(line) > column and line[column - 1] == " "
                token = line[:column] if padded else line
                entry = keys[key[1]] = {
                    "default": token[key.end() :].rstrip(),
                    "text": [line[column:]] if padded else [],
                    "differing": {},
                    "lines_before_differing": None,
                }
            elif re.match(r" +\(?\w+Style=", line):
                entry["differing"].update(re.findall(r"(\w+Style)=([^,)]+)", line))
                entry["lines_before_differing"] = len(entry["text"])
            elif line.strip() and line.startswith(" "):
                entry["text"].append(line.strip())
        return sections

    def test_lists_each_keyword_with_layer_and_styles_when_called_bare(self, capsys):
        """With no argument each keyword is printed with its layer and its styles."""
        pl.style_help()
        out = capsys.readouterr().out
        flat = " ".join(out.split())
        assert "imshow_kwargs -> ImageLayer\n  with RasterStyle, ImageStyle\n" in out
        assert "labels_kwargs -> LabelsLayer\n  with RasterStyle, LabelsStyle\n" in out
        assert "shapes_kwargs -> ShapesLayer with SpatialObjectStyle, ShapeStyle," in flat
        assert "AnnoGeomsStyle, CellsPolygonGeomStyle, PointsGeomStyle" in flat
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
        ids=["image", "labels", "shapes", "points", "figure", "legend"],
    )
    def test_prints_same_index_for_short_or_keyword(self, capsys, short, keyword, route):
        """The short word and the keyword name the same route and print the same index."""
        pl.style_help(short)
        by_short = capsys.readouterr().out
        pl.style_help(keyword)
        assert capsys.readouterr().out == by_short
        assert by_short.startswith(f"{route}\n")

    def test_index_lists_each_key_under_declaring_style_when_name_given(self, capsys):
        """Each key shows its default and first sentence, under the style declaring it."""
        pl.style_help("images")
        out = capsys.readouterr().out
        sections = self._help_sections(out)
        assert list(sections) == ["RasterStyle", "ImageStyle"]
        scale = sections["RasterStyle"]["keys"]["scale"]
        assert scale["default"] == "None"
        assert scale["text"][0].startswith("Scale level of a multiscale raster")
        ctransform = sections["ImageStyle"]["keys"]["ctransform"]
        assert ctransform["default"] == "'asinh'"
        assert ctransform["text"][0].startswith("Scaling of each channel's intensities")
        assert sections["ImageStyle"]["keys"]["cmap"]["default"] == "None"
        for section in sections.values():
            for key, entry in section["keys"].items():
                summary = " ".join(entry["text"])
                assert summary, key
                assert not re.search(r"\.\s", summary), key
        footer = 'style_help("images", "<key>") prints the full description of one key.\n'
        assert out.endswith(footer)

    def test_index_names_backend_and_differing_defaults_when_name_given(self, capsys):
        """A backend style says when it applies; subclasses with another default are named."""
        pl.style_help("shapes")
        out = capsys.readouterr().out
        sections = self._help_sections(out)
        geom = sections["GeomStyle"]
        assert geom["applies"] == "geopandas backend"
        alpha = geom["keys"]["alpha"]
        assert alpha["default"] == "0.75"
        assert alpha["text"] == ["Fill opacity for shape elements."]
        differing = {"AnnoGeomsStyle": "0.15", "CellsPolygonGeomStyle": "0.25"}
        assert alpha["differing"] == differing
        assert alpha["lines_before_differing"] == 1
        assert sections["DatashaderStyle"]["applies"] == "datashader backend"

    def test_describes_key_under_both_backends_when_both_declare_it(self, capsys):
        """A key two unrelated backend styles declare is described under each of them."""
        pl.style_help("shapes", "alpha")
        out = capsys.readouterr().out
        assert out.startswith('shapes_kwargs["alpha"] -> ShapesLayer\n')
        sections = self._help_sections(out)
        assert list(sections) == ["GeomStyle", "DatashaderStyle"]
        geom, datashader = sections["GeomStyle"], sections["DatashaderStyle"]
        assert geom["applies"] == "geopandas backend"
        alpha = geom["keys"]["alpha"]
        assert alpha["default"] == "0.75"
        differing = {"AnnoGeomsStyle": "0.15", "CellsPolygonGeomStyle": "0.25"}
        assert alpha["differing"] == differing
        assert alpha["lines_before_differing"] == 0
        assert alpha["text"][0] == "Fill opacity for shape elements."
        assert datashader["applies"] == "datashader backend"
        assert datashader["keys"]["alpha"]["default"] == "255"
        assert len(datashader["keys"]["alpha"]["text"]) > 1

    @pytest.mark.parametrize(
        "name",
        ["images", "labels", "shapes", "points", "figure", "legend", "axes"],
        ids=["image", "labels", "shapes", "points", "figure", "legend", "axes"],
    )
    def test_every_key_has_plain_description_when_keyword_asked(self, capsys, name):
        """Each key's description is free of Sphinx markup and opens its index line."""
        pl.style_help(name)
        index = capsys.readouterr().out
        keys = INDEX_KEY.findall(index)
        assert keys
        for key in keys:
            pl.style_help(name, key)
            sections = self._help_sections(capsys.readouterr().out)
            text = [ln for section in sections.values() for ln in section["keys"][key]["text"]]
            assert text, key
            assert not re.search(r"``|:\w+:`", "\n".join(text)), key
            assert " ".join(text[0].split()[:3]) in " ".join(index.split()), key

    @pytest.mark.parametrize(
        "key",
        ["query", "legend_cls", "legend_kwds", "as_datashader", "as_geopandas"],
        ids=["query", "legend-class", "legend-kwds", "datashader-flag", "geopandas-flag"],
    )
    def test_internal_attribute_absent_when_shapes_keys_listed(self, capsys, key):
        """An attribute a caller never passes is left out of the index and refused as a key."""
        pl.style_help("shapes")
        out = capsys.readouterr().out
        assert "|- alpha=" in out
        assert f"|- {key}=" not in out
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
    def test_raises_when_name_or_key_unknown(self, name, key, match):
        """An unknown name or key, or a key without its name, is refused."""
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
