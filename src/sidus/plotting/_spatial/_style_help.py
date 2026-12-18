"""The keys each :class:`~.SpatialPlot` keyword takes, read from the style classes."""

import ast
import inspect
import re
import textwrap
from dataclasses import MISSING, InitVar, dataclass, fields
from functools import cache, cached_property
from itertools import pairwise
from types import MappingProxyType
from typing import Any, Self

from sidus.logging.exceptions import StyleHelpError
from sidus.plotting._spatial._base_styles import (
    LegendStyle,
    SpatialAxes,
    SpatialFigure,
    SpatialStyleBase,
)
from sidus.plotting._spatial._shapes_styles import ContinuousGeomLegend, DiscreteGeomLegend
from sidus.plotting._spatial._spatial_layers import (
    ImageLayer,
    LabelsLayer,
    PointsLayer,
    ShapesLayer,
    SpatialLayer,
)
from sidus.shared._constants.plotconst import SpatialPlotDefaults, StyleHelpLayout

_ROLE = re.compile(r":(?:[\w-]+:)+`([^`]+)`")
_LITERAL = re.compile(r"``([^`]+)``")
_SENTENCE_END = re.compile(r"(?<=\.)\s")


def _role_text(match: re.Match[str]) -> str:
    """Return the text Sphinx renders for one cross-reference role."""
    target = match[1]
    if target.endswith(">") and "<" in target:
        return target.split("<", 1)[0].strip()
    if target.startswith("~"):
        return target.rsplit(".", 1)[-1]
    return target.lstrip(".")


def _plain_text(docstring: str) -> str:
    """Clean an attribute docstring and replace its roles and literals with their text."""
    return _LITERAL.sub(r"\1", _ROLE.sub(_role_text, inspect.cleandoc(docstring)))


@cache
def _attribute_docs(style: type) -> dict[str, str]:
    """Read the attribute docstrings of one class from its source, as Sphinx does."""
    class_def = ast.parse(textwrap.dedent(inspect.getsource(style))).body[0]
    docs = {}
    for node, after in pairwise(class_def.body):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and isinstance(after, ast.Expr)
            and isinstance(after.value, ast.Constant)
            and isinstance(after.value.value, str)
        ):
            docs[node.target.id] = _plain_text(after.value.value)
    return docs


def _first_sentence(description: str) -> str:
    """Return the first sentence of a description's first paragraph."""
    paragraph = " ".join(description.split("\n\n", 1)[0].split())
    return _SENTENCE_END.split(paragraph, maxsplit=1)[0]


@dataclass(frozen=True)
class _StyleRoute:
    """The styles one :class:`~.SpatialPlot` keyword's keys reach, and the keys they declare.

    A key belongs to the style that first declares it; a key two unrelated styles declare
    belongs to both.
    """

    keyword: str
    target: str
    styles: tuple[type[SpatialStyleBase], ...]

    @classmethod
    def from_layer(cls, layer: type[SpatialLayer]) -> Self:
        """Return the route of the keyword whose mapping styles ``layer``."""
        return cls(layer.KEYWORD, layer.__name__, layer.STYLES)

    @cached_property
    def ordered_styles(self) -> list[type[SpatialStyleBase]]:
        """Every style of the route with its style bases, bases first."""
        ordered: list[type[SpatialStyleBase]] = []
        for style in self.styles:
            for base in reversed(style.__mro__):
                if (
                    issubclass(base, SpatialStyleBase)
                    and base is not SpatialStyleBase
                    and base not in ordered
                ):
                    ordered.append(base)
        return ordered

    @staticmethod
    def _default(style: type[SpatialStyleBase], key: str) -> Any:
        """Return the default of ``key`` on ``style``, a read-only mapping as a dict."""
        fld = style.__dataclass_fields__[key]
        default = fld.default if fld.default_factory is MISSING else fld.default_factory()
        return dict(default) if isinstance(default, MappingProxyType) else default

    @staticmethod
    def _caller_keys(style: type[SpatialStyleBase]) -> set[str]:
        """Return the keys of ``style`` a caller passes, init variables included."""
        init_fields = {fld.name for fld in fields(style) if fld.init}
        return {
            name
            for name, fld in style.__dataclass_fields__.items()
            if (name in init_fields or isinstance(fld.type, InitVar))
            and not fld.metadata.get(SpatialPlotDefaults.INTERNAL_FIELD_KEY)
        }

    def _owned_keys(self, style: type[SpatialStyleBase]) -> dict[str, Any]:
        """Return each caller key ``style`` declares and no base declares, with its default."""
        inherited = {
            name for base in style.__mro__[1:] for name in inspect.get_annotations(base)
        }
        caller_keys = self._caller_keys(style)
        return {
            name: self._default(style, name)
            for name in inspect.get_annotations(style)
            if name in caller_keys and name not in inherited
        }

    def headings(self) -> list[tuple[type[SpatialStyleBase], dict[str, Any]]]:
        """Return each style that declares keys, bases first, with its keys and defaults."""
        headings = [(style, self._owned_keys(style)) for style in self.ordered_styles]
        return [(style, keys) for style, keys in headings if keys]

    def differing_defaults(self, owner: type[SpatialStyleBase], key: str) -> list[str]:
        """Return ``<style>=<default>`` for each style below ``owner`` with another default."""
        owner_default = repr(self._default(owner, key))
        subclasses = [
            style
            for style in self.ordered_styles
            if style is not owner and issubclass(style, owner)
        ]
        differing = []
        for style in sorted(subclasses, key=lambda style: style.__name__):
            default = repr(self._default(style, key))
            if default != owner_default:
                differing.append(f"{style.__name__}={default}")
        return differing


class StyleHelp:
    """Collects the keys each :class:`~.SpatialPlot` keyword takes and prints them.

    A layer keyword's route comes from its layer class. The figure, legend, and axes routes
    come from the styles :class:`~.PlotContext` builds.
    """

    def __init__(self) -> None:
        self.routes: dict[str, _StyleRoute] = {
            layer.ELEMENT_TYPE.value: _StyleRoute.from_layer(layer)
            for layer in (ImageLayer, LabelsLayer, ShapesLayer, PointsLayer)
        }
        legend_styles = (LegendStyle, DiscreteGeomLegend, ContinuousGeomLegend)
        self.routes.update(
            {
                "figure": _StyleRoute("fig_kwargs", "PlotContext", (SpatialFigure,)),
                "legend": _StyleRoute("legend_kwargs", "PlotContext", legend_styles),
                "axes": _StyleRoute("**axes_kwargs", "PlotContext", (SpatialAxes,)),
            }
        )
        # axes keys are bare keywords, so only the short word names that route
        self.names: dict[str, str] = {}
        for short, route in self.routes.items():
            self.names[short] = short
            if not route.keyword.startswith("**"):
                self.names[route.keyword] = short

    def _resolve(self, name: str) -> _StyleRoute:
        """Return the route named by its short word or its keyword."""
        if name not in self.names:
            raise StyleHelpError(StyleHelpError.UNKNOWN_NAME, name, self._valid_names())
        return self.routes[self.names[name]]

    def _valid_names(self) -> str:
        """Return every accepted name as one ``or``-joined string."""
        return StyleHelpError.format_list(list(self.names), "or")

    @staticmethod
    def _heading(style: type[SpatialStyleBase]) -> str:
        """Return the ``with <style>:`` line, then :attr:`~.SpatialStyleBase.APPLIES_WHEN`."""
        applies = f" {style.APPLIES_WHEN}" if style.APPLIES_WHEN else ""
        return f"{StyleHelpLayout.HEADING_INDENT}with {style.__name__}:{applies}"

    @staticmethod
    def _differing_lines(differing: list[str]) -> list[str]:
        """Wrap the styles whose default differs into parenthesized detail lines."""
        if not differing:
            return []
        return textwrap.wrap(
            f"({', '.join(differing)})",
            width=StyleHelpLayout.LINE_WIDTH,
            initial_indent=StyleHelpLayout.DETAIL_INDENT,
            subsequent_indent=f"{StyleHelpLayout.DETAIL_INDENT} ",
            break_long_words=False,
        )

    @staticmethod
    def _key_line(owner: type[SpatialStyleBase], key: str, default: Any) -> str:
        """Return the index line of one key, wrapped to the line width."""
        shown = repr(default)
        if len(shown) > StyleHelpLayout.DEFAULT_WIDTH:
            shown = f"{shown[: StyleHelpLayout.DEFAULT_WIDTH - 3]}..."
        token = f"{StyleHelpLayout.KEY_INDENT}{StyleHelpLayout.KEY_MARKER}{key}={shown}"
        indent = StyleHelpLayout.DESCRIPTION_INDENT
        summary = textwrap.fill(
            _first_sentence(_attribute_docs(owner).get(key, "")),
            width=StyleHelpLayout.LINE_WIDTH,
            initial_indent=indent,
            subsequent_indent=indent,
            break_long_words=False,
            break_on_hyphens=False,
        )
        if len(token) >= len(indent):
            return f"{token}\n{summary}"
        return f"{token:<{len(indent)}}{summary.lstrip()}".rstrip()

    def routes_text(self) -> str:
        """Return each keyword with its layer and every style its keys reach."""
        lines = []
        for route in self.routes.values():
            lines.append(f"{route.keyword} -> {route.target}")
            names = ", ".join(style.__name__ for style in route.ordered_styles)
            lines.extend(
                textwrap.wrap(
                    f"with {names}",
                    width=StyleHelpLayout.LINE_WIDTH,
                    initial_indent=StyleHelpLayout.HEADING_INDENT,
                    subsequent_indent=StyleHelpLayout.HEADING_INDENT * 3,
                )
            )
        footer = (
            'style_help("<name>") lists the keys of one keyword. <name> is '
            f"{self._valid_names()}."
        )
        footer_lines = textwrap.wrap(footer, width=StyleHelpLayout.LINE_WIDTH)
        return "\n".join([*lines, "", *footer_lines])

    def keys_text(self, name: str) -> str:
        """Return every key of one keyword, one line each, grouped by declaring style."""
        route = self._resolve(name)
        short = self.names[name]
        lines = [f"{route.keyword} -> {route.target}"]
        for style, keys in route.headings():
            lines.append(self._heading(style))
            for key, default in keys.items():
                lines.append(self._key_line(style, key, default))
                lines.extend(self._differing_lines(route.differing_defaults(style, key)))
        footer = f'style_help("{short}", "<key>") prints the full description of one key.'
        return "\n".join([*lines, "", footer])

    def key_text(self, name: str, key: str) -> str:
        """Return the full description of one key under each style that declares it."""
        route = self._resolve(name)
        headings = route.headings()
        owners = [(style, keys[key]) for style, keys in headings if key in keys]
        if not owners:
            valid = list(dict.fromkeys(k for _, keys in headings for k in keys))
            raise StyleHelpError(
                StyleHelpError.UNKNOWN_KEY,
                route.keyword,
                key,
                StyleHelpError.format_list(valid, "or"),
            )
        #
        key_prefix = f"{StyleHelpLayout.KEY_INDENT}{StyleHelpLayout.KEY_MARKER}"
        lines = [f'{route.keyword}["{key}"] -> {route.target}']
        for style, default in owners:
            lines.extend([self._heading(style), f"{key_prefix}{key}={default!r}"])
            lines.extend(self._differing_lines(route.differing_defaults(style, key)))
            description = _attribute_docs(style).get(key, "")
            lines.extend(
                f"{StyleHelpLayout.DETAIL_INDENT}{line}" if line else ""
                for line in description.splitlines()
            )
        return "\n".join(lines)

    def show(self, name: str | None, key: str | None) -> None:
        """Print the routes, one keyword's keys, or one key's full description."""
        if name is None and key is not None:
            raise StyleHelpError(StyleHelpError.KEY_WITHOUT_NAME, key, self._valid_names())
        if name is None:
            text = self.routes_text()
        elif key is None:
            text = self.keys_text(name)
        else:
            text = self.key_text(name, key)
        print(text)  # noqa: T201


def style_help(name: str | None = None, key: str | None = None) -> None:
    """Print the style keys each :class:`~.SpatialPlot` keyword accepts.

    With no argument, each keyword is printed with the layer or plot part it styles and the
    style classes that declare its keys. With ``name``, each key of the keyword is printed
    on one line with its default and the first sentence of its description, grouped by
    style class; a class that applies to one backend or geometry kind says so. With ``key``
    as well, the key's full description is printed.

    Args:
        name: The keyword or its element name, one of ``"images"`` or ``"imshow_kwargs"``,
            ``"labels"`` or ``"labels_kwargs"``, ``"shapes"`` or ``"shapes_kwargs"``,
            ``"points"`` or ``"points_kwargs"``, ``"figure"`` or ``"fig_kwargs"``,
            ``"legend"`` or ``"legend_kwargs"``, or ``"axes"``.
        key: One key of the keyword.

    Raises:
        StyleHelpError: If ``name`` is not a keyword or element name, if ``key`` is not a
            key of the keyword, or if ``key`` is given without ``name``.

    Examples:
        .. code-block:: python

            from sidus import plotting as pl

            pl.style_help("shapes")
            pl.style_help("shapes", "alpha")
    """
    StyleHelp().show(name, key)
