"""Color mapping and transformation utilities."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

import colorcet as cc
import dask.array as da
import matplotlib.colors as mcolors
import numpy as np
from matplotlib import colormaps
from matplotlib.typing import ColorType
from pandas import CategoricalDtype, DataFrame
from skimage import color as skicolor
from xarray import DataArray

from sidus.logging.exceptions import SidusTypeError, SidusValueError
from sidus.shared._constants import (
    DCONST,
    MIFDEFCONST,
    ColorCONST,
    ColorShapes,
    SpatialCONST,
)
from sidus.shared._constants.pkgconst import SpatialDataCONST
from sidus.shared._enums import PlotBackend
from sidus.shared._types import ColorInputType
from sidus.utils._images import ImageProperties


@dataclass(frozen=True)
class Color:
    """One color stored as normalized RGB and stable hex."""

    rgb: tuple[float, float, float] | None
    hex: str | None

    @classmethod
    def from_color_input(cls, color: ColorType | np.ndarray) -> Self:
        """Normalize one color into float RGB and hex representations."""
        if color is None or (isinstance(color, float) and np.isnan(color)):
            return cls(rgb=None, hex=None)

        if isinstance(color, str):
            rgb = mcolors.to_rgb(color)
            return cls(rgb=rgb, hex=mcolors.to_hex(rgb))
        #
        arr = np.asarray(color, dtype=float).ravel()
        #
        if arr.size not in (3, 4) or np.isnan(arr).any() or (arr < 0).any():
            msg = (
                f"'cmap' color is invalid, got {color=!r}. 'cmap' must be of "
                "size 3 or 4 and cannot contain NaN or negative values."
            )
            raise ValueError(msg)
        #
        arr = arr[:3] / 255.0 if (arr > 1).any() else arr[:3]
        #
        if (arr > 1).any():
            msg = (
                f"'cmap' color values must be in the range [0, 1] or [0, 255],"
                f" got {color=!r} with normalized values={arr!r}."
            )
            raise ValueError(msg)
        #
        rgb = tuple(float(c) for c in arr)
        #
        return cls(rgb=rgb, hex=mcolors.to_hex(rgb))

    @classmethod
    def to_tuples(cls, colors: Sequence[ColorType | np.ndarray]) -> tuple[Self, ...]:
        """Convert a sequence of colors into a tuple of Color objects."""
        return tuple(Color.from_color_input(color) for color in colors)

    @property
    def valid_rgb(self) -> tuple[float, float, float]:
        """Return valid RGB tuples, converting None to the NA_COLOR."""
        return ColorCONST.NA_COLOR if self.rgb is None else self.rgb


@dataclass(frozen=True)
class NormalizedColorMap:
    """Backend-independent normalized color map data."""

    colors: tuple[Color, ...]
    values: tuple[str | int | float, ...] | None = None

    @property
    def rgb(self) -> list[tuple[float, float, float]]:
        """Return a list of RGB tuples for all colors in the colormap."""
        return [color.valid_rgb for color in self.colors]

    @property
    def int_rgb(self) -> list[tuple[int, int, int]]:
        """Return a list of integer RGB tuples for all colors in the colormap."""
        return [tuple(round(c * 255) for c in color.valid_rgb) for color in self.colors]

    @property
    def hex(self) -> list[str | None]:
        """Return a list of hex strings for all colors in the colormap or `None`."""
        return [color.hex for color in self.colors]

    @property
    def wrapped_int_rgb(
        self,
    ) -> list[tuple[int, int, int]] | dict[str | int | float, tuple[int, int, int]]:
        """Return the integer RGB values, wrapped as a dictionary if values are provided."""
        return (
            self.int_rgb
            if self.values is None
            else dict(zip(self.values, self.int_rgb, strict=True))
        )


def _resolve_colormap(cmap: str | mcolors.Colormap) -> mcolors.Colormap:
    """Resolve a colormap name through the matplotlib registry, then colorcet's.

    A :class:`~matplotlib.colors.Colormap` is returned as given, and an unknown name raises
    :class:`~.SidusValueError`.
    """
    if isinstance(cmap, mcolors.Colormap):
        return cmap
    if cmap in colormaps:
        return colormaps[cmap]
    if cmap in cc.cm:
        return cc.cm[cmap]
    msg = "Unknown colormap=%r"
    raise SidusValueError(msg, cmap)


class ColorSelector:
    """Select distinct colors from a Matplotlib colormap."""

    def __init__(
        self, min_distance: float = 22, relaxation_step: float = 2, max_iter: int | None = None
    ) -> None:
        self.min_distance = float(min_distance)
        self.relaxation_step = float(relaxation_step)
        self.max_iter = max_iter

    @staticmethod
    def _unique_hex(
        colors: list[ColorType | np.ndarray] | None,
    ) -> list[str]:
        """Convert colors to unique lowercase hex strings, in their given order."""
        if len(colors) == 0:
            return []
        return list(dict.fromkeys(mcolors.to_hex(c).lower() for c in colors))

    @staticmethod
    def _colors_to_lab(
        colors: list[ColorType | np.ndarray] | None,
    ) -> np.ndarray:
        """Convert colors to LAB color space."""
        if len(colors) == 0:
            return np.empty((0, 3), dtype=float)

        rgb = np.asarray([mcolors.to_rgb(c) for c in colors], dtype=float)
        return skicolor.rgb2lab(rgb[:, None, :])[:, 0, :]

    def _valid_cmap_hex_colors(
        self,
        fallback_cmap: str | mcolors.Colormap,
        base_colors: list[ColorType | np.ndarray] | None = None,
    ) -> list[str]:
        """Return ``fallback_cmap``'s hex colors in colormap order, less ``base_colors``.

        The colormap is read by index, so listed and segmented colormaps both yield
        their ``N`` entries. Keeping the colormap's own order, rather than a hash
        order, makes a selection reproducible across processes.
        """
        if not isinstance(fallback_cmap, (str, mcolors.Colormap)):
            argname = "fallback_cmap"
            expected = "string or Matplotlib Colormap"
            raise SidusTypeError(argname, expected, fallback_cmap)
        #
        cmap = _resolve_colormap(fallback_cmap)
        excluded = set(self._unique_hex(base_colors or []))
        #
        return [
            color
            for color in self._unique_hex(list(cmap(np.arange(cmap.N))))
            if color not in excluded
        ]

    def select_distinct_colors(
        self,
        n_colors: int = 3,
        cmap: Sequence[ColorType | np.ndarray] | str | None = None,
        fallback_cmap: str | mcolors.Colormap = ColorCONST.DEFAULT_FALLBACK_CMAP,
    ) -> list[str]:
        """Select distinct hex colors from a colormap.

        Candidates are visited in ``fallback_cmap`` order, so the same inputs select
        the same colors in every process.
        """
        selected = [] if cmap is None else list(cmap)
        selected_lab = self._colors_to_lab(selected)
        candidate_colors = self._valid_cmap_hex_colors(fallback_cmap, selected)
        #
        if not selected:
            return candidate_colors[:n_colors]
        #
        candidate_lab = self._colors_to_lab(candidate_colors)
        #
        min_distance = self.min_distance
        #
        for _ in range(self.max_iter or len(candidate_colors)):
            #
            for color, color_lab in zip(candidate_colors, candidate_lab, strict=True):
                if len(selected) >= n_colors:
                    return selected[:n_colors]
                #
                distance = float(np.linalg.norm(selected_lab - color_lab, axis=1).min())
                if distance >= min_distance:
                    selected.append(color)
                    selected_lab = np.vstack([selected_lab, color_lab])
                #
            min_distance -= self.relaxation_step
        #
        return selected[:n_colors]


class ColorMapNormalizer:
    """Normalize color map inputs and export backend-specific formats.

    This class handles various input formats for color maps, normalizes them into a consistent
    internal representation, then exports them into formats for plotting backends,
    including GeoPandas, Datashader, and Bokeh.

    Without a `cmap`, the default is "tab10" when `categories` are given and "viridis" when
    only a `column_name` is given. Without either, the default is a random colormap.

    For continuous data, string and :class:`matplotlib.colors.Colormap` instances are
    preserved. For categorical data, the number of colors is determined by the number
    of unique categories.

    A `cmap` passed as list, mapping or DataFrame will be treated as categorical to preserve
    inputs.

    For `geoPandas`, colormaps are returned as :class:`matplotlib.colors.Colormap` instances.
    For `datashader`, continuous colormaps are returned as :class:`matplotlib.colors.Colormap`
    instances, while categorical colormaps are returned as dicts mapping values to RGB tuples
    or as lists of RGB tuples if no values are provided. For `bokeh`, all colormaps are
    returned as lists of hex color strings.

    A color matrix for image mixing can be exported as an (n_colors, 3) RGB array of floats in
    the range [0, 1].

    Args:
        cmap: Input colormap, which can be a matplotlib or colorcet colormap name, Matplotlib
            Colormap, list of colors, mapping of values to colors, or a DataFrame with 'color'
            and value columns.
        categories: Sequence of all possible categories, even if not present in the data.
            Should be `None` to request a continuous colormap.
        present_cats: Sequence of categories that are present in the data. Each one must
            resolve to a color. If `None`, all `categories` are assumed to be present.
            Should also be `None` to request a continuous colormap.
        column_name: Name of the column corresponding to the values in the colormap. If
            `None`, the colormap is a random continuous colormap. To select a default colormap
            or to use a DataFrame as a colormap, a `column_name` must be provided.
    """

    COLOR_KEY = "color"
    MATPLOTLIB_COLORS_ATTR = "colors"

    def __init__(
        self,
        cmap: ColorInputType | None,
        categories: Sequence[str | int | float] | None = None,
        present_cats: Sequence[str | int | float] | None = None,
        column_name: str | None = None,
    ) -> None:
        #
        self._categories = None if categories is None else tuple(categories)
        self._present_cats = self._categories if present_cats is None else tuple(present_cats)
        if present_cats is not None and self._categories is None:
            msg = "Present categories are provided but no overall categories are specified."
            raise ValueError(msg)
        self._column_name = None if column_name is None else str(column_name).lower()
        #
        self.cmap = self._default_cmap() if cmap is None else cmap

    def _default_cmap(self) -> str:
        """Return a default colormap based on the presence of categories and column name."""
        if self._present_cats is not None:
            return ColorCONST.DEFAULT_CATEGORICAL
        return (
            np.random.default_rng(0).random((100, 3)).tolist()
            if self._column_name is None
            else ColorCONST.DEFAULT_CONTINUOUS
        )

    def _dataframe_to_mapping(self, cmap: DataFrame) -> Mapping[str, ColorType | np.ndarray]:
        """Convert a DataFrame with 'color' and value columns into a mapping.

        Requires a 'color' column and a column specified by `column_name` to extract category
        names. The mapping is sorted by the value column.
        """
        df = cmap.copy()
        df.columns = df.columns.str.lower()
        #
        if (
            self.COLOR_KEY not in df
            or self._column_name is None
            or self._column_name not in df.columns
        ):
            msg = (
                "A DataFrame `cmap` requires both a 'color' column and a column specified by "
                f"`column_name`. Got column_name={self._column_name!r} and DataFrame with "
                f"columns={df.columns.tolist()!r}."
            )
            raise ValueError(msg)
        #
        df = df.sort_values(by=self._column_name)
        #
        return dict(zip(df[self._column_name], df[self.COLOR_KEY], strict=True))

    def _mapping_to_colormap(
        self, cmap: Mapping[str | int | float, ColorType | np.ndarray]
    ) -> NormalizedColorMap:
        """Convert a mapping of `values` to colors into a NormalizedColorMap.

        Requires that every present category is a key in the mapping. A category that is not
        in the mapping set set to `None`. The mapping is ordered by the input categories or by
        its own sorted keys.
        """
        missing = set(self._present_cats or ()) - set(cmap.keys())
        #
        if missing:
            msg = (
                f"Mapping 'cmap' is {missing=!r}. A color must be provided for all 'values' "
                "or the 'cmap' will not align properly when rendered. Check 'cmap' for "
                "missing 'values' or typos or filter out unused 'values'. "
                f"Provided keys={list(cmap)!r} with categories={self._categories!r}."
            )
            #
            raise ValueError(msg)
        #
        keys = tuple(sorted(cmap.keys()) if self._categories is None else self._categories)
        return NormalizedColorMap(
            colors=Color.to_tuples([cmap.get(key) for key in keys]), values=keys
        )

    def _sequence_to_colormap(
        self, cmap: list[ColorType | np.ndarray] | np.ndarray
    ) -> NormalizedColorMap:
        """Convert a sequence of colors into a NormalizedColorMap.

        Requires at least one color per present category. Colors are aligned by position
        in one of two modes, chosen by the length of the sequence:

        - Declared mode, when every present category sits within the first ``len(cmap)``
          declared categories: declared category k takes color k and extra colors are
          dropped.
        - Present mode, otherwise: the k-th present category, in declared order, takes
          color k and absent categories take no color.

        Adding or removing colors can switch the mode and recolor a category.
        """
        if self._categories is None:
            return NormalizedColorMap(colors=Color.to_tuples(cmap))
        #
        if len(cmap) < len(self._present_cats):
            msg = (
                f"Input {cmap=!r} does not have enough colors. The 'cmap' has "
                f"{len(cmap)=!r} but n_colors={len(self._present_cats)!r} required."
            )
            raise ValueError(msg)
        # Mode 1: colour k -> declared category k.
        colors = [cmap[i] if i < len(cmap) else None for i in range(len(self._categories))]
        declared = {c: i for i, c in enumerate(self._categories)}
        if not all(declared.get(c, len(cmap)) < len(cmap) for c in self._present_cats):
            # Mode 2: colour k -> k-th present category, in declared order.
            present = [c for c in self._categories if c in self._present_cats]
            lookup = dict(zip(present, cmap, strict=False))
            colors = [lookup.get(c) for c in self._categories]
        return NormalizedColorMap(colors=Color.to_tuples(colors), values=self._categories)

    def _colormap_to_colormap(self, cmap: mcolors.Colormap) -> NormalizedColorMap:
        """Convert a Matplotlib Colormap into a NormalizedColorMap.

        Categories passed are mapped by their order and repeated over the colormap.
        If no categories are provided, the colormap is sampled evenly across its range.
        """
        n_colors = cmap.N if self._categories is None else len(self._categories)
        #
        if hasattr(cmap, self.MATPLOTLIB_COLORS_ATTR) and self._categories is not None:
            return NormalizedColorMap(
                colors=Color.to_tuples(cmap(np.arange(n_colors) % cmap.N)[:, :3]),
                values=self._categories,
            )
        return NormalizedColorMap(
            colors=Color.to_tuples(cmap(np.linspace(0, 1, n_colors))[:, :3]),
            values=self._categories,
        )

    def _continuous_colormap(self) -> mcolors.Colormap | None:
        """Return the original continuous colormap when it can be preserved."""
        if self._present_cats is not None:
            return None
        if isinstance(self.cmap, str):
            return _resolve_colormap(self.cmap)
        if isinstance(self.cmap, mcolors.Colormap):
            return self.cmap
        return None

    def _color_rgbs(self) -> list[tuple[float, float, float]]:
        """Return normalized RGB colors from the resolved color map."""
        return [color.valid_rgb for color in self.to_normalized().colors]

    def to_geopandas(self) -> mcolors.Colormap:
        """Export a Matplotlib colormap for GeoPandas."""
        return self._continuous_colormap() or mcolors.ListedColormap(self.to_normalized().rgb)

    def to_datashader(
        self,
    ) -> (
        Mapping[str | int | float, tuple[int, int, int]]
        | list[tuple[int, int, int]]
        | mcolors.Colormap
    ):
        """Export a color map for Datashader."""
        return self._continuous_colormap() or self.to_normalized().wrapped_int_rgb

    def to_bokeh(self) -> list[str | None]:
        """Export a bokeh-compatible list of hex colors."""
        return self.to_normalized().hex

    def to_normalized(self) -> NormalizedColorMap:
        """Export the backend-independent normalized color map."""
        #
        cmap = self.cmap
        #
        if isinstance(cmap, DataFrame):
            cmap = self._dataframe_to_mapping(cmap)
        #
        if isinstance(cmap, Mapping):
            return self._mapping_to_colormap(cmap)
        #
        if isinstance(cmap, str):
            cmap = _resolve_colormap(cmap)
        #
        if isinstance(cmap, mcolors.Colormap):
            return self._colormap_to_colormap(cmap)
        #
        return self._sequence_to_colormap(list(cmap))

    def to_image_matrix(self) -> np.ndarray:
        """Export an ``(n_colors, 3)`` float RGB matrix for image mixing."""
        return np.asarray(self._color_rgbs(), dtype=float)


class DataFrameColorMapNormalizer:
    """Compatibility facade for spatial colormap handling."""

    def __init__(
        self,
        data_df: DataFrame,
        column_name: str | None = None,
        cmap: ColorInputType | None = None,
        plotting_backend: str | PlotBackend = PlotBackend.GEOPANDAS,
        present_cats: Sequence[str | int | float] | None = None,
    ) -> None:
        self.cmap = cmap
        self._present_cats = present_cats
        self._column_name = column_name
        self._data_df = data_df
        self._plotting_backend = plotting_backend

    def _categories_from_column(self) -> list[str | int | float] | None:
        """All categories present in the column's cat.categories."""
        return (
            self._data_df[self._column_name].cat.categories.to_list()
            if self._column_name is not None
            and isinstance(self._data_df[self._column_name].dtype, CategoricalDtype)
            else self._present_cats
        )

    def validate_cmap(self) -> str | list | mcolors.Colormap | dict[str, Any]:
        """Validate and export the colormap for the configured backend."""
        if (
            self._column_name is None
            and self._present_cats is None
            and isinstance(self.cmap, Mapping)
        ):
            msg = (
                f"Invalid colormap configuration. column={self._column_name!r} and "
                f"values={self._present_cats!r} with cmap={self.cmap!r} of type "
                f"{type(self.cmap).__name__}. A `column` should be provided to extract "
                "`values` for the colormap; the `values` themselves may also be provided for "
                "mapping colormaps."
            )
            raise ValueError(msg)
        #
        normalizer = ColorMapNormalizer(
            self.cmap,
            categories=self._categories_from_column(),
            present_cats=self._present_cats,
            column_name=self._column_name,
        )
        #
        backend = PlotBackend(self._plotting_backend)
        return getattr(normalizer, backend.alias)()


def validate_dataframe_cmap(
    data_df: DataFrame,
    column_name: str | None = None,
    cmap: ColorInputType | None = None,
    plotting_backend: str | PlotBackend = PlotBackend.GEOPANDAS,
    present_cats: Sequence[str | int | float] | None = None,
) -> str | list | mcolors.Colormap | dict[str, Any]:
    """Validate and prepare a colormap for spatial plotting."""
    return DataFrameColorMapNormalizer(
        data_df=data_df,
        column_name=column_name,
        cmap=cmap,
        plotting_backend=plotting_backend,
        present_cats=present_cats,
    ).validate_cmap()


class ImageColorMapNormalizer:
    """Normalize color map inputs for spatial image rendering."""

    def __init__(
        self,
        cmap: ColorInputType | None,
        channels: tuple[str | int | float, ...],
        layer_column_name: str = DCONST.LAYER,
        fallback_cmap: str | mcolors.Colormap | None = ColorCONST.DEFAULT_FALLBACK_CMAP,
    ) -> None:
        self.channels = channels
        self.layer_column_name = layer_column_name
        self.fallback_cmap = fallback_cmap
        #
        self.cmap = self._handle_default_cmap() if cmap is None else cmap

    @property
    def n_channels(self) -> int:
        """Return the number of channels based on the provided values."""
        return len(self.channels)

    def _handle_default_cmap(self) -> ColorInputType:
        """Handle the default colormap based on the number of channels.

        .. note::

            A string color map draws from an 8 key pallet while an integer colormap
            draws from a 9 key pallet. This may change in the future for consistency.
        """
        if self.n_channels in MIFDEFCONST.MIXING_MATRIX:
            return list(MIFDEFCONST.MIXING_MATRIX[self.n_channels].values())
        # check if 'values' are integers / string integers or proper string labels.
        is_int_values = all(
            isinstance(v, int) or (isinstance(v, str) and v.isdigit()) for v in self.channels
        )
        #
        max_color = ColorShapes.MAX_DEFAULT_COLORS.value
        key = max_color if is_int_values else max_color - 1
        cmap = list(MIFDEFCONST.MIXING_MATRIX[key].values())
        #
        if len(cmap) < self.n_channels and self.fallback_cmap is not None:
            return ColorSelector().select_distinct_colors(
                self.n_channels, cmap=cmap, fallback_cmap=self.fallback_cmap
            )
        return cmap[: self.n_channels]

    def validate_cmap(self) -> np.ndarray:
        """Validate and return the color matrix for image mixing."""
        return ColorMapNormalizer(
            self.cmap, categories=self.channels, column_name=self.layer_column_name
        ).to_image_matrix()


def validate_image_cmap(
    cmap: ColorInputType | None,
    channels: tuple[str | int | float, ...],
    layer_column_name: str = DCONST.LAYER,
    fallback_cmap: str | mcolors.Colormap | None = ColorCONST.DEFAULT_FALLBACK_CMAP,
) -> np.ndarray:
    """Validate and return an image color mixing matrix."""
    return ImageColorMapNormalizer(
        cmap,
        channels=channels,
        layer_column_name=layer_column_name,
        fallback_cmap=fallback_cmap,
    ).validate_cmap()


class LabelsColorMapNormalizer:
    """Normalize a label image's ``cmap`` or ``color`` into a color table indexed by id.

    A colormap name, :class:`~matplotlib.colors.Colormap`, list of colors, or ``color`` is a
    cyclic table that id ``i`` reads at entry ``(i - 1) % n``; a mapping from integer label
    id to color draws only its keys, which are the table's ``values``, and ``None`` is
    glasbey. ``color`` wins over ``cmap``, a color's own alpha is dropped, the table holds
    at least one color, and the unlabeled id ``0`` is never drawn.
    """

    ARGNAME = "cmap"
    CMAP_FORMS = (str, mcolors.Colormap, Mapping, Sequence, np.ndarray)
    EXPECTED_CMAP = "a colormap name, Colormap, list of colors, or mapping from label id"
    EXPECTED_KEY = "an integer label id as each mapping key"
    UNLABELED_KEY = "Id 0 is unlabeled and never drawn; a 'cmap' mapping cannot name it."
    EMPTY_CMAP = "'cmap' %r holds no colors, so no label id could be drawn."

    def __init__(self, cmap: ColorInputType | None, color: ColorType | None = None) -> None:
        self.cmap = ColorCONST.DEFAULT_LABELS_CMAP if cmap is None else cmap
        self.color = color

    def _validate_mapping_keys(self) -> None:
        """Raise unless every mapping key is an integer id other than the unlabeled ``0``."""
        for key in self.cmap:
            if isinstance(key, bool) or not isinstance(key, int | np.integer):
                raise SidusTypeError(self.ARGNAME, self.EXPECTED_KEY, key)
            if key == 0:
                raise SidusValueError(self.UNLABELED_KEY)

    def validate_cmap(self) -> NormalizedColorMap:
        """Validate and return the color table."""
        if self.color is not None:
            return ColorMapNormalizer([self.color]).to_normalized()
        if not isinstance(self.cmap, self.CMAP_FORMS):
            raise SidusTypeError(self.ARGNAME, self.EXPECTED_CMAP, self.cmap)
        if isinstance(self.cmap, Mapping):
            self._validate_mapping_keys()
        colormap = ColorMapNormalizer(self.cmap).to_normalized()
        if not colormap.colors:
            raise SidusValueError(self.EMPTY_CMAP, self.cmap)
        return colormap


def validate_labels_cmap(
    cmap: ColorInputType | None, color: ColorType | None = None
) -> NormalizedColorMap:
    """Validate a label image's ``cmap`` or ``color`` and return its color table.

    The forms and the index rule are those :class:`~.LabelsColorMapNormalizer` states.
    """
    return LabelsColorMapNormalizer(cmap, color=color).validate_cmap()


def _reshape_param_to_ndim(
    value: np.ndarray | da.Array,
    ndim: int,
    channel_axis: int,
) -> np.ndarray | da.Array:
    """Reshape param to be broadcastable with the input data.

    Args:
        value: The parameter value to reshape.
        ndim: Number of dimensions of the input data.
        channel_axis: Axis corresponding to channels.

    Returns:
        Reshaped parameter value that can be broadcasted with the input data.
    """
    array_module = da if isinstance(value, da.Array) else np
    value = array_module.asarray(value)

    if value.ndim == 0:
        return value

    channel_axis = channel_axis % ndim

    shape = [1] * ndim
    shape[channel_axis] = value.size

    return value.reshape(shape)


class MultiChannelAsinhNorm(mcolors.Normalize):
    """Multichannel version of matplotlib.colors.AsinhNorm.

    Designed for arrays shaped (..., c), for example (y, x, c).

    Values are first normalized linearly, per channel, into ``[0, 1]``::

        y = (x - vmin) / (vmax - vmin)

    then the asinh transform is applied to the normalized values::

        f(y) = arcsinh(y * linear_width) / arcsinh(linear_width)

    Args:
        linear_width: Effective width of the linear region around zero.
        vmin: Lower limit, either one scalar shared by every channel or one value per
            channel. If None, limits are estimated independently for each channel.
        vmax: Upper limit, either one scalar shared by every channel or one value per
            channel. If None, limits are estimated independently for each channel.
        channel_axis: Axis corresponding to channels.
        clip: If True, values below vmin map to 0 and values above vmax map to 1.

    .. note::

        The transformation is different than the matplotlib implementation. In their
        implementation, the transformation is applied first (before normalization) and the
        transformation is applied as arcsinh(x / linear_width). This implementation normalizes
        the transformation by the arcsinh of the linear width, which ensures that the output
        is in the range [0, 1] for all input values.
    """

    def __init__(
        self,
        linear_width: float = 1.0,
        vmin: float | Sequence[float] | np.ndarray | da.Array | None = None,
        vmax: float | Sequence[float] | np.ndarray | da.Array | None = None,
        *,
        channel_axis: int = -1,
        clip: bool = False,
    ) -> None:
        if linear_width <= 0:
            msg = f"'linear_width' must be positive, got {linear_width=!r}."
            raise ValueError(msg)

        # Normalize coerces limits to scalars, so this norm stores them itself.
        super().__init__(vmin=None, vmax=None, clip=clip)
        self._vmin = vmin
        self._vmax = vmax

        self.linear_width = float(linear_width)
        self.channel_axis = int(channel_axis)

    @property
    def vmin(self) -> float | Sequence[float] | np.ndarray | da.Array | None:
        """Lower limit, either one scalar or one value per channel."""
        return self._vmin

    @vmin.setter
    def vmin(self, value: float | Sequence[float] | np.ndarray | da.Array | None) -> None:
        # Normalize compares before notifying, which is ambiguous for per-channel limits.
        self._vmin = value
        self._changed()

    @property
    def vmax(self) -> float | Sequence[float] | np.ndarray | da.Array | None:
        """Upper limit, either one scalar or one value per channel."""
        return self._vmax

    @vmax.setter
    def vmax(self, value: float | Sequence[float] | np.ndarray | da.Array | None) -> None:
        self._vmax = value
        self._changed()

    def _transform(self, x: np.ndarray | da.Array) -> np.ndarray | da.Array:
        arcsinh = da.arcsinh if isinstance(x, da.Array) else np.arcsinh
        return arcsinh(x * self.linear_width) / arcsinh(self.linear_width)

    def _inverse_transform(self, y: np.ndarray | da.Array) -> np.ndarray | da.Array:
        sinh = da.sinh if isinstance(y, da.Array) else np.sinh
        arcsinh = da.arcsinh if isinstance(y, da.Array) else np.arcsinh
        return sinh(y * arcsinh(self.linear_width)) / self.linear_width

    def _reshape_param(self, value: np.ndarray | da.Array, ndim: int) -> np.ndarray | da.Array:
        """Reshape param to be broadcastable with the input data."""
        return _reshape_param_to_ndim(value, ndim, self.channel_axis)

    def _normalize_data(
        self, data: np.ndarray | da.Array, *, clip: bool, mod: Any
    ) -> np.ndarray | da.Array:
        """Normalize array data after Matplotlib input processing."""
        self.autoscale_None(data)

        vmin = self._reshape_param(self.vmin, data.ndim)
        vmax = self._reshape_param(self.vmax, data.ndim)

        if clip:
            data = mod.clip(data, vmin, vmax)

        denom = vmax - vmin

        # Match Normalize-like behavior: if vmin == vmax, map to zero.
        if mod is da:
            return da.where(denom != 0, (data - vmin) / denom, 0).astype(np.float32)

        out = np.zeros_like(data, dtype=np.float32)
        np.divide(data - vmin, denom, out=out, where=denom != 0)
        return out

    def autoscale_None(self, A: np.ndarray | da.Array) -> None:
        """Set missing vmin/vmax independently per channel."""
        if isinstance(A, da.Array):
            a = A
            nanmin = da.nanmin
            nanmax = da.nanmax
        else:
            a = np.asanyarray(A)
            nanmin = np.nanmin
            nanmax = np.nanmax

        if a.ndim == 0:
            if self.vmin is None:
                self._vmin = nanmin(a)
            if self.vmax is None:
                self._vmax = nanmax(a)
            return

        channel_axis = self.channel_axis % a.ndim
        reduce_axes = tuple(ax for ax in range(a.ndim) if ax != channel_axis)

        if self.vmin is None:
            self._vmin = nanmin(a, axis=reduce_axes)
        if self.vmax is None:
            self._vmax = nanmax(a, axis=reduce_axes)

    def __call__(
        self, value: np.ndarray | da.Array, clip: bool | None = None
    ) -> np.ndarray | da.Array:
        if clip is None:
            clip = self.clip
        #
        if isinstance(value, da.Array):
            data = value.astype(np.float32)
            return self._transform(self._normalize_data(data, clip=clip, mod=da))
        #
        if self.vmin is not None and isinstance(self.vmin, da.Array):
            self._vmin = self.vmin.compute()
        if self.vmax is not None and isinstance(self.vmax, da.Array):
            self._vmax = self.vmax.compute()
        #
        result, is_scalar = self.process_value(value)
        data = result.data.astype(np.float32, copy=False)
        #
        out = self._normalize_data(data, clip=clip, mod=np)
        out = np.ma.array(out, mask=result.mask, copy=False)
        #
        return self._transform(out[0] if is_scalar else out)

    def inverse(self, value: np.ndarray | da.Array) -> np.ndarray | da.Array:
        if not self.scaled():
            msg = "Not invertible until vmin and vmax are set."
            raise ValueError(msg)

        array_module = da if isinstance(value, da.Array) else np
        value = array_module.asarray(value).astype(np.float32)
        inverted = self._inverse_transform(value)

        vmin = self._reshape_param(self.vmin, value.ndim)
        vmax = self._reshape_param(self.vmax, value.ndim)

        return vmin + inverted * (vmax - vmin)


class ColorTransform:
    """Apply color transformations to spatial image data."""

    def __init__(
        self,
        image: DataArray | None = None,
        cmap: ColorInputType | None = None,
        ctransform: str = ColorCONST.ASINH,
        gamma: float | Sequence = ColorCONST.GAMMA,
        **ctransform_kwargs,
    ) -> None:
        self.image = image
        self.cmap = cmap
        self.ctransform = ctransform
        self.gamma = np.asarray(gamma, dtype=float)
        self.ctransform_kwargs = self._parse_args(ctransform, ctransform_kwargs)

    def _parse_args(
        self, ctransform: str, ctransform_kwargs: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        #
        ctransform_kwargs = dict(ctransform_kwargs or {})
        #
        if ctransform == ColorCONST.ASINH:
            ctransform_kwargs = dict(ctransform_kwargs)
            # handle old args
            contrast = ctransform_kwargs.pop(ColorCONST.CONTRAST, None)
            ctransform_kwargs.pop(ColorCONST.EPSILON, None)
            ctransform_kwargs.setdefault(
                ColorCONST.LINEAR_WIDTH, 1 if contrast is None else 1 / float(contrast)
            )
        #
        return ctransform_kwargs

    @staticmethod
    def _data_from_scaled_vector(rgb_vec: np.ndarray | da.Array) -> np.ndarray | da.Array:
        """Return array data from a scaled color vector."""
        return rgb_vec.data if isinstance(rgb_vec, DataArray | np.ma.MaskedArray) else rgb_vec

    def _apply_multi_channel_scaling(self) -> np.ndarray | da.Array:
        #
        colvector = self.image.stack(spatial=[SpatialCONST.Y, SpatialCONST.X]).transpose(
            SpatialDataCONST.SPATIAL, SpatialCONST.C
        )
        #
        if self.ctransform == ColorCONST.ASINH:
            norm = MultiChannelAsinhNorm(channel_axis=-1, **self.ctransform_kwargs)
            return norm(colvector.data)
        if self.ctransform == ColorCONST.LINEAR:
            return colvector.compute()
        #
        msg = (
            f"Unsupported ctransform={self.ctransform!r}. Supported "
            "transforms are 'asinh' and 'linear'."
        )
        raise ValueError(msg)

    def _color_transform(self, scaled_vector: np.ndarray | da.Array) -> np.ndarray | da.Array:
        """Apply the color transformation to the image data."""
        scaled_data = self._data_from_scaled_vector(scaled_vector)
        gamma = _reshape_param_to_ndim(self.gamma, scaled_vector.ndim, -1)
        scaled_data = da.where(scaled_data != 0, da.power(scaled_data, gamma), 0).astype(
            np.float32
        )
        rgb_vec = da.dot(scaled_data, self.cmap)
        rgb_vec = da.clip(rgb_vec, 0, 1).astype(np.float32)
        shape = [self.image.sizes[d] for d in self.image.dims if d != SpatialCONST.C]
        return rgb_vec.reshape((*shape, 3))

    def get_display_image(self) -> np.ndarray | da.Array:
        """Get the display image."""
        if self.image.ndim == ColorShapes.GREY_SCALE_NDIMS.value:
            return self.image
        #
        channels = ImageProperties.from_spatial_image(self.image).channels
        #
        if channels is None:
            msg = (
                "Image must have a 'c' dimension with channel coordinates or "
                f"be 2D. Got image with dims={self.image.dims}"
            )
            raise ValueError(msg)
        if channels == ColorCONST.RGB:
            return self.image.transpose(SpatialCONST.Y, SpatialCONST.X, SpatialCONST.C)
        #
        scaled_vector = self._apply_multi_channel_scaling()
        #
        channels = ImageProperties.from_spatial_image(self.image).channels
        self.cmap = validate_image_cmap(self.cmap, channels=channels)
        #
        return self._color_transform(scaled_vector)


class LabelsColorTransform:
    """Color a label image by instance id as a float32 ``(y, x, 4)`` RGBA display array.

    Each id takes its entry of the color table :class:`~.LabelsColorMapNormalizer` builds
    from ``cmap`` and ``color``, at opacity ``alpha``. Unlabeled (id ``0``) and unmapped
    pixels are transparent black.
    """

    def __init__(
        self,
        labels: DataArray,
        cmap: ColorInputType | None,
        color: ColorType | None,
        alpha: float,
    ) -> None:
        self.labels = labels
        self.cmap = cmap
        self.color = color
        self.alpha = alpha

    @staticmethod
    def _color_block(
        ids: np.ndarray, table: np.ndarray, keys: np.ndarray | None
    ) -> np.ndarray:
        """Return each id's RGBA row of ``table``, whose row 0 is transparent.

        Ids cycle over the other rows; with ``keys``, an id equal to the key at sorted position
        ``k`` takes row ``k + 1`` and any other id row 0.
        """
        if keys is None:
            n = len(table) - 1
            # a dtype holding both the ids and the divisor keeps (id - 1) % n exact
            ids = ids.astype(np.result_type(ids.dtype, np.min_scalar_type(n)), copy=False)
            rows = np.where(ids == 0, 0, (ids - 1) % n + 1)
        else:
            position = np.searchsorted(keys, ids)
            found = keys[np.minimum(position, keys.size - 1)] == ids
            rows = np.where(found, position + 1, 0)
        return table[rows]

    def _rgba_table(self, colormap: NormalizedColorMap) -> np.ndarray:
        """Return the float32 RGBA table: a transparent row 0, then each color at ``alpha``."""
        table = np.zeros((len(colormap.colors) + 1, ColorShapes.RGBA), dtype=np.float32)
        table[1:, :3] = colormap.rgb
        table[1:, 3] = self.alpha
        return table

    def get_display_image(self) -> da.Array:
        """Return the RGBA display array, computed block by block when it is read."""
        colormap = validate_labels_cmap(self.cmap, color=self.color)
        keys = None if colormap.values is None else np.asarray(colormap.values)
        #
        ids = da.asarray(self.labels.data)
        return da.map_blocks(
            self._color_block,
            ids,
            table=self._rgba_table(colormap),
            keys=keys,
            new_axis=ids.ndim,
            chunks=(*ids.chunks, (ColorShapes.RGBA,)),
            meta=np.empty((0, 0, 0), dtype=np.float32),
        )
