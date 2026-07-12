"""Color mapping and transformation utilities."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Any, Self

import colorcet as cc
import dask.array as da
import matplotlib.colors as mcolors
import numpy as np
from dask.base import is_dask_collection
from matplotlib import colormaps
from matplotlib.pyplot import get_cmap
from matplotlib.typing import ColorType
from pandas import CategoricalDtype, DataFrame
from skimage import color as skicolor
from xarray import DataArray

from sidus.shared._constants import DCONST, MIFDEFCONST
from sidus.shared.utils.image_utils import ImageProperties


@dataclass(frozen=True)
class Color:
    """One color stored as normalized RGB and stable hex."""

    rgb: tuple[float, float, float]
    hex: str

    @classmethod
    def from_color_input(cls, color: ColorType | np.ndarray) -> Self:
        """Normalize one color into float RGB and hex representations."""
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


def _normalize_to_colors(
    colors: Sequence[ColorType | np.ndarray],
) -> tuple[Color]:
    """Normalize a sequence of colors into a tuple of Color objects."""
    return tuple(Color.from_color_input(color) for color in colors)


@dataclass(frozen=True)
class NormalizedColorMap:
    """Backend-independent normalized color map data."""

    colors: tuple[Color]
    values: tuple[str | int | float | None, ...] | None = None
    source: (
        str
        | Sequence[ColorType | np.ndarray]
        | np.ndarray
        | DataFrame
        | Mapping[str | int | float, ColorType | np.ndarray]
        | mcolors.Colormap
        | None
    ) = None
    is_mapping: bool = False


class PlotBackend(StrEnum):
    """Supported color export targets."""

    GEOPANDAS = "geopandas"
    DATASHADER = "datashader"
    BOKEH = "bokeh"
    IMAGE = "image"


DEFAULT_FALLBACK_CMAP = "cet_glasbey_dark"
DEFAULT_CATEGORICAL: str = "tab10"
DEFAULT_CONTINUOUS: str = "viridis"


class ColorShapes(Enum):
    """Color shapes for plotting."""

    RGB = 3
    MAX_DEFAULT_COLORS = 9
    EMPTY = 0
    GREY_SCALE_NDIMS = 2


class ColorSelector:
    """Select distinct colors from a Matplotlib colormap."""

    def __init__(self, min_distance=22, relaxation_step=2, max_iter=None):
        self.min_distance = float(min_distance)
        self.relaxation_step = float(relaxation_step)
        self.max_iter = max_iter

    @staticmethod
    def _unique_hex(
        colors: Sequence[ColorType | np.ndarray] | None,
    ) -> list[str]:
        """Convert colors to ordered unique hex strings."""
        if len(colors) == 0:
            return set()
        return {mcolors.to_hex(c).lower() for c in colors}

    @staticmethod
    def _colors_to_lab(
        colors: Sequence[ColorType | np.ndarray] | None,
    ) -> np.ndarray:
        """Convert colors to LAB color space."""
        if len(colors) == 0:
            return np.empty((0, 3), dtype=float)

        rgb = np.asarray([mcolors.to_rgb(c) for c in colors], dtype=float)
        return skicolor.rgb2lab(rgb[:, None, :])[:, 0, :]

    def _valid_cmap_hex_colors(
        self,
        fallback_cmap: str | None = None,
        base_colors: Sequence[ColorType | np.ndarray] | None = None,
    ) -> list[str]:
        """Return hex colors from ``cmap``, excluding defaults."""
        fallback_cmap = [] if fallback_cmap is None else fallback_cmap
        #
        if not isinstance(fallback_cmap, (str, mcolors.Colormap)):
            msg = (
                "colormap must be a string or Matplotlib Colormap, got "
                f"{type(fallback_cmap).__name__!r}"
            )
            raise TypeError(msg)
        #
        if isinstance(fallback_cmap, mcolors.Colormap):
            fallback_cmap = fallback_cmap.name
        #
        if (
            fallback_cmap not in list(colormaps)
            and fallback_cmap not in cc.palette
        ):
            msg = f"Unknown colormap={fallback_cmap!r}"
            raise ValueError(msg)
        #
        cmap = self._unique_hex(get_cmap(fallback_cmap).colors)
        #
        return cmap - set(base_colors or [])

    def select_distinct_colors(
        self,
        n_colors: int | None = 3,
        cmap: list[ColorType | np.ndarray] | str | None = None,
        fallback_cmap: str | None = DEFAULT_FALLBACK_CMAP,
    ) -> list[str]:
        """Select distinct hex colors from a colormap."""
        selected = cmap if cmap is not None else []
        selected_lab = self._colors_to_lab(selected)
        candidate_colors = self._valid_cmap_hex_colors(fallback_cmap, selected)
        #
        if not selected:
            selected = list(candidate_colors)[:n_colors]
            return selected[:n_colors]
        #
        candidate_lab = self._colors_to_lab(candidate_colors)
        #
        min_distance = self.min_distance
        #
        for _ in range(self.max_iter or len(candidate_colors)):
            #
            for color, color_lab in zip(
                candidate_colors, candidate_lab, strict=True
            ):
                if len(selected) >= n_colors:
                    return selected[:n_colors]
                #
                distance = float(
                    np.linalg.norm(selected_lab - color_lab, axis=1).min()
                )
                if distance >= min_distance:
                    selected.append(color)
                    selected_lab = np.vstack([selected_lab, color_lab])
                #
            min_distance -= self.relaxation_step
        #
        return selected[:n_colors]


class ColorMapNormalizer:
    """Normalize color map inputs and export backend-specific formats.

    This class handles various input formats for color maps, normalizes
    them into a consistent internal representation. It can then export
    color maps in formats for plotting backends, including
    GeoPandas, Datashader, and Bokeh.

    If there are no input values or input colormap, it will generate a
    random colormap. Default categorical colormap is "tab10" and default
    continuous colormap is "viridis".

    For continuous data, string and Matplotlib colormaps are preserved.
    For categorical data, the number of colors is determined by the number
    of unique values.

    Continous ``cmap`` passed as list, mapping or DataFrame will be treated
    as categorical to preserve the inputs.

    For ``geoPandas``, colormaps are returned as Matplotlib Colormaps.
    For ``datashader``, continuous colormaps are returned as Matplotlib
    Colormaps, while categorical colormaps are returned as dicts mapping
    values to RGB tuples or as lists of RGB tuples if no values are provided.
    For ``bokeh``, all colormaps are returned as lists of hex color strings.

    A color matrix for image mixing can be exported as an (n_colors, 3) RGB
    array of floats in the range [0, 1].
    """

    COLOR_KEY = "color"
    MATPLOTLIB_COLORS_ATTR = "colors"

    def __init__(
        self,
        cmap: (
            str
            | Sequence[ColorType | np.ndarray]
            | np.ndarray
            | DataFrame
            | Mapping[str | int | float, ColorType | np.ndarray]
            | mcolors.Colormap
            | None
        ),
        values: tuple[str | int | float | None, ...] | None = None,
        n_colors: int | None = None,
        *,
        categorical: bool = True,
        column_name: str | None = None,
    ) -> None:
        #
        self.cmap = self._default_cmap(cmap, values, categorical=categorical)
        #
        self.values = tuple(values) if values is not None else None
        self.n_colors = self._init_n_colors(n_colors)
        self._column_name = column_name.lower() if column_name else None
        self.categorical = categorical

    def _init_n_colors(self, n_colors: int | None) -> int | None:
        if n_colors is not None:
            return int(n_colors)
        if self.values is not None:
            return len(self.values)
        return None

    def _default_cmap(
        self,
        cmap: (
            str
            | Sequence[ColorType | np.ndarray]
            | np.ndarray
            | DataFrame
            | Mapping[str | int | float, ColorType | np.ndarray]
            | mcolors.Colormap
            | None
        ),
        values: tuple[str | int | float | None, ...] | None,
        *,
        categorical: bool,
    ) -> str:
        #
        if cmap is not None:
            return cmap
        #
        if values is None:
            rng = np.random.default_rng(0)
            return rng.random((100, 3)).tolist()
        #
        if categorical:
            return DEFAULT_CATEGORICAL
        #
        return DEFAULT_CONTINUOUS

    def _dataframe_to_mapping(
        self, cmap: DataFrame
    ) -> Mapping[str, ColorType | np.ndarray]:
        """Convert a DataFrame with 'color' and value columns into a mapping.

        Requires a 'color' column and a column specified by 'column_name' to
        extract category names. The mapping is sorted by the value column.
        """
        df = cmap.copy()
        #
        if self._column_name is None:
            msg = (
                "'cmap' is a DataFrame but got column_name="
                f"{self._column_name!r}. A column name must be provided "
                "to extract category names."
            )
            raise ValueError(msg)
        #
        df.columns = df.columns.str.lower()
        #
        if self.COLOR_KEY not in df or self._column_name not in df.columns:
            msg = (
                "'cmap' DataFrame must contain a 'color' column and a column "
                f"specified by column_name={self._column_name!r}. "
                f"Provided columns={df.columns.tolist()!r}."
            )
            raise ValueError(msg)
        #
        df = df.sort_values(by=self._column_name)
        #
        return dict(zip(df[self._column_name], df[self.COLOR_KEY], strict=True))

    def _mapping_to_colormap(
        self, cmap: Mapping[str | int | float, ColorType | np.ndarray]
    ) -> NormalizedColorMap:
        """Convert a mapping of values to colors into a NormalizedColorMap.

        Requires that all values in 'values' are present as keys in the
        mapping. The mapping is sorted by the order of 'values' if provided,
        otherwise by the sorted keys of the mapping.
        """
        keys = sorted(cmap.keys()) if self.values is None else self.values
        out_cmap = [cmap[i] for i in keys if i in cmap]
        #
        if len(out_cmap) < len(keys):
            missing = set(keys) - set(cmap.keys())
            msg = (
                f"Mapping 'cmap' is {missing=!r}. A color must be provided "
                "for all 'values' or the 'cmap' will not align properly "
                "when rendered. Check 'cmap' for missing 'values' or typos or "
                f"filter out unused 'values'. Provided keys={list(cmap)!r}"
                f" with values={keys!r}."
            )
            #
            raise ValueError(msg)
        #
        colors = _normalize_to_colors(out_cmap)
        #
        return NormalizedColorMap(
            colors=colors, values=tuple(keys), source=self.cmap, is_mapping=True
        )

    def _colormap_to_colormap(
        self, cmap: mcolors.Colormap
    ) -> NormalizedColorMap:
        """Convert a Matplotlib Colormap into a NormalizedColorMap.

        Requires that the colormap has enough colors to match 'n_colors'
        if 'n_colors' is specified. If the colormap has a 'colors' attribute
        with enough colors, those are used directly. Otherwise, colors are
        sampled evenly from the colormap. Only categorical colormaps are
        passed through with 'n_colors' not None.
        """
        n_colors = (
            len(cmap.colors)
            if self.n_colors is None
            and hasattr(cmap, self.MATPLOTLIB_COLORS_ATTR)
            else self.n_colors
        )
        if (
            hasattr(cmap, self.MATPLOTLIB_COLORS_ATTR)
            and len(cmap.colors) >= n_colors
        ):
            colors = _normalize_to_colors(cmap.colors[:n_colors])
        else:
            colors = _normalize_to_colors(
                cmap(np.linspace(0, 1, n_colors))[:, :3]
            )
        return NormalizedColorMap(
            colors=colors, values=self.values, source=self.cmap
        )

    def _sequence_to_colormap(
        self, cmap: Sequence[ColorType | np.ndarray] | np.ndarray
    ) -> NormalizedColorMap:
        """Convert a sequence of colors into a NormalizedColorMap.

        Requires that the sequence has enough colors to match 'n_colors' if
        'n_colors' is specified. The sequence is normalized into Color objects.
        """
        colors_in = list(cmap)
        n_colors = len(colors_in)
        #
        if self.n_colors is not None and n_colors < self.n_colors:
            msg = (
                f"Input {cmap=!r} does not have enough colors. The 'cmap' has "
                f"{n_colors=!r} but n_colors={self.n_colors!r} required."
            )
            raise ValueError(msg)
        #
        if self.n_colors is not None:
            colors_in = colors_in[: self.n_colors]
        #
        return NormalizedColorMap(
            colors=_normalize_to_colors(colors_in),
            values=self.values,
            source=self.cmap,
        )

    def normalize(self, cmap=None) -> NormalizedColorMap:
        """Normalize the input color map."""
        #
        cmap = cmap or self.cmap
        #
        if isinstance(cmap, DataFrame):
            cmap = self._dataframe_to_mapping(cmap)
        #
        if isinstance(cmap, Mapping):
            return self._mapping_to_colormap(cmap)
        #
        if isinstance(cmap, str):
            cmap = get_cmap(cmap)
        #
        if isinstance(cmap, mcolors.Colormap):
            return self._colormap_to_colormap(cmap)
        #
        return self._sequence_to_colormap(cmap)

    def _continuous_colormap(self) -> mcolors.Colormap | None:
        """Return the original continuous colormap when it can be preserved."""
        if self.categorical and self.n_colors is not None:
            return None
        if isinstance(self.cmap, str):
            return get_cmap(self.cmap)
        if isinstance(self.cmap, mcolors.Colormap):
            return self.cmap
        return None

    def _color_rgbs(self) -> list[tuple[float, float, float]]:
        """Return normalized RGB colors from the resolved color map."""
        return [color.rgb for color in self.normalize().colors]

    def to_geopandas(self) -> mcolors.Colormap:
        """Export a Matplotlib colormap for GeoPandas."""
        return self._continuous_colormap() or mcolors.ListedColormap(
            self._color_rgbs()
        )

    def to_datashader(
        self,
    ) -> (
        Mapping[str, tuple[int, int, int]]
        | list[tuple[int, int, int]]
        | mcolors.Colormap
    ):
        """Export a color map for Datashader."""
        continuous_cmap = self._continuous_colormap()
        #
        if continuous_cmap is not None:
            return continuous_cmap
        #
        cmap = self.normalize()
        #
        colors = [
            tuple(round(c * 255) for c in color.rgb) for color in cmap.colors
        ]
        #
        if self.categorical and cmap.values is not None:
            return dict(zip(cmap.values, colors, strict=True))
        #
        return colors

    def to_bokeh(self) -> list[str]:
        """Export a bokeh-compatible list of hex colors."""
        return [color.hex for color in self.normalize().colors]

    def to_image_matrix(self) -> np.ndarray:
        """Export an ``(n_colors, 3)`` float RGB matrix for image mixing."""
        return np.asarray(self._color_rgbs(), dtype=float)


def _safe_compute(value: da.Array | np.ndarray) -> np.ndarray:
    """Compute the value if it is a Dask collection, otherwise return as is.

    Args:
        value: A Dask array or NumPy array.

    Returns:
        The computed NumPy array if the input was a Dask array, otherwise
        the original NumPy array.
    """
    return value.compute() if is_dask_collection(value) else value


class DataFrameColorMapNormalizer:
    """Compatibility facade for spatial colormap handling."""

    def __init__(
        self,
        cmap: (
            str
            | Sequence[ColorType | np.ndarray]
            | np.ndarray
            | DataFrame
            | Mapping[str | int | float, ColorType | np.ndarray]
            | mcolors.Colormap
            | None
        ) = None,
        column: str | None = None,
        data_df: DataFrame | None = None,
        plotting_backend: str | PlotBackend = PlotBackend.GEOPANDAS,
        *,
        categorical=True,
    ):
        self.cmap = cmap
        self._column = column
        self._data_df = data_df
        self._plotting_backend = plotting_backend
        self._categorical = _safe_compute(_safe_compute(categorical))
        self._values = self._values_from_column()

    def _values_from_column(self) -> tuple:
        """Get unique values from the specified column in the data DataFrame."""
        if self._column is None or self._column == "index":
            return None
        df = self._data_df.rename(columns=str.lower)
        col = self._column.lower()

        values = df[col]

        if isinstance(values.dtype, CategoricalDtype):
            # Dask categoricals may have unknown categories until computed.
            if is_dask_collection(values) and not values.cat.known:
                values = values.cat.as_known()

            categories = values.cat.categories
            categories = _safe_compute(categories)

            return tuple(categories.tolist())

        uniques = values.dropna().unique()
        uniques = _safe_compute(uniques)

        return tuple(sorted(uniques.tolist()))

    def _n_colors(self) -> int | None:
        """Determine the number of colors needed from values or column."""
        if not self._categorical:
            return None
        if self._values is not None:
            values = _safe_compute(self._values)
            return len(values)

        if self._column is not None:
            values = self._data_df[self._column]
            return int(_safe_compute(values.nunique()))

        return int(_safe_compute(self._data_df.index.size))

    def validate_cmap(self) -> None:
        """Validate and export the colormap for the configured backend."""
        if self._column is None and isinstance(self.cmap, Mapping | DataFrame):
            msg = (
                f"cmap={self.cmap!r} is a mapping or dataframe. A 'column' "
                f"must be provided, but got column={self._column!r}."
            )
            raise ValueError(msg)
        #
        normalizer = ColorMapNormalizer(
            self.cmap,
            values=self._values,
            n_colors=self._n_colors(),
            categorical=self._categorical,
            column_name=self._column,
        )
        #
        if self._plotting_backend == PlotBackend.GEOPANDAS:
            return normalizer.to_geopandas()
        if self._plotting_backend == PlotBackend.DATASHADER:
            return normalizer.to_datashader()
        if self._plotting_backend == PlotBackend.BOKEH:
            return normalizer.to_bokeh()
        msg = (
            f"Unsupported plotting_backend={self._plotting_backend!r}. "
            f"Supported backends are: {[b.value for b in PlotBackend]}."
        )
        raise ValueError(msg)


def validate_dataframe_cmap(
    cmap: (
        str
        | Sequence[ColorType | np.ndarray]
        | np.ndarray
        | DataFrame
        | Mapping[str | int | float, ColorType | np.ndarray]
        | mcolors.Colormap
        | None
    ) = None,
    column: str | None = None,
    data_df: DataFrame | None = None,
    plotting_backend: str | PlotBackend = PlotBackend.GEOPANDAS,
    *,
    categorical: bool = True,
) -> str | list | mcolors.Colormap | dict[str, Any]:
    """Validate and prepare a colormap for spatial plotting."""
    return DataFrameColorMapNormalizer(
        cmap=cmap,
        column=column,
        data_df=data_df,
        plotting_backend=plotting_backend,
        categorical=categorical,
    ).validate_cmap()


class ImageColorMapNormalizer:
    """Normalize color map inputs for spatial image rendering."""

    def __init__(
        self,
        cmap: (
            str
            | Sequence[ColorType | np.ndarray]
            | np.ndarray
            | DataFrame
            | Mapping[str | int | float, ColorType | np.ndarray]
            | mcolors.Colormap
            | None
        ),
        values: tuple[str | int | float | None, ...] | None,
        n_channels: int | None = None,
        layer_column: str = DCONST.LAYER,
        fallback_cmap: str | mcolors.Colormap | None = DEFAULT_FALLBACK_CMAP,
    ):
        self.values = values
        self.n_channels = len(values) if n_channels is None else n_channels
        self._layer_column = layer_column
        self.fallback_cmap = fallback_cmap
        #
        self.cmap = self._handle_default_cmap(cmap)

    def _handle_default_cmap(
        self,
        cmap: (
            str
            | Sequence[ColorType | np.ndarray]
            | np.ndarray
            | DataFrame
            | Mapping[str | int | float, ColorType | np.ndarray]
            | mcolors.Colormap
            | None
        ),
    ) -> (
        str
        | Sequence[ColorType | np.ndarray]
        | np.ndarray
        | DataFrame
        | Mapping[str | int | float, ColorType | np.ndarray]
        | mcolors.Colormap
    ):
        #
        if cmap is not None:
            return cmap
        #
        if self.n_channels in MIFDEFCONST.MIXING_MATRIX:
            return list(MIFDEFCONST.MIXING_MATRIX[self.n_channels].values())
        # check if 'values' are integers / string integers or proper string
        # labels.
        if self.values is None:
            is_int_values = True
        else:
            is_int_values = all(
                isinstance(v, int) or (isinstance(v, str) and v.isdigit())
                for v in self.values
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
            self.cmap,
            values=self.values,
            n_colors=self.n_channels,
            column_name=self._layer_column,
        ).to_image_matrix()


def validate_image_cmap(
    cmap: (
        str
        | Sequence[ColorType | np.ndarray]
        | np.ndarray
        | DataFrame
        | Mapping[str | int | float, ColorType | np.ndarray]
        | mcolors.Colormap
        | None
    ) = None,
    *,
    values: tuple[str | int | float | None, ...] | None = None,
    n_colors: int | None = None,
    layer_column: str = DCONST.LAYER,
    fallback_cmap: str | mcolors.Colormap | None = DEFAULT_FALLBACK_CMAP,
) -> np.ndarray:
    """Validate and return an image color mixing matrix."""
    return ImageColorMapNormalizer(
        cmap,
        values=values,
        n_channels=n_colors,
        layer_column=layer_column,
        fallback_cmap=fallback_cmap,
    ).validate_cmap()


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

    The transform is approximately::

        f(x) = arcsinh(x / linear_width)

    followed by linear normalization in transformed space::

        y = (f(x) - f(vmin)) / (f(vmax) - f(vmin))

    Args:
        linear_width: Effective width of the linear region around zero.
        vmin: Per-channel lower limits. If None, limits
            are estimated independently for each channel.
        vmax: Per-channel upper limits. If None, limits
            are estimated independently for each channel.
        channel_axis: Axis corresponding to channels.
        clip: If True, values below vmin map to 0 and values above vmax map
            to 1.
    """

    def __init__(
        self,
        scaling: float = 1.0,
        linear_width: float = 1.0,
        vmin: float | None = None,
        vmax: float | None = None,
        *,
        channel_axis: int = -1,
        clip: bool = False,
    ):
        if scaling <= 0 or linear_width <= 0:
            msg = (
                "'scaling' and 'linear_width' must be positive, got "
                f"{scaling=!r}, {linear_width=!r}. "
            )
            raise ValueError(msg)

        super().__init__(vmin=vmin, vmax=vmax, clip=clip)

        self.scaling = float(scaling)
        self.linear_width = float(linear_width)
        self.channel_axis = int(channel_axis)

    def _transform(self, x: np.ndarray | da.Array) -> np.ndarray | da.Array:
        arcsinh = da.arcsinh if isinstance(x, da.Array) else np.arcsinh
        return self.scaling * arcsinh(x / self.linear_width)

    def _inverse_transform(
        self, y: np.ndarray | da.Array
    ) -> np.ndarray | da.Array:
        sinh = da.sinh if isinstance(y, da.Array) else np.sinh
        return self.linear_width * sinh(y / self.scaling)

    def _reshape_param(
        self, value: np.ndarray | da.Array, ndim: int
    ) -> np.ndarray | da.Array:
        """Reshape param to be broadcastable with the input data."""
        return _reshape_param_to_ndim(value, ndim, self.channel_axis)

    def _normalize_data(
        self, data: np.ndarray | da.Array, *, clip: bool, mod
    ) -> np.ndarray | da.Array:
        """Normalize array data after Matplotlib input processing."""
        self.autoscale_None(data)

        vmin = self._reshape_param(self.vmin, data.ndim)
        vmax = self._reshape_param(self.vmax, data.ndim)

        if clip:
            data = mod.clip(data, vmin, vmax)

        t_data = self._transform(data)
        t_min = self._transform(vmin)
        t_max = self._transform(vmax)
        denom = t_max - t_min

        # Match Normalize-like behavior: if vmin == vmax, map to zero.
        if mod is da:
            return da.where(denom != 0, (t_data - t_min) / denom, 0).astype(
                np.float32
            )

        out = np.zeros_like(t_data, dtype=np.float32)
        np.divide(t_data - t_min, denom, out=out, where=denom != 0)
        return out

    def autoscale_None(self, A: np.ndarray | da.Array):  # noqa: N802, N803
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

    def __call__(self, value, clip=None):
        if clip is None:
            clip = self.clip
        #
        if isinstance(value, da.Array):
            data = value.astype(np.float32)
            return self._normalize_data(data, clip=clip, mod=da)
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
        return out[0] if is_scalar else out

    def inverse(self, value: np.ndarray | da.Array) -> np.ndarray | da.Array:
        if not self.scaled():
            msg = "Not invertible until vmin and vmax are set."
            raise ValueError(msg)

        array_module = da if isinstance(value, da.Array) else np
        value = array_module.asarray(value).astype(np.float32)

        vmin = self._reshape_param(self.vmin, value.ndim)
        vmax = self._reshape_param(self.vmax, value.ndim)

        t_min = self._transform(vmin)
        t_max = self._transform(vmax)

        transformed = t_min + value * (t_max - t_min)

        return self._inverse_transform(transformed)


class ColorTransform:
    """Apply color transformations to spatial image data."""

    def __init__(
        self,
        image: DataArray | None = None,
        cmap: (
            str
            | Sequence[ColorType | np.ndarray]
            | np.ndarray
            | DataFrame
            | Mapping[str | int | float, ColorType | np.ndarray]
            | mcolors.Colormap
            | None
        ) = None,
        ctransform: str = "asinh",
        gamma: float | Sequence = 1.0,
        ctransform_kwargs=None,
    ):
        self.image = image
        self.cmap = cmap
        self.ctransform = ctransform
        self.gamma = np.asarray(gamma, dtype=float)
        self.ctransform_kwargs = self._parse_args(ctransform, ctransform_kwargs)

    def _parse_args(self, ctransform, ctransform_kwargs):
        #
        ctransform_kwargs = dict(ctransform_kwargs or {})
        #
        if ctransform == "asinh":
            ctransform_kwargs = dict(ctransform_kwargs)
            ctransform_kwargs.setdefault("scaling", 1.0)
            # handle old args
            contrast = ctransform_kwargs.pop("contrast", None)
            ctransform_kwargs.pop("epsilon", None)
            ctransform_kwargs.setdefault(
                "linear_width", 255 if contrast is None else 1 / float(contrast)
            )
        #
        return ctransform_kwargs

    @staticmethod
    def _data_from_scaled_vector(rgb_vec):
        """Return array data from a scaled color vector."""
        if isinstance(rgb_vec, DataArray | np.ma.MaskedArray):
            return rgb_vec.data
        return rgb_vec

    def _apply_multi_channel_scaling(self):
        #
        colvector = self.image.stack(spatial=["y", "x"]).transpose(
            "spatial", "c"
        )
        #
        if self.ctransform == "asinh":
            norm = MultiChannelAsinhNorm(
                channel_axis=-1, **self.ctransform_kwargs
            )
            return norm(colvector.data)
        if self.ctransform == "linear":
            return colvector.compute()
        #
        msg = (
            f"Unsupported ctransform={self.ctransform!r}. Supported "
            "transforms are 'asinh' and 'linear'."
        )
        raise ValueError(msg)

    def _color_transform(
        self, scaled_vector: np.ndarray | da.Array
    ) -> np.ndarray | da.Array:
        """Apply the color transformation to the image data."""
        scaled_data = self._data_from_scaled_vector(scaled_vector)
        gamma = _reshape_param_to_ndim(self.gamma, scaled_vector.ndim, -1)
        scaled_data = da.where(
            scaled_data != 0, da.power(scaled_data, gamma), 0
        ).astype(np.float32)
        rgb_vec = da.dot(scaled_data, self.cmap)
        rgb_vec = da.clip(rgb_vec, 0, 1).astype(np.float32)
        shape = [self.image.sizes[d] for d in self.image.dims if d != "c"]
        return rgb_vec.reshape((*shape, 3))

    def get_display_image(self):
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
        if channels == ("r", "g", "b"):
            return self.image.transpose("y", "x", "c")
        #
        scaled_vector = self._apply_multi_channel_scaling()
        #
        channels = ImageProperties.from_spatial_image(self.image).channels
        self.cmap = validate_image_cmap(self.cmap, values=channels)
        #
        return self._color_transform(scaled_vector)
