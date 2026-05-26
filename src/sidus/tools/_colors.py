"""color mapping and transformation utilities"""

from collections.abc import Mapping
from typing import Any

import dask.array as da
from matplotlib.colors import Colormap, ListedColormap, to_rgb
from matplotlib.pyplot import get_cmap
import numpy as np
from pandas import DataFrame

from sidus.shared._constants import DCONST, MIFDEFCONST


def _hexcolor_df_to_cmap(
    hexcolors_df: DataFrame | dict | np.ndarray, layer_name: str = "layer"
):
    """color df to cmap"""
    if isinstance(hexcolors_df, np.ndarray):
        return hexcolors_df
    if isinstance(hexcolors_df, dict):
        hexcolors_df = DataFrame(
            list(hexcolors_df.items()), columns=[layer_name, DCONST.COLOR]
        )
    m = np.zeros((len(hexcolors_df.index), 3))
    #
    for n in np.arange(len(hexcolors_df)):
        c1 = hexcolors_df[DCONST.COLOR].iloc[n][1:]
        for a in range(3):
            idx = 2 * a
            m[n, a] = 16 * int(c1[idx], 16) + int(c1[idx + 1], 16)
    return m / 256


class ColorTransform:
    """
    Used to apply the color transformations, mainly used by plotting methods.
    """

    def __init__(
        self, image=None, cmap=None, ctransform="asinh", ctransform_kwargs=None
    ):
        self.image = image
        self.cmap = cmap
        self.ctransform = ctransform
        self.ctransform_kwargs = self._parse_args(ctransform, ctransform_kwargs)

    @property
    def shape(self) -> tuple:
        """A reference to the shape of the image"""
        return self.image.shape

    def _validate_cmap(self):
        """
        Validate the colormap for plotting.

        Raises:
            ValueError: If the colormap is not valid.
        """
        if self.image is None or self.shape[0] == 3:
            return
        if self.cmap is None:
            if self.shape[0] > 9:
                raise ValueError(
                    "cmap  must be provided for an image with more than 9",
                    " channels.",
                )
            if self.shape[0] in MIFDEFCONST.MIXING_MATRIX:
                value = MIFDEFCONST.MIXING_MATRIX.get(self.shape[0])
            else:
                value = MIFDEFCONST.MIXING_MATRIX.get(9)
        else:
            value = self.cmap
        #
        value = _hexcolor_df_to_cmap(value)
        #
        if self.shape[0] > value.shape[0]:
            raise ValueError(
                f"cmap does not have enough colors for {self.shape[0]} "
                f"channels. cmap: {value}, {value.shape[0]} colors, "
                f"image shape: {self.shape}"
            )
        self.cmap = value[: self.shape[0]]

    def _parse_args(self, ctransform, ctransform_kwargs):
        #
        if ctransform_kwargs is None:
            ctransform_kwargs = {}
        #
        if ctransform == "asinh":
            ctransform_kwargs = dict(ctransform_kwargs)
            ctransform_kwargs.setdefault("scaling", 150)
            ctransform_kwargs.setdefault("contrast", 1)
            ctransform_kwargs.setdefault("epslion", 1e-6)
        #
        return ctransform_kwargs

    def _apply_multi_channel_scaling(self):
        #
        colvector = self.image.stack(spatial=["y", "x"]).transpose(
            "spatial", "c"
        )
        max_vals = colvector.max(dim="spatial")
        #
        if self.ctransform == "asinh":
            #
            return (
                float(self.ctransform_kwargs["scaling"])
                * da.arcsinh(
                    float(self.ctransform_kwargs["contrast"])
                    * colvector
                    / (max_vals + self.ctransform_kwargs["epslion"])
                ).compute()
            )
        if self.ctransform == "linear":
            return colvector.compute()
        raise ValueError(self.ctransform)

    def _do_color_transformation(self, rgb_vec):
        rgb_vec = da.dot(rgb_vec.data, self.cmap)
        rgb_vec = da.clip(rgb_vec, 0, 255).astype("uint8")
        #
        return rgb_vec.reshape(self.shape[1], self.shape[2], 3)

    def get_display_image(self):
        """emoty"""
        # grey scale
        if len(self.shape) == 2:
            return self.image
        # rgb image
        if self.shape[0] == 3:
            return self.image.transpose("y", "x", "c")
        # multi-channel
        rgb_vec = self._apply_multi_channel_scaling()
        self._validate_cmap()
        return self._do_color_transformation(rgb_vec)


class ColorMaps:
    """
    Initialize colomap handling for plotting. see `validate_cmap`.
    """

    def __init__(
        self,
        cmap: str | DataFrame | Mapping[str, Any] | None = None,
        column: str | None = None,
        data_df=None,
        plotting_backend: str = "geopandas",
        categorical=True,
    ):

        self.cmap = self._handle_cmap_defaults(cmap, column, categorical)
        self._column = column.lower() if column else None
        self._plotting_backend = plotting_backend
        self._data_df = data_df.rename(columns=str.lower, inplace=False)
        self._categorical = categorical

    @staticmethod
    def _handle_cmap_defaults(cmap, column, categorical):
        #
        if cmap is not None:
            return cmap
        if column is None:
            np.random.seed(0)
            return np.random.rand(100, 3).tolist()
        if categorical:
            return "tab10"
        return "viridis"

    def _df_cmap_to_dict(self):
        #
        if not isinstance(self.cmap, DataFrame):
            return
        #
        df = self.cmap.copy()
        df.columns = df.columns.str.lower()
        df = df.sort_values(by=self._column)
        #
        self.cmap = dict(zip(df[self._column], df["color"]))

    def _str_cmap_to_list(self):
        #
        # need a list of length index for plotting the boundaries of polygons
        #
        # should add support for other colormaps here
        # and check other colormapping mechanisms for geopandas
        # (i.e. may want to just pass the cmap string)
        # (probably don't need to for datashader but need to check)
        #
        if not isinstance(self.cmap, str):
            return
        #
        self.cmap = get_cmap(self.cmap)
        # self._plotting_backend == "datashader" and
        if not self._categorical:
            return

        # categorical color_key in datashader does not use callable colormaps
        if self._column is not None:
            data_length = self._data_df[self._column].nunique()
        else:
            data_length = len(self._data_df.index)
        #
        if data_length > len(self.cmap.colors):
            self.cmap = list(self.cmap.resampled(data_length).colors[:, :3])
        else:
            self.cmap = list(self.cmap.colors[:data_length])

    def _validate_rgb_values(self, color):
        #
        if isinstance(color, str):
            color = to_rgb(color.replace(r"FF$", ""))
        if self._plotting_backend == "geopandas":
            if any(x > 1 for x in color):
                return tuple(np.array(color) / 255)
            return tuple(color)
        if self._plotting_backend == "datashader" and all(
            x <= 1 for x in color
        ):
            return tuple((255 * np.array(color)).astype(int))
        return tuple(np.array(color, dtype=int))

    def _handle_mapping_cmap(self):
        #
        if not isinstance(self.cmap, Mapping):
            return
        #
        if self._plotting_backend == "datashader":
            self.cmap = {
                k: self._validate_rgb_values(v) for k, v in self.cmap.items()
            }  #
        else:
            valid_keys = [
                key
                for key in self.cmap.keys()
                if key in self._data_df[self._column].unique()
            ]
            self.cmap = [self.cmap[i] for i in sorted(valid_keys)]

    def _confirm_cmap_isvalid(self):
        #
        err_msg = (
            f"cmap {type(self.cmap)} is not valid "
            + f"for {self._plotting_backend} plotting backend."
        )
        #
        if self._plotting_backend == "datashader":
            # fix that error message
            if self._categorical and not isinstance(self.cmap, (Mapping, list)):
                raise ValueError(err_msg)
            if not self._categorical and not isinstance(
                self.cmap, (Mapping, Colormap, list)
            ):
                raise ValueError(err_msg)
        #
        if self._plotting_backend == "geopandas" and not isinstance(
            self.cmap, (Mapping, Colormap, list)
        ):
            raise ValueError(err_msg)

    def validate_cmap(self):
        """validate the colormap for plotting"""
        #
        if self._column is None and isinstance(self.cmap, (Mapping, DataFrame)):
            raise ValueError(
                "cmap is a mapping or dataframe but no column is provided."
            )
        #
        self._df_cmap_to_dict()
        #
        self._str_cmap_to_list()
        #
        self._handle_mapping_cmap()
        #
        if isinstance(self.cmap, (tuple, list)):
            self.cmap = [
                self._validate_rgb_values(color) for color in self.cmap
            ]
        #
        if self._plotting_backend == "geopandas" and isinstance(
            self.cmap, list
        ):
            self.cmap = ListedColormap(self.cmap)
        #
        self._confirm_cmap_isvalid()


def validate_cmap(
    cmap: str | DataFrame | Mapping[str, Any] | None = None,
    column: str | None = None,
    data_df: DataFrame | None = None,
    plotting_backend: str = "geopandas",
    categorical: bool = True,
) -> str | list | Colormap | dict[str, Any]:
    """
    Validate and prepare a colormap for use in plotting.

    Args:
        cmap: A string representing a colormap name, a DataFrame with color
            mappings, or a dictionary mapping categories to colors.
        column: The column in the DataFrame to use for color mapping.
        data_df: DataFrame containing the data to be plotted.
        plotting_backend: The plotting backend to use ('geopandas' or
            'datashader').
        categorical: Whether the colormap is categorical.

    Returns:
        Validated colormap ready for plotting.
    """

    color_maps = ColorMaps(cmap, column, data_df, plotting_backend, categorical)
    color_maps.validate_cmap()

    return color_maps.cmap
