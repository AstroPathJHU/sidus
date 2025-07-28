"""utilies or common elements used primarily by tools module"""

from collections.abc import Mapping
import os
from typing import Optional, Union, Any
from pathlib import Path

import dask.array as da
from matplotlib.colors import Colormap, ListedColormap, to_rgb
from matplotlib.pyplot import get_cmap
from numpy import zeros, arange, ndarray, array
from numpy.random import (
    MT19937,
    SeedSequence,
    RandomState as NumpyRand,
    seed,
    rand,
)
from packaging.version import Version
from pandas import DataFrame, CategoricalDtype, Series
from pandas.api.types import is_string_dtype

from ..shared._constants import DCONST, MIFDEFCONST


def _get_std_label(label_id: str, label_exten: str):
    """
    Return a convenient formatted label that is used for naming new fields.

    Converts to lower case, spaces replaced with "_" and
    appended with "_exten".
    """
    clean_label = label_id.lower().strip().replace(" ", DCONST.LABEL_SPACER)
    #
    return DCONST.LABEL_SPACER.join((clean_label, label_exten))


def _get_std_title(s):
    """
    Return a convenient formatted title for naming things like plots.

    Removes "_" and white space. Also captializes words if they have no
    capital letters.
    """
    words = s.replace("_", " ").split()
    #
    title = " ".join(
        word if any(letter.isupper() for letter in word) else word.capitalize()
        for word in words
    )
    return title.strip()


def _series_to_category(series: Series):
    """convert a series to category if not already done"""
    if not isinstance(series, CategoricalDtype):
        return series.astype(str).astype("category")
    return series


def _column_to_category(df: DataFrame, col: str):
    """convert a data frame columne to category if not already done"""
    if col in df.columns and not isinstance(df[col], CategoricalDtype):
        df[col] = df[col].astype("category")


def _is_discrete(series, nunique=50):
    """
    Determine if a pandas Series contains discrete values.

    From ChatGPT
    """
    # Check if the column is of integer type or has few unique values
    # relative to the length

    # A column is considered discrete if it's categorical, integer,
    # or has a small number of unique values
    #
    if (
        isinstance(series.dtype, CategoricalDtype)
        or is_string_dtype(series)
        or series.nunique() < nunique
    ):
        return True
    return False


def _update_dict_with_defaults(
    input_dict: Mapping[str, Any], default_dict: Mapping[str, Any]
) -> Mapping[str, Any]:
    """
    Update a dictionary with defaults from another dictionary.

    Args:
        input_dict: The dictionary to update.
        default_dict: The dictionary containing default values.

    Returns:
        A new dictionary with updated values.
    """
    default_dict.update(
        {k: input_dict[k] for k in input_dict.keys() & default_dict.keys()}
    )
    return default_dict


class RUtils:
    """
    class for utilties in setting up an R environ in Python
    """

    @staticmethod
    def setup_r_home(
        r_path: Optional[str] = None, r_version: Optional[str] = None
    ):
        """
        set up the R_HOME in os enivron
        """
        #
        if "R_HOME" in os.environ or os.name != "nt":
            return
        #
        r_path = "C:/Program Files/R" if r_path is None else r_path
        #
        if r_version:
            if Path(r_version).exists():
                os.environ["R_HOME"] = str(r_version)
                return
            r_version = (
                f"R-{r_version}"
                if not r_version.startswith("R-")
                else r_version
            )
            if Path(r_path, r_version).exists():
                os.environ["R_HOME"] = str(r_version)
                return

            raise ValueError(f"R version {r_version}, could not be found")
        #
        valid_versions = [
            (file_path, Version(file_path.name.replace("R-", "")))
            for file_path in Path(r_path).iterdir()
            if file_path.is_dir() and file_path.name.startswith("R-")
        ]
        #
        if not valid_versions:
            raise ValueError(f"No valid R installation found in: {r_path}")
        # Get the directory with the highest version
        os.environ["R_HOME"] = str(max(valid_versions, key=lambda x: x[1])[0])

    @staticmethod
    def r_string_from_kwargs(**kwargs):
        """
        create an argument string from input arguments for R
        """
        kwargs_str = []
        for k, v in kwargs.items():
            if isinstance(v, list):
                v = "','".join(v)
                v = f"c('{v}')"
            kwargs_str.append(f"{k.replace('_', '.')}={v}")
        kwargs_str = ", ".join(kwargs_str)
        return kwargs_str

    @staticmethod
    def install_seurat():
        """
        Install `Seurat` in an R environment.

        Checks if the packages are already installed before installing.
        Also installs `BiocManager` and `glmGamPoi`.
        """
        # pylint: disable=import-outside-toplevel
        import rpy2.robjects.packages as rpackages
        from rpy2.robjects.vectors import StrVector

        utils = rpackages.importr("utils")
        utils.chooseCRANmirror(ind=1)
        packnames = ("BiocManager", "Seurat")
        names_to_install = [
            x for x in packnames if not rpackages.isinstalled(x)
        ]

        #
        if len(names_to_install) > 0:
            print("installing:", names_to_install)
            utils.install_packages(StrVector(names_to_install))
        #
        if not rpackages.isinstalled("glmGamPoi"):
            bioc = rpackages.importr("BiocManager")
            bioc.install("glmGamPoi")


class RandomState(NumpyRand):
    """
    A subclass to avoid a igraph / scanpy bug
    """

    def getrandbits(self, k: int) -> int:
        """create a new bound and run super"""
        return super().tomaxint() & ((1 << k) - 1)

    def randint(self, lo: int, hi: int) -> int:
        """create a new bound and run super"""
        return super().randint(lo, hi + 1)


SIDUSRAND = RandomState(MT19937(SeedSequence(0)))


def _hexcolor_df_to_cmap(
    hexcolors_df: Union[DataFrame, dict, ndarray], layer_name: str = "layer"
):
    """color df to cmap"""
    if isinstance(hexcolors_df, ndarray):
        return hexcolors_df
    if isinstance(hexcolors_df, dict):
        hexcolors_df = DataFrame(
            list(hexcolors_df.items()), columns=[layer_name, DCONST.COLOR]
        )
    m = zeros((len(hexcolors_df.index), 3))
    #
    for n in arange(len(hexcolors_df)):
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

    @property
    def cmap(self):
        """
        The color matrix for the color transformation.

        The color matrix can be added as a numpy array (mx3),
        a dictionary or pandas dataframe with layers and hexcolors.
        """
        if self.__cmap is None:
            self.cmap = None
        return self.__cmap

    @cmap.setter
    def cmap(self, value: Union[DataFrame, dict, ndarray]):
        #
        if self.image is None or self.shape[0] == 3:
            self.__cmap = None
            return
        #
        if value is None:
            if self.shape[0] > 9:
                raise ValueError(
                    "cmap  must be provided for an image with more than 9",
                    " channels.",
                )
            if self.shape[0] in MIFDEFCONST.MIXING_MATRIX:
                value = MIFDEFCONST.MIXING_MATRIX.get(self.shape[0])
            else:
                value = MIFDEFCONST.MIXING_MATRIX.get(9)
        #
        value = _hexcolor_df_to_cmap(value)
        #
        if self.shape[0] < value.shape[1]:
            raise ValueError("cmap does not have enough colors")
        self.__cmap = value[: self.shape[0]]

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
        return self._do_color_transformation(rgb_vec)


class ColorMaps:
    """
    Initialize colomap handling for plotting. see `validate_cmap`.
    """

    def __init__(
        self,
        cmap: Union[str, DataFrame, Mapping[str, Any]] = None,
        column: Optional[str] = None,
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
            seed(0)
            return rand(100, 3).tolist()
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
            data_length = len(self._data_df[self._column].unique())
        else:
            data_length = len(self._data_df.index)
        #
        if data_length > len(self.cmap.colors):
            self.cmap = self.cmap.resampled(data_length)
        #
        self.cmap = list(self.cmap.colors[:data_length])

    def _validate_rgb_values(self, color):
        #
        if isinstance(color, str):
            color = to_rgb(color.replace(r"FF$", ""))
        if self._plotting_backend == "geopandas":
            if any(x > 1 for x in color):
                return tuple(array(color) / 255)
            return tuple(color)
        if self._plotting_backend == "datashader" and all(
            x <= 1 for x in color
        ):
            return tuple((255 * array(color)).astype(int))
        return tuple(array(color, dtype=int))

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
    cmap: Union[str, DataFrame, Mapping[str, Any]] = None,
    column: Optional[str] = None,
    data_df: Optional[DataFrame] = None,
    plotting_backend: str = "geopandas",
    categorical: bool = True,
) -> Union[Mapping[str, Any], Colormap, list]:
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
