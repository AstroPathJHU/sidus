"""utilies or common elements used primarily by tools module"""

from collections.abc import Mapping
from itertools import product
import os
from typing import Optional, Union, Any
from pathlib import Path
from random import uniform


import dask.array as da
from matplotlib.colors import Colormap, ListedColormap, to_rgb
from matplotlib.pyplot import get_cmap
import numpy as np
from numpy.random import (
    MT19937,
    SeedSequence,
    RandomState as NumpyRand,
)
from packaging.version import Version
from pandas import DataFrame, CategoricalDtype, Series, concat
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
    if not isinstance(s, str):
        s = str(s)
    #
    words = s.replace("_", " ").split()
    #
    title = " ".join(
        word if any(letter.isupper() for letter in word) else word.capitalize()
        for word in words
    )
    return title.strip()


def _series_to_category(
    series: Union[DataFrame, Series], col: str = None
) -> Series:
    """convert a series to category if not already done"""
    if isinstance(series, DataFrame):
        if col is None:
            series = series.iloc[:, 0]
        else:
            series = series[col]
    if not isinstance(series.dtype, CategoricalDtype):
        return series.astype(str).astype("category")
    return series


def _column_to_category(df: DataFrame, col: str):
    """convert a data frame columne to category if not already done"""
    if col in df.columns and not isinstance(df[col].dtype, CategoricalDtype):
        df[col] = df[col].astype(str).astype("category")


def _is_discrete(
    series: Union[DataFrame, Series], nunique: int = 50, col: str = None
):
    """
    Determine if a pandas Series contains discrete values.

    From ChatGPT
    """
    # Check if the column is of integer type or has few unique values
    # relative to the length

    # A column is considered discrete if it's categorical, integer,
    # or has a small number of unique values
    #
    if isinstance(series, DataFrame):
        if col is None:
            series = series.iloc[:, 0]
        else:
            series = series[col]
    if (
        isinstance(series.dtype, CategoricalDtype)
        or is_string_dtype(series)
        or series.nunique() < nunique
    ):
        return True
    return False


def _categorical_col_to_df(
    df: DataFrame,
    series: Union[DataFrame, Series, np.ndarray],
    nunique: int = 50,
    col_name: str = "color",
) -> None:
    """
    Add a column to a DataFrame and type as category if discrete.

    Args:
        df: The DataFrame containing the column.
        series: The Series or np.ndarray to add as a column.
        nunique: The number of unique values to consider for discrete
            categorization.
        col_name: The name of the column to add.

    Returns:
        The DataFrame with the specified column converted to the target dtype.
    """
    if isinstance(series, np.ndarray):
        df[col_name] = series
    elif _is_discrete(series, nunique=nunique):
        df[col_name] = _series_to_category(series)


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
    hexcolors_df: Union[DataFrame, dict, np.ndarray], layer_name: str = "layer"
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
        if self.shape[0] < value.shape[1]:
            raise ValueError("cmap does not have enough colors")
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


class StratifiedSampler:
    """
    Stratify sample a dataframe

    Args:
        df: The DataFrame object containing observations.
        groupby: The column or columns to stratify by.
        n_rows: The total number of observations to sample.
        rank_by: Column name to rank observations by.
        groupby_groups: Specific groups to sample from in the groupby column.
            By default, all unique values in the groupby column will be used.
    """

    def __init__(
        self,
        df,
        groups: Optional[Union[str, list]] = None,
        n_rows: int = 1000,
        rank_by: str = "None",
        groupby_groups: Union[Mapping[str, list], list] = None,
    ):

        self.df = df
        self.groups = [groups] if isinstance(groups, str) else groups
        self.n_rows = n_rows
        self.rank_by = rank_by
        self.groupby_groups = self.__validate_groupby_groups(groupby_groups)
        self.group_sizes = None

    def __validate_groupby_groups(self, groupby_groups):
        #
        if self.groups is None or len(self.groups) == 0:
            return None
        #
        if groupby_groups is None or len(groupby_groups) == 0:
            groupby_groups = {}
            for group in self.groups:
                groupby_groups[group] = self.df[group].unique().tolist()
        #
        if isinstance(groupby_groups, Mapping):
            groupby_groups = list(groupby_groups.values())
        #
        if not isinstance(groupby_groups, list):
            raise TypeError("groupby_groups must be a list, dict, or None. ")
        #
        if len(self.groups) == 1 and not isinstance(groupby_groups[0], list):
            groupby_groups = [groupby_groups]
        #
        for i, group in enumerate(self.groups):
            target_dtype = self.df[group].dtype
            if isinstance(target_dtype, CategoricalDtype):
                target_dtype = self.df[group].cat.categories.dtype
            groupby_groups[i] = (
                Series(groupby_groups[i]).astype(dtype=target_dtype).tolist()
            )
        #
        if len(groupby_groups) != len(self.groups):
            raise ValueError(
                "If groupby_groups is a list, it must match the "
                "number of groups."
            )
        #
        if len(self.groups) == 1:
            return groupby_groups[0]
        return list(product(*groupby_groups))

    def _group_and_summarize_rows(self):
        """
        Group the observations by the groupby column and summarize the data.
        """
        # Get the indices for each group
        grouping = self.df.groupby(self.groups, observed=False)[self.groups]
        existing = [g for g in grouping.groups if g in self.groupby_groups]
        self.group_sizes = grouping.size()[existing]
        group_indices = grouping.apply(lambda g: g.index.to_numpy())[existing]
        group_counts = group_indices.apply(len)
        #
        return group_indices, group_counts, group_counts.sum()

    def _allocate_equal_group_sizes(self, group_counts):
        """
        Allocate observations group sizes equally.
        """
        n_groups = len(group_counts)
        base = self.n_rows // n_groups
        allocated = np.minimum(group_counts, base).astype(int)

        # Remaining to distribute after base
        remaining = self.n_rows - int(allocated.sum())
        capacity_left = group_counts - allocated

        while remaining > 0 and capacity_left.sum() > 0:
            # Prioritize groups with the most remaining capacity
            priorities = (capacity_left).sort_values(ascending=False).index
            for group in priorities:
                if remaining <= 0:
                    break
                max_add = min(capacity_left.loc[group], remaining, 3)
                if max_add > 0:
                    allocated[group] += max_add
                    remaining -= max_add
                    capacity_left.loc[group] -= max_add

        return allocated

    def _allocate_proportional_group_sizes(self, group_counts, total_n):
        """
        Allocate observations group sizes.
        """
        # Floor-based proportional targets
        allocated = np.floor(group_counts / total_n * self.n_rows).astype(int)
        to_distribute = self.n_rows - allocated.sum()
        #
        smallest_groups = allocated.nsmallest(to_distribute).index
        #
        for group in smallest_groups:
            if to_distribute <= 0:
                break
            # Max allowable rows to add to this group
            max_add = min(
                group_counts.loc[group] - allocated[group],
                to_distribute,
                3,
            )
            if max_add > 0:
                allocated[group] += max_add
                to_distribute -= max_add
        #
        return allocated

    def _ranked_indices(self, indices, size):
        """
        Selects observation indices based on ranking by a column.
        """
        return self.df[self.rank_by][indices].nlargest(size).index.to_numpy()

    def _allocate_indices(self, group_indices, residual_n, allocated):
        #
        result = {}
        eligible = []
        # Initial allocation
        for group in allocated.index:
            idx = group_indices[group]
            target = allocated[group]
            available = len(idx)

            if available <= target:
                result[group] = idx
                residual_n -= available
            else:
                if self.rank_by == "None":
                    sampled = np.random.choice(idx, size=target, replace=False)
                else:
                    sampled = self._ranked_indices(idx, target)
                result[group] = sampled
                residual_n -= target
                available -= len(sampled)
                eligible.append((group, available))

        # Distribute any remaining
        if residual_n > 0 and eligible:
            total_remaining = sum(extra for _, extra in eligible)
            for group, extra in eligible:
                leftover = np.setdiff1d(
                    group_indices[group], result[group], assume_unique=True
                )
                n_extra = min(
                    round(residual_n * extra / total_remaining),
                    len(leftover),
                    residual_n,
                )
                if self.rank_by == "None":
                    sampled_extra = np.random.choice(
                        leftover, size=n_extra, replace=False
                    )
                else:
                    sampled_extra = self._ranked_indices(leftover, n_extra)
                result[group] = np.concatenate([result[group], sampled_extra])
                residual_n -= n_extra
                if residual_n <= 0:
                    break

        # Return the result
        return result

    def select_indices(self, as_dict: bool = True, equal: bool = True):
        """
        Select observations from each group in the groupby.

        Either selects randomly or ranked by rank_obs_by column.

        Args:
            as_dict: Whether to return the result as a dictionary mapping
                each category in groupby_groups to a list of random
                observation indices. If False, returns a flat list of
                observation indices.
            equal: Whether to allocate observations equally across groups.
                If False, allocates proportionally based on group sizes.

        Returns:
            dict: A dictionary mapping each category in groupby_groups to a
                list of random observation indices.
        """
        if self.groups is None or len(self.groups) == 0:
            if self.n_rows >= len(self.df.index):
                return self.df.index.tolist()
            return np.random.choice(
                self.df.index, self.n_rows, replace=False
            ).tolist()
        group_indices, group_counts, total_n = self._group_and_summarize_rows()
        #
        if self.n_rows >= total_n:
            indices = group_indices.to_dict()
            if not as_dict:
                return np.concatenate(list(indices.values()))
            return indices
        #
        if equal:
            allocated = self._allocate_equal_group_sizes(group_counts)
        else:
            allocated = self._allocate_proportional_group_sizes(
                group_counts, total_n
            )
        inds = self._allocate_indices(group_indices, self.n_rows, allocated)
        #
        if as_dict:
            return inds
        return np.concatenate(list(inds.values()))

    def get_sampled_df(self):
        """
        Select observations from each group in the groupby.

        Either selects randomly or ranked by rank_obs_by column.

        Returns:
            pd.DataFrame: A DataFrame containing the sampled observations.
        """
        sampled_indices = self.select_indices()
        if isinstance(sampled_indices, dict):
            sampled_indices = np.concatenate(list(sampled_indices.values()))
        return self.df.loc[sampled_indices]


def zero_padded_dataframe(
    df,
    groups,
    value_cols=None,
    n_rows=2,
    group_counts=None,
    jitter=0.000001,
    groupby_groups=None,
):
    """
    Ensure that each group in the DataFrame has at least two rows.
    """
    if not groups:
        return df
    if value_cols is None:
        value_cols = df.columns.difference(groups)
    value_cols = value_cols if isinstance(value_cols, list) else [value_cols]
    #
    if group_counts is None:
        # for group in groups:
        #     _column_to_category(df, group)
        group_counts = df.groupby(groups, observed=False).size()
        if groupby_groups is not None:
            group_counts = group_counts[groupby_groups]
    #
    underfilled = group_counts[group_counts < n_rows]
    padding_rows = []
    for key_tuple, count in underfilled.items():
        to_add = n_rows - count
        group_key = dict(zip(groups, key_tuple))
        for _ in range(to_add):
            padding_rows.append(
                {
                    **group_key,
                    **{col: uniform(0, jitter) for col in value_cols},
                }
            )

    # Combine with original
    df = concat([df, DataFrame(padding_rows)], ignore_index=True)
    #
    for group in groups:
        df[group] = df[group].astype(str)

    return df.reset_index(drop=True)
