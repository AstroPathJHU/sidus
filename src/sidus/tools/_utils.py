"""utilies or common elements used primarily by tools module"""

from collections.abc import Mapping
from itertools import product
import os
from typing import Optional, Union, Any
from pathlib import Path
from random import uniform

import numpy as np
from numpy.random import (
    MT19937,
    SeedSequence,
    RandomState as NumpyRand,
)
from packaging.version import Version
from pandas import DataFrame, CategoricalDtype, Series, concat
from pandas.api.types import is_string_dtype
from xarray import DataArray

from sidus.shared._constants import DCONST


def _join_list(*args, sep: str = DCONST.LABEL_SPACER):
    """Join a list of strings with a separator."""
    return sep.join(str(arg) for arg in args if arg is not None)


def _as_list(value, allow_none: bool = False):
    """Normalize input to a list, preserving None as an empty list."""
    if value is None:
        if allow_none:
            return [None]
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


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

    # A column is considered discrete if it's categorical, string,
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


def _as_2d(
    arr: Union[int, float, list, tuple, np.ndarray], dtype=None
) -> np.ndarray:
    """
    Broadcast scalar/1D to 2D-length int array.

    Args:
        arr: Input array to be converted to 2D-length integer array.
    """
    arr = np.asarray(arr, dtype=dtype)
    if arr.ndim == 0 or arr.size == 1:
        return np.repeat(arr, 2)
    return arr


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


class ImageProperties:
    """
    Class to hold image properties.

    Args:
        spacing: The spacing of the image (tuple of two floats).
        origin: The origin of the image.
        direction: The direction of the image (2x2 matrix).
        ndim: The number of dimensions (default is 2).
    """

    def __init__(self, spacing=None, origin=None, direction=None, ndim=2):
        self.ndim = ndim
        self.spacing = spacing
        self.origin = origin
        self.direction = direction

    def __repr__(self):
        return (
            "ImageProperties(\n"
            f"  ndim={self.ndim},\n"
            f"  spacing={self.spacing},\n"
            f"  origin={self.origin},\n"
            f"  direction={self.direction}\n)"
        )

    @classmethod
    def from_affine(cls, affine, zooms=None, ndim=2, origin=None):
        """
        Create ImageProperties from an affine matrix.

        Args:
            affine: The affine matrix.
            zooms: Optional zooms to verify spacing against.
            ndim: The number of dimensions (default is 2).
        """
        _affine = affine[:3, :3]
        spacing = np.array([np.linalg.norm(_affine[:, i]) for i in range(3)])
        spacing = np.where(spacing > 0, spacing, 1.0).tolist()
        #
        if zooms is not None:
            for i in range(3):
                if not np.isclose(spacing[i], zooms[i]):
                    raise ValueError(
                        f"Extracted spacing {spacing[i]} does not "
                        f"match header zooms {zooms[i]} along dimension {i}"
                    )
        #
        direction = _affine / np.array(spacing)[:, np.newaxis]
        #
        if origin is None:
            if affine.shape == (3, 3):
                origin = np.zeros(3).tolist()
            else:
                origin = affine[:3, 3].tolist()
        #
        return cls(spacing, origin, direction, ndim)

    @classmethod
    def from_ras_affine(cls, affine, zooms=None, ndim=2):
        """
        Create ImageProperties from a RAS affine matrix.

        First, convert an index, RAS affine to index, LPS
        Done by left-multiplying diag([-1,-1,1,1]).

        Args:
            affine: The RAS affine matrix.
            zooms: Optional zooms to verify spacing against.
            ndim: The number of dimensions (default is 2).
        """
        lps_affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine
        return cls.from_affine(lps_affine, zooms, ndim)

    @classmethod
    def from_spatial_image(cls, image: DataArray):
        """
        Create ImageProperties from spatial image.

        Args:
            image: The spatial image.
        """
        origin = (image.y.values[0], image.x.values[0])
        spacing = (image.y.values[1] - origin[0], image.x.values[1] - origin[1])
        #
        if np.allclose(np.array(origin), np.array([0.0, 0.0])):
            origin = (0.5, 0.5)
        return cls(spacing, origin)

    @property
    def spacing(self) -> np.ndarray:
        """Get the spacing of the image."""
        return self.__spacing

    @spacing.setter
    def spacing(self, value):
        self.__spacing = self.__parse_input_to_array(
            value, default=[1.0] * self.ndim, element_name="Spacing"
        )

    @property
    def origin(self) -> np.ndarray:
        """Get the origin of the image."""
        return self.__origin

    @origin.setter
    def origin(self, value):
        self.__origin = self.__parse_input_to_array(
            value, default=[0.0] * self.ndim, element_name="Origin"
        )

    @property
    def direction(self) -> np.ndarray:
        """Get the direction of the image."""
        return self.__direction

    @direction.setter
    def direction(self, value):
        if value is None:
            value = np.eye(self.ndim)
        #
        if isinstance(value, (list, tuple)):
            value = np.array(value)
        #
        if (
            not isinstance(value, np.ndarray)
            or value.shape[0] < self.ndim
            or value.shape[1] < self.ndim
        ):
            raise ValueError(
                "Direction must be None, a numpy array, list, or tuple with "
                "shape at least (ndim, ndim)."
            )
        self.__direction = value[: self.ndim, : self.ndim]

    @property
    def as_dict(self) -> dict:
        """
        Get the image properties as a dictionary.
        """
        return {
            "spacing": self.spacing.tolist(),
            "origin": self.origin.tolist(),
            "direction": self.direction.tolist(),
        }

    @property
    def affine(self) -> np.ndarray:
        """
        Get the affine matrix from the image properties.
        """
        affine = np.eye(self.ndim + 1)
        for i in range(self.ndim + 1):
            for j in range(self.ndim + 1):
                affine[i, j] = self.direction[i][j] * self.spacing[j]
            # affine[i, self.ndim] = self.origin[i]
        return affine

    def __parse_input_to_array(
        self, value, default, element_name, dtype=np.float64
    ):
        """
        Parse input value to a list of length ndim.
        """
        if value is None:
            return default
        #
        if (
            not isinstance(value, (tuple, list, np.ndarray))
            or len(value) < self.ndim
        ):
            raise ValueError(
                f"{element_name} must be None, a numpy array, list, or tuple "
                f"of at least ndim ({self.ndim}) elements."
            )
        #
        return np.asarray(value, dtype=dtype)[: self.ndim]
