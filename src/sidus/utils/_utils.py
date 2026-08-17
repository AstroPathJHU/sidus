"""utilities or common elements used primarily by tools module."""

import os
from collections.abc import Mapping, Sequence
from itertools import product
from pathlib import Path
from random import uniform
from typing import Any

import dask.dataframe as dd
import numpy as np
import pandas as pd
from dask import is_dask_collection
from geopandas import GeoDataFrame
from numpy.random import MT19937, SeedSequence
from numpy.random import RandomState as NumpyRand
from packaging.version import Version
from pandas.api.types import is_string_dtype
from xarray import DataTree

from sidus.shared._constants import DCONST


def _is_mapping(value: Any) -> bool:
    """Return True if the input is a mapping, excludes DataTree."""
    return isinstance(value, Mapping) and not isinstance(value, DataTree)


def _is_seq(value: Any) -> bool:
    """Return ``True`` for list-like values with some exceptions.

    Excludes strings, bytes, DataTree and mappings.

    Args:
        value: The value to check.

    Returns:
        bool: ``True`` if the value is a sequence, ``False`` otherwise.
    """
    return isinstance(value, Sequence) and not isinstance(
        value, str | bytes | bytearray | Mapping | DataTree
    )


def _join_list(*args, sep: str = DCONST.LABEL_SPACER) -> str:
    """Join a list of strings with a separator."""
    return sep.join(str(arg) for arg in args if arg is not None)


def _as_list(value: Any, *, allow_none: bool = False) -> list:
    """Normalize input to a list, preserving None as an empty list."""
    if value is None or len(value) == 0:
        if allow_none:
            return [None]
        return []
    if isinstance(value, list | tuple):
        return list(value)
    return [value]


def _merge_dicts(*dicts: Mapping[str, Any]) -> dict[str, Any]:
    """Merge multiple dictionaries, gives precedence to later ones.

    Used to merge dictionaries which may contain empty or None values
    and should be ignored in the merge. Later dictionaries take precedence
    over earlier ones.

    Args:
        *dicts: A variable number of dictionaries to merge.

    Returns:
        A single dictionary containing the merged key-value pairs from all
        input dictionaries, with precedence given to later dictionaries.

    Examples:
        >>> dict1 = {"a": 1, "b": None}
        >>> dict2 = {"b": 2, "c": 3}
        >>> _merge_dicts(dict1, dict2)
        {'a': 1, 'b': 2, 'c': 3}
    """
    out = {}
    #
    for config in dicts:
        if not config:
            continue
        for key, value in config.items():
            if value is not None:
                out[key] = value  # noqa: PERF403
    return out


def _get_std_label(label_id: str, label_exten: str) -> str:
    """Return a convenient formatted label that is used for naming new fields.

    Converts to lower case, spaces replaced with "_" and
    appended with "_exten".
    """
    clean_label = label_id.lower().strip().replace(" ", DCONST.LABEL_SPACER)
    #
    return DCONST.LABEL_SPACER.join((clean_label, label_exten))


def _get_std_title(s: str) -> str:
    """Return a convenient formatted title for naming things like plots.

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


def _series_to_category(series: pd.DataFrame | pd.Series, col: str | None = None) -> pd.Series:
    """Convert a series to category if not already done."""
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0] if col is None else series[col]
    if not isinstance(series.dtype, pd.CategoricalDtype):
        return series.astype(str).astype("category")
    return series


def _column_to_category(df: pd.DataFrame, col: str | None = None) -> None:
    """Convert a data frame columne to category if not already done."""
    if col in df.columns and not isinstance(df[col].dtype, pd.CategoricalDtype):
        df[col] = df[col].astype(str).astype("category")


def _is_discrete(
    series: pd.DataFrame | pd.Series | dd.DataFrame | dd.Series,
    nunique: int = 50,
    col: str | None = None,
) -> bool:
    """Determine if a pandas or dask series contains discrete values.

    A column is considered discrete if it is categorical, string, or has a
    small number of unique values.
    """
    if isinstance(series, (pd.DataFrame, dd.DataFrame)):
        series = series.iloc[:, 0] if col is None else series[col]
    #
    if isinstance(series.dtype, pd.CategoricalDtype) or is_string_dtype(series):
        return True
    #
    n_unique = series.nunique()
    if is_dask_collection(n_unique):
        n_unique = n_unique.compute()
    #
    return bool(n_unique < nunique)


def _categorical_col_to_df(
    df: pd.DataFrame,
    series: pd.DataFrame | pd.Series | np.ndarray,
    nunique: int = 50,
    col_name: str = "color",
) -> None:
    """Add a column to a DataFrame and type as category if discrete.

    Args:
        df: The DataFrame containing the column.
        series: The series or ndarray to add as a column.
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
) -> dict[str, Any]:
    """Update a dictionary with defaults from another dictionary.

    Args:
        input_dict: The dictionary to update.
        default_dict: The dictionary containing default values.

    Returns:
        A new dictionary with updated values.
    """
    default_dict.update({k: input_dict[k] for k in input_dict.keys() & default_dict.keys()})
    return default_dict


def _as_2d(arr: float | list | tuple | np.ndarray, dtype: type | None = None) -> np.ndarray:
    """Broadcast scalar/1D to 2D-length int array.

    Args:
        arr: Input array to be converted to 2D-length integer array.
        dtype: Desired data type of the output array. If None, the data type
            will be inferred from the input array.
    """
    arr = np.asarray(arr, dtype=dtype)
    if arr.ndim == 0 or arr.size == 1:
        return np.repeat(arr, 2)
    return arr


def _parse_dataclass_fields(
    cls: type,
    kwargs: Mapping[str, Any],
    extra: str | list[str] | None = None,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Helper to parse dataclass fields from kwargs.

    This assigns recognized dataclass fields directly and collects unrecognized
    values into a separate kwargs mapping.

    Args:
        cls: The dataclass class to parse fields for.
        kwargs: The input keyword arguments to parse.
        strict: If True, raises an error for unrecognized fields. If False,
            unrecognized fields are collected into a 'kwargs' field.
        extra: Optional; a string or list of strings representing
            keys that should be treated as extra fields. These keys will be
            included in the returned dictionary as if they were part of the dataclass.

    Returns:
        A dictionary containing the parsed dataclass fields and any
        unrecognized fields (if strict is False).

    Raises:
        ValueError: If strict is True and unrecognized fields are found in
            kwargs.
    """
    kwargs = dict(kwargs)
    kwargs_kwargs = kwargs.pop("kwargs", {})
    kwargs = {**kwargs, **kwargs_kwargs}
    #
    if hasattr(cls, "__dataclass_fields__"):
        flds = cls.__dataclass_fields__
    elif hasattr(cls, "model_fields"):
        flds = cls.model_fields
    else:
        msg = f"Class {cls.__name__} is not a dataclass or Pydantic model."
        raise TypeError(msg)
    #
    if extra is not None:
        extra = [extra] if isinstance(extra, str) else extra
        flds = [*flds, *extra]
    #
    fld_kwargs = {f: kwargs.pop(f) for f in flds if f in kwargs}
    #
    if not strict:
        if "kwargs" in fld_kwargs:
            fld_kwargs["kwargs"].update(kwargs)
        else:
            fld_kwargs["kwargs"] = kwargs
    elif kwargs:
        msg = (
            f"Invalid filter keys {list(kwargs.keys())!r} for {cls.__name__}. "
            f"Expected keyword arguments for: {flds!r}."
        )
        raise ValueError(msg)
    #
    return fld_kwargs


def zero_padded_dataframe(
    df: pd.DataFrame,
    groups: list[str],
    value_cols: list[str] | None = None,
    n_rows: int = 2,
    group_counts: pd.Series | None = None,
    jitter: float = 0.000001,
    groupby_groups: list[str] | None = None,
) -> pd.DataFrame:
    """Ensure that each group in the dataframe has at least two rows."""
    if not groups:
        return df
    if value_cols is None:
        value_cols = df.columns.difference(groups)
    value_cols = value_cols if isinstance(value_cols, list) else [value_cols]
    #
    if group_counts is None:
        group_counts = df.groupby(groups, observed=False).size()
        if groupby_groups is not None:
            group_counts = group_counts[groupby_groups]
    #
    underfilled = group_counts[group_counts < n_rows]
    padding_rows = []
    for key_tuple, count in underfilled.items():
        to_add = n_rows - count
        group_key = dict(zip(groups, key_tuple, strict=True))
        for _ in range(to_add):
            padding_row = {
                **group_key,
                **{col: uniform(0, jitter) for col in value_cols},
            }
            padding_rows.append(padding_row)

    # Combine with original
    df = pd.concat([df, pd.DataFrame(padding_rows)], ignore_index=True)
    #
    for group in groups:
        df[group] = df[group].astype(str)

    return df.reset_index(drop=True)


def _get_index_name(data: dd.DataFrame | GeoDataFrame) -> list[str]:
    """Get the index names for an element.

    Args:
        data: The input data, which can be a Dask DataFrame or a GeoDataFrame.

    Returns:
        A list of index names. If the input is a Dask DataFrame, it returns
        a list containing the name of the index. If the input is a
        GeoDataFrame, it returns a list of all index names.
    """
    idxs = data.index
    names = [idxs.name] if isinstance(data, dd.DataFrame) else idxs.names
    return [name for name in names if name is not None]


class StratifiedSampler:
    """Stratify sample a dataframe.

    Args:
        df: The dataframe object containing observations.
        groupby: The column or columns to stratify by.
        n_rows: The total number of observations to sample.
        rank_by: Column name to rank observations by.
        groupby_groups: Specific groups to sample from in the groupby column.
            By default, all unique values in the groupby column will be used.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        groups: str | list | None = None,
        n_rows: int = 1000,
        rank_by: str = "None",
        groupby_groups: Mapping[str, list] | list | None = None,
    ) -> None:

        self.df = df
        self.groups = [groups] if isinstance(groups, str) else groups
        self.n_rows = n_rows
        self.rank_by = rank_by
        self.groupby_groups = self.__validate_groupby_groups(groupby_groups)
        self.group_sizes = None
        self._rng = np.random.default_rng()

    def __validate_groupby_groups(
        self, groupby_groups: Mapping[str, list] | list | None
    ) -> list | None:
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
            msg = "groupby_groups must be a list, dict, or None."
            raise TypeError(msg)
        #
        if len(self.groups) == 1 and not isinstance(groupby_groups[0], list):
            groupby_groups = [groupby_groups]
        #
        for i, group in enumerate(self.groups):
            target_dtype = self.df[group].dtype
            if isinstance(target_dtype, pd.CategoricalDtype):
                target_dtype = self.df[group].cat.categories.dtype
            groupby_groups[i] = (
                pd.Series(groupby_groups[i]).astype(dtype=target_dtype).tolist()
            )
        #
        if len(groupby_groups) != len(self.groups):
            msg = "If groupby_groups is a list, it must match the number of groups."
            raise ValueError(msg)
        #
        if len(self.groups) == 1:
            return groupby_groups[0]
        return list(product(*groupby_groups))

    def _group_and_summarize_rows(self) -> tuple[dict, pd.Series, int]:
        """Group the observations by groupby column and summarize the data."""
        # Get the indices for each group
        grouping = self.df.groupby(self.groups, observed=False)[self.groups]
        existing = [g for g in grouping.groups if g in self.groupby_groups]
        self.group_sizes = grouping.size()[existing]
        group_indices = grouping.apply(lambda g: g.index.to_numpy())[existing]
        group_counts = group_indices.apply(len)
        #
        return group_indices, group_counts, group_counts.sum()

    def _allocate_equal_group_sizes(self, group_counts: pd.Series) -> pd.Series:
        """Allocate observations group sizes equally."""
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

    def _allocate_proportional_group_sizes(
        self, group_counts: pd.Series, total_n: int
    ) -> pd.Series:
        """Allocate observations group sizes."""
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

    def _ranked_indices(self, indices: np.ndarray, size: int) -> np.ndarray:
        """Selects observation indices based on ranking by a column."""
        return self.df[self.rank_by][indices].nlargest(size).index.to_numpy()

    def _allocate_indices(
        self, group_indices: dict[str, np.ndarray], residual_n: int, allocated: pd.Series
    ) -> dict[str, np.ndarray]:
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
                    sampled = self._rng.choice(idx, size=target, replace=False)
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
                    sampled_extra = self._rng.choice(leftover, size=n_extra, replace=False)
                else:
                    sampled_extra = self._ranked_indices(leftover, n_extra)
                result[group] = np.concatenate([result[group], sampled_extra])
                residual_n -= n_extra
                if residual_n <= 0:
                    break

        # Return the result
        return result

    def select_indices(
        self, *, as_dict: bool = True, equal: bool = True
    ) -> dict[str, np.ndarray] | list:
        """Select observations from each group in the groupby.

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
            return self._rng.choice(self.df.index, self.n_rows, replace=False).tolist()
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
            allocated = self._allocate_proportional_group_sizes(group_counts, total_n)
        inds = self._allocate_indices(group_indices, self.n_rows, allocated)
        #
        if as_dict:
            return inds
        return np.concatenate(list(inds.values()))

    def get_sampled_df(self) -> pd.DataFrame:
        """Select observations from each group in the groupby.

        Either selects randomly or ranked by rank_obs_by column.

        Returns:
            A dataframe containing the sampled observations.
        """
        sampled_indices = self.select_indices()
        if isinstance(sampled_indices, dict):
            sampled_indices = np.concatenate(list(sampled_indices.values()))
        return self.df.loc[sampled_indices]


class RUtils:
    """class for utilties in setting up an R environ in Python."""

    @staticmethod
    def setup_r_home(r_path: str | None = None, r_version: str | None = None) -> None:
        """Set up the R_HOME in os enivron."""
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
            r_version = f"R-{r_version}" if not r_version.startswith("R-") else r_version
            if Path(r_path, r_version).exists():
                os.environ["R_HOME"] = str(r_version)
                return
            r_version_error_msg = (
                f"R version {r_version} not found in {r_path}. "
                "Please check the version and path, or set R_HOME manually."
            )
            raise ValueError(r_version_error_msg)
        #
        valid_versions = [
            (file_path, Version(file_path.name.replace("R-", "")))
            for file_path in Path(r_path).iterdir()
            if file_path.is_dir() and file_path.name.startswith("R-")
        ]
        #
        if not valid_versions:
            r_valid_msg = (
                f"No valid R installation found in {r_path}. "
                "Please check the path or set R_HOME manually."
            )
            raise ValueError(r_valid_msg)
        # Get the directory with the highest version
        os.environ["R_HOME"] = str(max(valid_versions, key=lambda x: x[1])[0])

    @staticmethod
    def r_string_from_kwargs(**kwargs) -> str:
        """Create an argument string from input arguments for R."""
        kwargs_str = []
        for k, v in kwargs.items():
            if isinstance(v, list):
                val = "','".join(v)
                val = f"c('{val}')"
            else:
                val = v

            kwargs_str.append(f"{k.replace('_', '.')}={val}")
        return ", ".join(kwargs_str)

    @staticmethod
    def install_seurat() -> None:
        """Install `Seurat` in an R environment.

        Checks if the packages are already installed before installing.
        Also installs `BiocManager` and `glmGamPoi`.
        """
        # pylint: disable=import-outside-toplevel
        import rpy2.robjects.packages as rpackages  # noqa: PLC0415
        from rpy2.robjects.vectors import StrVector  # noqa: PLC0415

        utils = rpackages.importr("utils")
        utils.chooseCRANmirror(ind=1)
        packnames = ("BiocManager", "Seurat")
        names_to_install = [x for x in packnames if not rpackages.isinstalled(x)]

        #
        if len(names_to_install) > 0:
            utils.install_packages(StrVector(names_to_install))
        #
        if not rpackages.isinstalled("glmGamPoi"):
            bioc = rpackages.importr("BiocManager")
            bioc.install("glmGamPoi")


class RandomState(NumpyRand):
    """A subclass to avoid a igraph / scanpy bug."""

    def getrandbits(self, k: int) -> int:
        """Create a new bound and run super."""
        return super().tomaxint() & ((1 << k) - 1)

    def randint(self, lo: int, hi: int) -> int:
        """Create a new bound and run super."""
        return super().randint(lo, hi + 1)


SIDUSRAND = RandomState(MT19937(SeedSequence(0)))
