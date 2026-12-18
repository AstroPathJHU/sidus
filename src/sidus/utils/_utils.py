"""utilities or common elements used primarily by tools module."""

import os
from collections.abc import Hashable, Mapping, Sequence
from itertools import product
from pathlib import Path
from typing import Any

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
from dask import is_dask_collection
from geopandas import GeoDataFrame, GeoSeries
from numpy.random import MT19937, SeedSequence
from numpy.random import RandomState as NumpyRand
from packaging.version import Version
from pandas.api.types import is_string_dtype
from xarray import DataTree

from sidus.shared._constants import DCONST
from sidus.utils._array_utils import factorize_present


def _get_std_label(label_id: str, label_exten: str) -> str:
    """Return a convenient formatted label that is used for naming new fields.

    Converts to lower case, spaces replaced with "_" and  appended with "_exten".
    """
    clean_label = label_id.lower().strip().replace(" ", DCONST.LABEL_SPACER)
    #
    return DCONST.LABEL_SPACER.join((clean_label, label_exten))


def _get_std_title(s: str) -> str:
    """Return a convenient formatted title for naming things like plots.

    Removes "_" and white space. Also captializes words if they have no capital letters.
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


def _as_2d(arr: float | list | tuple | np.ndarray, dtype: type | None = None) -> np.ndarray:
    """Broadcast a scalar or 1-element input to a length-2 1-D array.

    Args:
        arr: Scalar, 1-element, or 2-element input to broadcast to a
            length-2 1-D array. Inputs already length 2 (or longer) pass
            through unchanged.
        dtype: Desired data type of the output array. If None, the dtype
            is inferred from the input array.
    """
    arr = np.asarray(arr, dtype=dtype)
    return np.repeat(arr, 2) if arr.ndim == 0 or arr.size == 1 else arr


def _is_seq(value: Any) -> bool:
    """Return ``True`` for list-like values with some exceptions.

    Excludes strings, bytes, DataTree and mappings.

    Args:
        value: The value to check.

    Returns:
        ``True`` if the value is a sequence, ``False`` otherwise.
    """
    return isinstance(value, Sequence) and not isinstance(
        value, str | bytes | bytearray | Mapping | DataTree
    )


def _as_list(value: Any, *, allow_none: bool = False) -> list:
    """Normalize input to a list, preserving None as an empty list.

    .. note::

        Numpy arrays are not :class:`~collections.abc.Sequence` instances, so
        an array input is wrapped as a single-element list (``[array]``)
        rather than being unpacked. The same holds for other non-``Sequence``
        containers such as mappings: since the emptiness check requires
        :func:`~._is_seq` to be ``True`` first, an *empty* mapping or ndarray
        is still wrapped as a single item (e.g. ``[{}]``), not returned as ``[]``.
    """
    if value is None or (_is_seq(value) and len(value) == 0):
        return [None] if allow_none else []
    return list(value) if _is_seq(value) else [value]


def _safe_compute(value: da.Array | np.ndarray) -> np.ndarray:
    """Compute the value if it is a Dask collection, otherwise return as is.

    Args:
        value: A Dask array or NumPy array.

    Returns:
        The computed NumPy array if the input was a Dask array, otherwise
        the original NumPy array.
    """
    return value.compute() if is_dask_collection(value) else value


class SeriesUtils:
    """Utility methods for working with pandas, dask, and geopandas Series.

    Args:
        data: A series, or a frame holding the series in column ``col``.
        col: The column to read when ``data`` is a frame.
        dropna: Whether to exclude missing values before counting or collecting
            categories. When ``False``, a missing value counts as one category.
    """

    def __init__(
        self,
        data: pd.DataFrame | dd.DataFrame | GeoDataFrame | pd.Series | dd.Series | GeoSeries,
        col: str | None = None,
        *,
        dropna: bool = False,
    ) -> None:
        self.data = data
        self.col = col
        self.dropna = dropna
        self._series_item: pd.Series | dd.Series | GeoSeries | None = None

    @property
    def _series(self) -> pd.Series | dd.Series | GeoSeries:
        """Return the series corresponding to the column if data is a DataFrame."""
        if self._series_item is not None:
            return self._series_item
        if isinstance(self.data, pd.Series | dd.Series | GeoSeries):
            self._series_item = self.data.dropna() if self.dropna else self.data
            return self._series_item
        if self.col is None or self.col not in self.data.columns:
            msg = (
                f"Invalid column name {self.col}: Column name must be "
                "provided when input is a DataFrame and it must exist."
            )
            raise ValueError(msg)
        self._series_item = (
            self.data[self.col].dropna() if self.dropna else self.data[self.col]
        )
        return self._series_item

    @property
    def is_discrete_dtype(self) -> bool:
        """Check if the series has a discrete dtype."""
        return isinstance(self._series.dtype, pd.CategoricalDtype) or is_string_dtype(
            self._series.dtype
        )

    def _make_categories_known(self) -> pd.Series | GeoSeries | dd.Series:
        """Convert a dask series to known categories if it is categorical and unknown."""
        if (
            is_dask_collection(self._series)
            and isinstance(self._series.dtype, pd.CategoricalDtype)
            and not self._series.cat.known
        ):
            return self._series.cat.as_known()

        return self._series

    def to_category(
        self, categories: list[str | int | float] | None = None, *, as_string: bool = True
    ) -> pd.Series | dd.Series | GeoSeries:
        """Convert the series to a categorical type if not already done.

        Unorder categoricals are sorted alphabetically.

        Args:
            categories: A list of categories to use for the categorical
                type. If series is already categorical, this argument is ignored.
            as_string: If True, convert the series to string before converting to
                categorical. This is useful for non-string types that should be
                treated as discrete values.
        """
        if isinstance(self._series.dtype, pd.CategoricalDtype) and (
            not is_dask_collection(self._series)
            or (is_dask_collection(self._series) and self._series.cat.known)
        ):
            categories = self._series.cat.categories
            if not self._series.cat.ordered:
                return self._series.cat.set_categories(categories.sort_values())
            return self._series
        #
        series = self._series.astype(str) if as_string else self._series
        categories = (
            list(map(str, categories)) if as_string and categories is not None else categories
        )
        #
        return (
            series.astype("category")
            if categories is None
            else series.astype(pd.CategoricalDtype(categories))
        )

    def unique_categories(self, limit: int | None = None) -> list[str | int | float]:
        """Return the unique values of the series in category order, computed once.

        Categorical series follow their declared category order; other series sort by
        value with missing values last. A dask series reads at most `limit` unique
        values, so its result is complete only when fewer than `limit` come back.
        """
        unique = self._series.unique()
        if limit is not None and is_dask_collection(unique):
            unique = unique.head(limit, npartitions=-1, compute=False)
        return pd.Index(_safe_compute(unique)).sort_values().tolist()

    def _is_discrete_from_dtype(
        self, *, return_n: bool, return_categories: bool
    ) -> (
        bool
        | tuple[bool, int]
        | tuple[bool, list[str | int | float]]
        | tuple[bool, int, list[str | int | float]]
    ):
        """Check if the series is discrete based on its dtype.

        Always returns the actual number of unique values and categories since the
        data type is predefined or is a string.
        """
        if not return_n and not return_categories:
            return self.is_discrete_dtype
        if not return_categories:
            return True, int(_safe_compute(self._series.nunique(dropna=False)))
        categories = self.unique_categories()
        return (True, len(categories), categories) if return_n else (True, categories)

    def _categories_and_count_from_nunique(
        self, nunique: int, *, return_categories: bool
    ) -> tuple[list[str | int | float] | None, int]:
        """Return the unique categories, if discrete and requested, and their count.

        Checks if the series is discrete based on its number of unique values.

        Args:
            nunique: The maximum number of unique values to consider the series
                as discrete.
            return_categories: If True, return the unique categories if the series
                is discrete.

        Returns:
            A tuple containing the unique categories (if requested) and the
            number of unique values in the series. For a dask series the number of
            unqiue values is capped at the nunique argument.
        """
        if not is_dask_collection(self._series):
            count = int(self._series.nunique(dropna=False))
            categories = (
                self.unique_categories() if count < nunique and return_categories else None
            )
            return categories, count
        #
        categories = self.unique_categories(limit=nunique)
        return categories, len(categories)

    def _is_discrete_from_nunique(
        self, nunique: int, *, return_n: bool, return_categories: bool
    ) -> (
        bool
        | tuple[bool, int]
        | tuple[bool, list[str | int | float]]
        | tuple[bool, int, list[str | int | float]]
    ):
        """Check if the series is discrete based on its number of unique values."""
        categories, count = self._categories_and_count_from_nunique(
            nunique, return_categories=return_categories
        )
        discrete = count < nunique
        if not return_n and not return_categories:
            return discrete
        if return_n and return_categories:
            return (discrete, count, categories if discrete else None)
        return (discrete, count) if return_n else (discrete, categories if discrete else None)

    def is_discrete(
        self, nunique: int = 50, *, return_n: bool = False, return_categories: bool = False
    ) -> (
        bool
        | tuple[bool, int]
        | tuple[bool, list[str | int | float]]
        | tuple[bool, int, list[str | int | float]]
    ):
        """Determine if the series contains discrete values.

        A series is considered discrete if it is categorical, string, or has a
        small number of unique values (less than nunique).

        For a dask series, the number of unique values (n) and categories are capped at the
        nunique argument. The actual number of unique values may be larger than nunique if
        continuous. The categories are returned only if the series is considered discrete
        (n < nunique), in the order of :meth:`~.SeriesUtils.unique_categories`.
        """
        if self.is_discrete_dtype:
            return self._is_discrete_from_dtype(
                return_n=return_n, return_categories=return_categories
            )
        return self._is_discrete_from_nunique(
            nunique=nunique, return_n=return_n, return_categories=return_categories
        )


def _series_to_category(
    series: pd.DataFrame | pd.Series,
    col: str | None = None,
    categories: list[str | int | float] | None = None,
    *,
    as_string: bool = True,
) -> pd.Series:
    """Convert a series to category if not already done."""
    return SeriesUtils(series, col).to_category(categories, as_string=as_string)


def _column_to_category(
    df: pd.DataFrame,
    col: str | None = None,
    categories: list[str | int | float] | None = None,
    *,
    as_string: bool = True,
) -> None:
    """Convert a data frame column to category if not already done."""
    df[col] = _series_to_category(df, col, categories, as_string=as_string)


def _is_discrete(
    series: pd.DataFrame | pd.Series | dd.DataFrame | dd.Series,
    nunique: int = 50,
    col: str | None = None,
    *,
    return_n: bool = False,
    return_categories: bool = False,
    dropna: bool = False,
) -> (
    bool
    | tuple[bool, int]
    | tuple[bool, list[str | int | float]]
    | tuple[bool, int, list[str | int | float]]
):
    """Determine if a pandas or dask series contains discrete values.

    A column is considered discrete if it is categorical, string, or has a
    small number of unique values. With `dropna`, missing values are excluded
    before counting; otherwise a missing value counts as one category.

    See :meth:`.SeriesUtils.is_discrete` for the return forms.
    """
    return SeriesUtils(series, col, dropna=dropna).is_discrete(
        nunique=nunique, return_n=return_n, return_categories=return_categories
    )


def _unique_categories(
    series: pd.DataFrame | pd.Series | dd.DataFrame | dd.Series,
    col: str | None = None,
    *,
    dropna: bool = False,
    limit: int | None = None,
) -> list[str | int | float]:
    """Return the unique values of a pandas or dask series in category order.

    See :meth:`.SeriesUtils.unique_categories` for the ordering and the `limit` cap.
    """
    return SeriesUtils(series, col, dropna=dropna).unique_categories(limit)


def nullable_dtype(dtype: Any) -> pd.BooleanDtype | pd.Int64Dtype | pd.UInt64Dtype | None:
    """Return the nullable dtype a boolean or integer column takes to hold a missing entry.

    A boolean column becomes :class:`~pandas.BooleanDtype`, an unsigned 64-bit column
    :class:`~pandas.UInt64Dtype`, and any other integer column :class:`~pandas.Int64Dtype`, so
    its values stay exact where a missing entry would otherwise make it float. Any other
    dtype holds a missing entry as it is, and gives ``None``.
    """
    if pd.api.types.is_bool_dtype(dtype):
        return pd.BooleanDtype()
    if dtype in (np.dtype(np.uint64), pd.UInt64Dtype()):
        return pd.UInt64Dtype()
    return pd.Int64Dtype() if pd.api.types.is_integer_dtype(dtype) else None


def mask_nullable(
    values: pd.Series | dd.Series, missing: pd.Series | dd.Series | np.ndarray
) -> pd.Series | dd.Series:
    """Return the series ``values`` missing where ``missing`` is ``True``, lazy on dask.

    An integer or boolean series takes its :func:`~.nullable_dtype` first, so the values it
    keeps stay exact.
    """
    nullable = nullable_dtype(values.dtype)
    values = values if nullable is None else values.astype(nullable)
    return values.mask(missing)


def _relation_values(values: Any, rows: np.ndarray) -> Any:
    """Return one key's values at ``rows``, in a dtype holding a missing value when masked."""
    if isinstance(values, pd.Series):
        return values.array[rows]
    if not (np.ma.isMaskedArray(values) and np.ma.is_masked(values)):
        return values[rows]
    taken = np.ma.getdata(values)[rows]
    nullable = nullable_dtype(taken.dtype)
    return taken if nullable is None else pd.array(taken, dtype=nullable)


def _pack_key_codes(keys: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return each row's packed code over ``keys`` and whether its every key is present.

    Two present rows share a packed code exactly when they hold the same value of each key.
    """
    n_rows = len(keys[0])
    packed, size = np.zeros(n_rows, dtype=np.int64), 1
    present = np.ones(n_rows, dtype=bool)
    for values in keys:
        key_codes, uniques = factorize_present(values)
        if size * len(uniques) > np.iinfo(np.int64).max:
            # renumber the running code densely so the next key packs without overflow
            packed, seen = pd.factorize(packed)
            size = len(seen)
        present &= key_codes >= 0
        # a missing key packs as code 0 on a row that is not present
        np.maximum(key_codes, 0, out=key_codes)
        packed *= len(uniques)
        packed += key_codes
        # free this key's codes before the next key is factorized
        del key_codes
        size *= len(uniques)
    return packed, present


def _first_rows(numbered: np.ndarray) -> np.ndarray:
    """Return the position of each group's first row in the first-seen codes ``numbered``.

    First-seen codes rise by one exactly at each group's first row.
    """
    return np.flatnonzero(np.diff(np.maximum.accumulate(numbered), prepend=-1) > 0)


def number_groups(keys: Mapping[Hashable, Any]) -> tuple[np.ndarray, pd.DataFrame]:
    """Number the groups the key values form, in first-seen order over observed categories.

    A key that arrives as a series is grouped by its values.

    Args:
        keys: Each key's values by output label, one value per row.

    Returns:
        Each row's group code, ``-1`` for a row with any key missing, and the key relation, one
        row per group in code order, each key column in its source dtype and categories. A
        boolean or integer key with a masked entry takes its :func:`~.nullable_dtype`.
    """
    packed, present = _pack_key_codes(list(keys.values()))
    # every row is numbered when every key is present, so the packed codes need no cut
    numbered, _ = pd.factorize(packed if present.all() else packed[present])
    del packed
    first = np.flatnonzero(present)[_first_rows(numbered)]
    codes = np.full(len(present), -1, dtype=np.intp)
    codes[present] = numbered
    relation = {label: _relation_values(values, first) for label, values in keys.items()}
    return codes, pd.DataFrame(relation)


def _get_index_name(data: pd.DataFrame | dd.DataFrame | GeoDataFrame) -> list[str]:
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
            f"Invalid keyword arguments {list(kwargs.keys())!r} for {cls.__name__}. "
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
    seed: int = 0,
) -> pd.DataFrame:
    """Ensure that each group in the dataframe has at least `n_rows` rows.

    Groups with fewer than `n_rows` observations are padded with synthetic
    rows whose `value_cols` are small random jitter values near zero, so
    downstream group-wise statistics (e.g. those relying on a minimum group
    size) remain well-defined.

    Args:
        df: The dataframe to pad.
        groups: The column(s) defining the groups.
        value_cols: The columns to fill with jitter values on padding rows.
            If None, uses every column in `df` not in `groups`.
        n_rows: The minimum number of rows required per group.
        group_counts: Precomputed per-group row counts, indexed like
            `df.groupby(groups).size()`. If None, computed from `df` (and
            restricted to `groupby_groups`, if given).
        jitter: Upper bound for the ``Uniform(0, jitter)`` values sampled
            for each padding row's `value_cols`.
        groupby_groups: The subset of groups to consider when computing
            `group_counts` from `df`. Ignored when `group_counts` is given.
        seed: Seed for the random generator used to sample jitter values.

    Returns:
        `df` unchanged if no group is underfilled. Otherwise, `df` with
        padding rows appended: the index is reset and the `groups` columns
        are cast to `str` (on both original and padding rows), unlike the
        unchanged-`df` path where dtypes are left untouched.
    """
    if not groups:
        return df
    if value_cols is None:
        value_cols = list(df.columns.difference(groups))
    value_cols = value_cols if isinstance(value_cols, list) else [value_cols]
    #
    if group_counts is None:
        group_counts = df.groupby(groups, observed=False).size()
        if groupby_groups is not None:
            group_counts = group_counts[groupby_groups]
    #
    underfilled = group_counts[group_counts < n_rows]
    padding_rows = []
    rng = np.random.default_rng(seed)
    for key, count in underfilled.items():
        to_add = n_rows - count
        group_key_id = key if isinstance(key, tuple) else (key,)
        group_key = dict(zip(groups, group_key_id, strict=True))
        for _ in range(to_add):
            padding_row = {
                **group_key,
                **{col: rng.uniform(0, jitter) for col in value_cols},
            }
            padding_rows.append(padding_row)

    if not padding_rows:
        return df

    # Combine with original
    df = pd.concat([df, pd.DataFrame(padding_rows)], ignore_index=True)
    #
    for group in groups:
        df[group] = df[group].astype(str)

    return df.reset_index(drop=True)


class StratifiedSampler:
    """Stratify sample a dataframe.

    Args:
        df: The dataframe object containing observations.
        groups: The column or columns to stratify by.
        n_rows: The total number of observations to sample.
        rank_by: Column name to rank observations by.
        groupby_groups: Specific groups to sample from in the groupby column.
            By default, all unique values in the groupby column will be used.
        seed: Seed for the random generator used when sampling.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        groups: str | list | None = None,
        n_rows: int = 1000,
        rank_by: str = "None",
        groupby_groups: Mapping[str, list] | list | None = None,
        seed: int = 0,
    ) -> None:

        self.df = df
        self.groups = [groups] if isinstance(groups, str) else groups
        self.n_rows = n_rows
        self.rank_by = rank_by
        self.groupby_groups = self.__validate_groupby_groups(groupby_groups)
        self.group_sizes = None
        self._rng = np.random.default_rng(seed)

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
            missing = [group for group in self.groups if group not in groupby_groups]
            if missing:
                msg = f"groupby_groups mapping is missing group(s): {missing!r}."
                raise ValueError(msg)
            groupby_groups = [groupby_groups[group] for group in self.groups]
        #
        if not isinstance(groupby_groups, list):
            msg = "groupby_groups must be a list, dict, or None."
            raise TypeError(msg)
        #
        if len(self.groups) == 1 and not isinstance(groupby_groups[0], list):
            groupby_groups = [groupby_groups]
        #
        if len(groupby_groups) != len(self.groups):
            msg = "If groupby_groups is a list, it must match the number of groups."
            raise ValueError(msg)
        #
        coerced_groups = []
        for i, group in enumerate(self.groups):
            target_dtype = self.df[group].dtype
            if isinstance(target_dtype, pd.CategoricalDtype):
                target_dtype = self.df[group].cat.categories.dtype
            coerced_groups.append(
                pd.Series(groupby_groups[i]).astype(dtype=target_dtype).tolist()
            )
        #
        if len(self.groups) == 1:
            return coerced_groups[0]
        return list(product(*coerced_groups))

    def _group_and_summarize_rows(self) -> tuple[pd.Series, pd.Series, int]:
        """Group the observations by groupby column and summarize the data."""
        # Get the indices for each group. Compare keys as tuples so a
        # single-column groupby (scalar keys) and a multi-column groupby
        # (tuple keys) are handled consistently across pandas versions.
        grouping = self.df.groupby(self.groups, observed=False)[self.groups]
        wanted = {key if isinstance(key, tuple) else (key,) for key in self.groupby_groups}
        sizes = grouping.size()
        existing = [
            key for key in sizes.index if (key if isinstance(key, tuple) else (key,)) in wanted
        ]
        self.group_sizes = sizes[existing]
        #
        if not existing:
            return pd.Series(dtype=object), pd.Series(dtype=int), 0
        #
        # `.indices` returns positions (not labels) and, unlike `.groups`,
        # does not warn about future scalar/tuple key changes for
        # single-column groupings; translate positions back to index labels.
        # With `observed=False`, `sizes.index` (and therefore `existing`) is
        # the full categorical cross product, but `.indices` only has
        # entries for combinations actually present in `self.df`; map
        # unobserved combinations to an empty array instead of raising.
        positions = grouping.indices
        idx_values = self.df.index.to_numpy()
        empty = idx_values[:0]
        group_indices = pd.Series(
            {
                key: idx_values[positions[key]] if key in positions else empty
                for key in existing
            },
            index=self.group_sizes.index,
        )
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
    ) -> dict[Any, np.ndarray] | np.ndarray | list:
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
