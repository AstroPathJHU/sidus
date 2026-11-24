"""This module defines shared types used in ``sidus``.

It includes type aliases that provide a consistent source for internal
reusable typing.
"""

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

import anndata
import awkward
import dask.array
import dask.dataframe
import geopandas
import matplotlib.colors
import matplotlib.typing
import numpy  # noqa: ICN001
import pandas  # noqa: ICN001
import xarray

# Re-exported for backwards compatibility. The definitions live in
# ``sidus.shared._enums`` so that backend-neutral modules can import them
# without the array/storage dependencies this module carries.

BBoxInputType: TypeAlias = (
    dict[str, float | tuple[float, float]]
    | tuple[float, float, float, float]
    | tuple[float, float, float, float, float, float]
)

type ColorInputType = (
    str
    | Sequence[matplotlib.typing.ColorType | numpy.ndarray]
    | numpy.ndarray
    | pandas.DataFrame
    | Mapping[str | int | float, matplotlib.typing.ColorType | numpy.ndarray]
    | matplotlib.colors.Colormap
)


ElementType: TypeAlias = (
    anndata.AnnData
    | xarray.DataArray
    | xarray.DataTree
    | geopandas.GeoDataFrame
    | dask.dataframe.DataFrame
)

ImageElementType: TypeAlias = (
    str | xarray.DataArray | xarray.DataTree | Mapping[str, Any] | list
)

ImageInputTypes: TypeAlias = (
    pathlib.Path | str | xarray.DataArray | xarray.DataTree | dask.array.Array | numpy.ndarray
)

SpatialElementType: TypeAlias = (
    xarray.DataArray | xarray.DataTree | geopandas.GeoDataFrame | dask.dataframe.DataFrame
)

ShapesElementType: TypeAlias = str | geopandas.GeoDataFrame | Mapping[str, Any] | list

TablesElementType: TypeAlias = str | anndata.AnnData | Mapping[str, Any] | list

TransformInputTypes: TypeAlias = (
    str | pathlib.Path | numpy.ndarray | dask.array.Array | list | tuple
)

PointsElementType: TypeAlias = str | dask.dataframe.DataFrame | Mapping[str, Any] | list

QueryResultType: TypeAlias = (
    xarray.DataArray
    | xarray.DataTree
    | geopandas.GeoDataFrame
    | dask.dataframe.DataFrame
    | numpy.ndarray
    | pandas.Series
    | pandas.DataFrame
    | awkward.Array
    | anndata.AnnData
    | None
)
