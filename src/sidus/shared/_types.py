"""This module defines shared types used in ``sidus``.

It includes type aliases that provide a consistent source for internal
reusable typing.
"""

import pathlib
from collections.abc import Mapping
from typing import Any, TypeAlias

import anndata
import dask.array
import dask.dataframe
import geopandas
import numpy  # noqa: ICN001
import xarray

ElementType: TypeAlias = (
    anndata.AnnData
    | xarray.DataArray
    | xarray.DataTree
    | geopandas.GeoDataFrame
    | dask.dataframe.DataFrame
)

SpatialElementType: TypeAlias = (
    xarray.DataArray
    | xarray.DataTree
    | geopandas.GeoDataFrame
    | dask.dataframe.DataFrame
)

ImageElementType: TypeAlias = (
    str | xarray.DataArray | xarray.DataTree | Mapping[str, Any] | list
)
TablesElementType: TypeAlias = str | anndata.AnnData | Mapping[str, Any] | list
ShapesElementType: TypeAlias = (
    str | geopandas.GeoDataFrame | Mapping[str, Any] | list
)
PointsElementType: TypeAlias = (
    str | dask.dataframe.DataFrame | Mapping[str, Any] | list
)

TransformInputTypes: TypeAlias = (
    str | pathlib.Path | numpy.ndarray | dask.array.Array | list | tuple
)

ImageInputTypes: TypeAlias = (
    pathlib.Path
    | str
    | xarray.DataArray
    | xarray.DataTree
    | dask.array.Array
    | numpy.ndarray
)
