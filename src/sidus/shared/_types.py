"""This module defines shared types used in ``sidus``.

It includes type aliases that provide a consistent source for internal
reusable typing.
"""

import pathlib
from collections.abc import Mapping
from typing import Any

import anndata
import dask.array
import dask.dataframe
import geopandas
import numpy  # noqa: ICN001
import xarray

type ElementType = (
    anndata.AnnData
    | xarray.DataArray
    | xarray.DataTree
    | geopandas.GeoDataFrame
    | dask.dataframe.DataFrame
)

type SpatialElementType = (
    xarray.DataArray
    | xarray.DataTree
    | geopandas.GeoDataFrame
    | dask.dataframe.DataFrame
)

type ImageElementType = (
    str | xarray.DataArray | xarray.DataTree | Mapping[str, Any] | list
)
type TablesElementType = str | anndata.AnnData | Mapping[str, Any] | list
type ShapesElementType = (
    str | geopandas.GeoDataFrame | Mapping[str, Any] | list
)
type PointsElementType = (
    str | dask.dataframe.DataFrame | Mapping[str, Any] | list
)

type TransformInputTypes = (
    str | pathlib.Path | numpy.ndarray | dask.array.Array | list | tuple
)

type ImageInputTypes = (
    pathlib.Path
    | str
    | xarray.DataArray
    | xarray.DataTree
    | dask.array.Array
    | numpy.ndarray
)
