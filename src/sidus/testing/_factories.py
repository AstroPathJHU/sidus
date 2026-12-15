"""Configurable factories for generating deterministic test data.

This module provides dataclass configurations and factory functions for creating test
data with controlled variations (shapes, channels, scales, sample sizes, etc.). All
random generation uses a fixed seed for reproducibility.
"""

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Self

import anndata as ad
import awkward as ak
import dask.array as da
import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
from anndata import AnnData
from multiscale_spatial_image import to_multiscale
from scipy.sparse import csr_matrix
from shapely.geometry import Point, Polygon
from spatial_image import to_spatial_image
from spatialdata import SpatialData
from spatialdata.models import Labels2DModel, PointsModel
from spatialdata.transformations import Affine, BaseTransformation, Identity, Sequence
from spatialdata.transformations._utils import _set_transformations
from xarray import DataArray, DataTree

from sidus.shared._constants.pkgconst import MODALITYCONST
from sidus.shared._spatialdata_patch import Bijection, Displacements
from sidus.testing._data import ConfigSettings
from sidus.utils._tables import update_sidus_attrs


def create_axes(ndim: int = 3, dim_names: list[str] | None = None) -> list[dict]:
    """Create OME-ZARR axis metadata.

    Args:
        ndim: Number of dimensions (3 for 2D spatial + channel, 4 for 3D spatial + channel).
        dim_names: Custom dimension names. If None, defaults based on ndim.

    Returns:
        List of axis metadata dictionaries following OME-ZARR format.
    """
    if dim_names is None:
        dim_names = ["c", "y", "x"] if ndim == ConfigSettings.NDIM_2D else ["c", "z", "y", "x"]
    return [
        (
            {"name": name, "type": "channel"}
            if name == "c"
            else {"name": name, "type": "space", "unit": "micrometer"}
        )
        for name in dim_names
    ]


@dataclass
class TransformConfig:
    """Configuration for generating synthetic coordinate transforms.

    Args:
        name: Name for the transform.
        transform_type: Type of transform ("translation", "affine", "displacement").
        seed: Random seed for reproducible data generation.
    """

    name: str = "global"
    transform_type: str = "affine"
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED


def create_transforms(config: TransformConfig) -> dict[str, BaseTransformation]:
    """Create synthetic coordinate transform based on configuration."""
    if config.transform_type == "translation":
        m = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 20.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return {config.name: Affine(m, input_axes=("y", "x"), output_axes=("y", "x"))}
    #
    if config.transform_type == "affine":
        m = np.array([[0.5, 0.2, 10.0], [-0.1, 0.8, 20.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return {config.name: Affine(m, input_axes=("y", "x"), output_axes=("y", "x"))}
    #
    if config.transform_type == "displacement":
        image = create_image(
            ImageConfig(n_channels=2, seed=config.seed, transform={"global": Identity()})
        )
        return {config.name: Displacements(displacements=image)}
    #
    if config.transform_type == "bijection":
        image_fwd = create_image(
            ImageConfig(n_channels=2, seed=config.seed, transform={"global": Identity()})
        )
        image_inv = create_image(
            ImageConfig(n_channels=2, seed=config.seed + 1, transform={"global": Identity()})
        )
        #
        fwd = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -5.0], [0.0, 0.0, 1.0]])
        inv = np.linalg.inv(fwd)
        #
        forward = Sequence(
            [
                image_fwd,
                Affine(fwd, input_axes=("y", "x"), output_axes=("y", "x")),
            ]
        )
        inverse = Sequence(
            [
                Affine(inv, input_axes=("y", "x"), output_axes=("y", "x")),
                image_inv,
            ]
        )
        #
        return {config.name: Bijection(forward=forward, inverse=inverse)}
    #
    msg = f"Unknown transform type: {config.transform_type}"
    raise ValueError(msg)


@dataclass
class ImageConfig:
    """Configuration for generating synthetic spatial images.

    Args:
        shape: Spatial dimensions (height, width) for 2D, or (height, width)
            for 3D with z dimension added separately. Defaults to (512, 512).
        n_channels: Number of channels.
        ndim: Number of dimensions. 3 means 2D image + channel, 4 means 3D image + channel.
        multiscale: If True, return DataTree with multiscale levels. If False, a DataArray.
        scale: Physical scale for spatial dimensions.
        dims: Dimension names. If None, defaults based on ndim.
        channel_names: Names for channels. If None, generates generic names.
        transpose: Transpose the channel dimension to the end.
        transform: Dictionary of transforms to apply to the image. If None, no transform
            is added. An empty dict adds an identity transform (default).
        image_data: Pass the image data to use in as a numpy array.
        as_spatialdata: Return the xarray or return as a SpatialData instance.
        seed: Random seed for reproducible data generation.
    """

    shape: tuple[int, int] = ConfigSettings.DEFAULT_SHAPE
    n_channels: int = 3
    ndim: int = 3
    multiscale: bool = False
    scale: float | None = None
    dims: list[str] | None = None
    channel_names: list[str] | None = None
    transpose: bool = False
    transform: dict | None = field(default_factory=dict)
    image_data: np.ndarray | None = None
    as_spatialdata: bool = False
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED

    def get_config_dims(self) -> list[str]:
        """Determine dimension names based on ndim and transpose settings."""
        if self.dims is not None:
            return self.dims
        dims = ["c", "y", "x"] if self.ndim == ConfigSettings.NDIM_2D else ["c", "z", "y", "x"]
        return [*dims[1:], dims[0]] if self.transpose else dims

    def get_channel_names(self) -> list[str]:
        """Generate channel names if not provided."""
        if self.channel_names is not None:
            return self.channel_names
        return [f"Channel_{i}" for i in range(self.n_channels)]


def create_image(config: ImageConfig) -> DataArray | DataTree | SpatialData:
    """Create a spatial image as DataArray or multiscale DataTree."""
    rng = np.random.default_rng(seed=config.seed)
    shape = (
        (config.n_channels, *config.shape)
        if config.ndim == ConfigSettings.NDIM_2D
        else (config.n_channels, 64, *config.shape)
    )
    #
    image_data = rng.random(shape) if config.image_data is None else config.image_data
    if config.transpose:
        image_data = np.moveaxis(image_data, 0, -1)
    # Create spatial image
    image = to_spatial_image(
        da.from_array(image_data.astype(np.float64), chunks="auto"),
        dims=config.get_config_dims(),
        scale=config.scale,
        c_coords=config.get_channel_names(),
    )
    if config.multiscale:
        image = to_multiscale(image, scale_factors=ConfigSettings.MULTISCALE_FACTORS)
    #
    if config.transform is not None and not config.transpose:  # an empty dict is identity
        _set_transformations(image, config.transform or {"global": Identity()})
    #
    if config.as_spatialdata:
        return SpatialData(images={"test_image": image})
    return image


def create_displacement_field(config: ImageConfig) -> DataArray:
    """Create a displacement field as a DataArray."""
    config.n_channels = 2
    config.dims = ["c", "y", "x"]
    return da.transpose(create_image(config), (1, 2, 0))


@dataclass
class LabelsConfig:
    """Configuration for generating synthetic label images.

    Args:
        shape: Spatial dimensions (height, width).
        label_ids: Distinct nonzero ids. Each cell needs at least 4 pixels a side, or 16
            for ``multiscale`` images, so that every level keeps that surround.
        multiscale: If True, return a :class:`~xarray.DataTree` with multiscale levels.
            If False, return a single :class:`~xarray.DataArray`.
        transform: Transforms keyed by coordinate system. An empty dict maps the label image
            to ``"global"`` by identity (default). If None, no transform is added.
        chunks: Dask chunks of the raster, in any form :func:`~dask.array.from_array` accepts.
        labels_data: The label image raster, in place of the blocks that ``shape`` and
            ``label_ids`` describe.
        as_spatialdata: Return the DataArray or DataTree themselves or return as
            a :class:`~spatialdata.SpatialData` instance (keyed as ``"test_labels"``).
    """

    shape: tuple[int, int] = ConfigSettings.DEFAULT_SHAPE
    label_ids: tuple[int, ...] = (1, 2, 3)
    multiscale: bool = False
    transform: dict[str, BaseTransformation] | None = field(default_factory=dict)
    chunks: int | tuple[int, int] | str = "auto"
    labels_data: np.ndarray | None = None
    as_spatialdata: bool = False


def _place_label_blocks(config: LabelsConfig) -> np.ndarray:
    """Return an ``int32`` raster holding each id as a block; see :class:`~.LabelsConfig`."""
    shape, label_ids = config.shape, config.label_ids
    raster = np.zeros(shape, dtype=np.int32)
    if not label_ids:
        return raster
    #
    n_cols = math.ceil(math.sqrt(len(label_ids)))
    n_rows = math.ceil(len(label_ids) / n_cols)
    cell_y, cell_x = shape[0] // n_rows, shape[1] // n_cols
    #
    inset_y, inset_x = cell_y // 4, cell_x // 4
    for i, label_id in enumerate(label_ids):
        y0, x0 = (i // n_cols) * cell_y, (i % n_cols) * cell_x
        rows = slice(y0 + inset_y, y0 + cell_y - inset_y)
        cols = slice(x0 + inset_x, x0 + cell_x - inset_x)
        raster[rows, cols] = label_id
    return raster


def create_labels(config: LabelsConfig) -> DataArray | DataTree | SpatialData:
    """Create a synthetic 2D label image. Its coordinates are pixel centers."""
    raster = _place_label_blocks(config) if config.labels_data is None else config.labels_data
    labels = Labels2DModel.parse(
        da.from_array(raster, chunks=config.chunks),
        dims=("y", "x"),
        transformations=config.transform,
        scale_factors=ConfigSettings.MULTISCALE_FACTORS if config.multiscale else None,
    )
    if config.transform is None:  # the parser maps to "global" by identity by default
        _set_transformations(labels, {})
    #
    if config.as_spatialdata:
        return SpatialData(labels={"test_labels": labels})
    return labels


@dataclass
class PolygonConfig:
    """Configuration for generating shapes elements.

    Args:
        sampleid: Sample ID to assign to all polygons.
        count: Number of polygons to generate.
        phenotypes: List of phenotype labels to cycle through.
        regions: List of region labels to cycle through.
        seed: Random seed for reproducible data generation.
    """

    sampleid: str = "test"
    count: int = 6
    phenotypes: list[str] | None = None
    regions: list[str] | None = None
    region_id: str = "region"
    score: bool = True
    cols: Mapping[str, Any] = MappingProxyType({})
    offset: float = 0.0
    poly_id: str = "default"
    label: str = "default_id"
    radius: float | None = None
    shape_type: str = "polygon"
    as_spatialdata: bool = False
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED


@dataclass
class CellPolygonConfig(PolygonConfig):
    """Defaults for cell polygon configurations."""

    phenotypes: tuple[str, ...] | None = ("CD8", "Treg", "Tumor", "Macrophage")
    regions: tuple[str, ...] | None = ("tumor", "stroma")
    poly_id: str = "cell"
    label: str = "cell_id"


@dataclass
class SpotPolygonConfig(PolygonConfig):
    """Defaults for spots polygon configurations."""

    poly_id: str = "spot"
    label: str = "spot_id"
    radius: float = 1.0
    shape_type: str = "point"


@dataclass
class AnnotationPolygonConfig(PolygonConfig):
    """Defaults for spots polygon configurations."""

    poly_id: str = "anno"
    label: str = "anno_id"
    region_id: str = "lname"
    regions: tuple[str, ...] = ("tumor", "stroma", "necrosis")


def create_polygons(config: PolygonConfig) -> gpd.GeoDataFrame | SpatialData:
    """Create synthetic polygon geometries with cell metadata."""
    rng = np.random.default_rng(seed=config.seed)
    rng_config = (1 / len(config.sampleid)) + config.offset
    # geometry i sits at column i % 5 and row i // 5 of a grid, jittered in x and y
    grid = np.arange(config.count)
    jitter = rng.uniform(rng_config, 2 * rng_config, size=(config.count, 2))
    corners = np.column_stack([grid % 5, grid // 5]) + jitter
    if config.shape_type == "polygon":  # a unit square from each corner
        geoms = [Polygon([(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]) for x, y in corners]
    else:
        geoms = [Point(x, y) for x, y in corners]
    #
    ids = [f"{config.sampleid}_{config.poly_id}_{i + 1}" for i in range(config.count)]
    gdf = gpd.GeoDataFrame(geometry=geoms, index=pd.Index(ids, name=config.label))
    gdf["sampleid"] = config.sampleid
    #
    if config.radius is not None:
        gdf["radius"] = config.radius
    if config.phenotypes is not None:
        gdf["phenotype"] = rng.choice(config.phenotypes, config.count)
        gdf["immune"] = gdf["phenotype"] != "Tumor"
    if config.score:
        gdf["score"] = rng.random(config.count, dtype=float)
    if config.regions is not None:
        gdf[config.region_id] = rng.choice(config.regions, config.count)
    for name, data in config.cols.items():
        gdf[name] = data
    #
    gdf.attrs = {"transform": {"global": Identity()}}
    return SpatialData(shapes={"test_shapes": gdf}) if config.as_spatialdata else gdf


@dataclass
class PointsConfig:
    """Configuration for generating synthetic polygon geometries.

    The points are generated as a Dask DataFrame with associated metadata.
    The shape of the data is (count, 2) for x and y coordinates, and additional
    columns are added for sample ID, phenotype, annotation, and instance ID.

    Args:
        sampleid: Sample ID to assign to all polygons. Defaults to "test".
        count: Number of polygons to generate. Defaults to 6.
        phenotypes: List of phenotype labels to cycle through. If None, uses
            defaults. Defaults to None.
        feature_key: The column name for the feature key.
        second: An optional metadata column to use.
        annos: The number of unique annotations to generate.
        instance_key: Column name for instance IDs. Defaults to "instance_id".
        cols: Extra columns added to the points before parsing, keyed by column name.
            Each value must have length `count`; typed pandas series keep their dtype.
        npartitions: Number of Dask partitions for the parsed points.
        as_spatialdata: Return as a spatialdata instance or just return the dask DataFrame.
        seed: Random seed for reproducible data generation.
    """

    sampleid: str = "test"
    count: int = 400
    phenotypes: tuple[str, ...] | None = ("CD8", "Treg", "Tumor", "Macrophage")
    feature_key: str = "genes"
    second: str = "genes_anno"
    annos: int = 300
    instance_key: str = "instance_id"
    cols: Mapping[str, Any] = MappingProxyType({})
    npartitions: int = 1
    as_spatialdata: bool = False
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED


def create_points(config: PointsConfig) -> dd.DataFrame | SpatialData:
    """Create synthetic point geometries with associated metadata."""
    rng = np.random.default_rng(seed=config.seed)
    arr = rng.normal(size=(config.count, 2))
    # randomly assign some values from v to the points
    points_assignment0 = rng.integers(0, 10, size=arr.shape[0]).astype(np.int_)
    genes = rng.choice(config.phenotypes, size=arr.shape[0])
    annos = np.tile(np.array(list(map(str, range(config.annos)))), 2)[: config.count]
    annotation = pd.DataFrame(
        {
            config.feature_key: genes,
            config.second: annos,
            config.instance_key: points_assignment0,
            "sampleid": [config.sampleid] * arr.shape[0],
        },
    )
    for name, data in config.cols.items():
        annotation[name] = data
    # a partitioned frame carries its coordinates and a known feature key into parse
    if config.npartitions > 1:
        frame = pd.concat([pd.DataFrame(arr, columns=["x", "y"]), annotation], axis=1)
        frame[config.feature_key] = frame[config.feature_key].astype("category")
        arr, annotation = dd.from_pandas(frame, npartitions=config.npartitions), None
    points = PointsModel.parse(
        arr,
        annotation=annotation,
        feature_key=config.feature_key,
        instance_key=config.instance_key,
    )
    if config.as_spatialdata:
        return SpatialData(points={"test_points": points})
    return points


@dataclass
class AwkArrayConfig:
    """Configuration for generating synthetic Awkward Arrays.

    Each cell holds a list of records with integer fields ``a``, ``b``, and ``c`` (0 to 9)
    and string fields ``x``, ``y``, and ``z`` (``"g"`` to ``"j"``). A record sets up to two
    fields of each kind and leaves the rest ``None``.

    Args:
        count: Number of cells; the last cell holds no records.
        avg_records_per_cell: Mean of the Poisson distribution each cell's record count is
            drawn from.
        axis: The :class:`~anndata.AnnData` axis the array is built for;
            :func:`~.create_anndata` stores it in ``obsm`` under ``"awk"``.
        seed: Random seed for reproducible data generation.
    """

    count: int = 100
    avg_records_per_cell: float = 1
    axis: str = "obs"
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED


def _draw_awkward_record(rng: np.random.Generator) -> dict[str, Any]:
    """Draw one record of :class:`~.AwkArrayConfig`, every field present."""
    numeric, strings = ["a", "b", "c"], ["x", "y", "z"]
    record = dict.fromkeys([*numeric, *strings])
    for name in rng.choice(numeric, size=rng.integers(0, len(numeric)), replace=False):
        record[name] = rng.integers(0, 10)
    for name in rng.choice(strings, size=rng.integers(0, len(strings)), replace=False):
        record[name] = rng.choice(["g", "h", "i", "j"], replace=False)
    return record


def create_awkward_array(config: AwkArrayConfig) -> ak.Array:
    """Create a synthetic Awkward Array with variable-length records per cell."""
    rng = np.random.default_rng(seed=config.seed)
    lengths = rng.poisson(lam=config.avg_records_per_cell, size=config.count)
    cells = [[_draw_awkward_record(rng) for _ in range(length)] for length in lengths[:-1]]
    return ak.Array([*cells, []])  # always include an empty cell for testing


@dataclass
class AnnDataConfig:
    """Configuration for generating synthetic AnnData objects.

    Args:
        sampleid: A sampleid for the AnnData. Added as a column ('sampleid')
            and to the sidus attrs under 'uns' if `with_attrs`.
        count: Number of cells to generate. Defaults to 4.
        n_vars: Number of variables to generate. Defaults to 3.
        regions: Spatial data regions for the AnnData. Added as a column ('region')
            and to the spatialdata attrs uns field.
        instance_key: The key to use for the instance ID. Added as the column name
            for the `instance_ids` and to the spatialdata attrs uns field.
        instance_ids: The instance IDs to use for the AnnData. Should be same length
            as `count`; auto-generated if `None`.
        instance_prefix: The prefix to use for labeling the `instance_ids`; defaults
            as `{sampleid}_cell_`.
        x: Use this for AnnData `X` instead of a random field. Should be shape of `count` by
            `n_vars`.
        as_csr_matrix: Convert the `X` matrix to a CSR (Compressed Sparse Row) matrix.
        layers: Additional layers to use in AnnData; added in addition to the normal raw
            layer. Set as a sequence from 100 to 100 + `count` * `n_vars` if a string.
            If a mapping the values should be the layer of shape `count` by `n_vars`.
        obs_cols: Either a string or list/tuple of column name(s) or a dictionary of column
            names and values for the obs DataFrame. For a string / list / tuple; generates
            column(s) with values as multiples of 5.
        obs_names: Names for the obs index.
        var_cols: Same as `obs_cols` but for the `var` DataFrame.
        var_names: Names for the var index.
        obsm: Override field or mapping of names to fields for `obsm`. A field may be an
            array, an Awkward array, or a `DataFrame` indexed like `obs`.
        varm: Override field or mapping of names to fields for `varm`.
        obsp: Override field or mapping of names to fields for `obsp`.
        varp: Override field or mapping of names to fields for `varp`.
        uns: Override field or mapping of names to fields for `uns`.
        with_attrs: Add the `sidus` attributes to `uns`.
        dtype: The data type for the AnnData. Added as a column in `obs`.
        include_awkward: Whether to include an Awkward array in `obsm` under 'awk'.
        awkward_config: Configuration for the Awkward array.
        as_spatialdata: Return as a spatialdata instance (table named as `{sampleid}_{dtype}`)
            or return the AnnData itself.
        seed: Random seed for reproducible data generation.
    """

    sampleid: str = "test"
    count: int = 4
    n_vars: int = 3
    #
    regions: str = f"{sampleid}_shapes"
    instance_key: str = "cell_id"
    instance_ids: list[str] | list[int] | None = None
    instance_prefix: str = f"{sampleid}_cell_"
    #
    x: np.ndarray | None = None
    as_csr_matrix: bool = False
    layers: str | Mapping[str, np.ndarray] | None = "normalized"
    #
    obs_cols: str | tuple | list | dict[str, list] = "total_counts"
    obs_names: list[str] | None = None
    var_cols: str | tuple | list | dict[str, list] = "var_col"
    var_names: list[str] | None = None
    #
    obsm: Mapping[str, np.ndarray | ak.Array | pd.DataFrame] | None = None
    varm: Mapping[str, np.ndarray | ak.Array] | None = None
    obsp: Mapping[str, np.ndarray | ak.Array] | None = None
    varp: Mapping[str, np.ndarray | ak.Array] | None = None
    uns: Mapping[str, np.ndarray | ak.Array] | None = None
    #
    with_attrs: bool = True
    dtype: str = "rna"
    include_awkward: bool = False
    awkward_config: AwkArrayConfig | None = None
    as_spatialdata: bool = False
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED

    @property
    def x_(self) -> np.ndarray | csr_matrix:
        """Return the x, guard for None."""
        if self.x is None:
            values = np.arange(self.count * self.n_vars).reshape(self.count, self.n_vars)
            return csr_matrix(values) if self.as_csr_matrix else values
        return self.x

    @property
    def layers_(self) -> Mapping[str, np.ndarray]:
        """Return the layers, guard for None."""
        layers = {} if self.layers is None else self.layers
        if not layers or isinstance(layers, Mapping):
            return layers
        return {
            layers: np.arange(100, 100 + self.count * self.n_vars).reshape(
                self.count, self.n_vars
            )
        }

    @property
    def obs_names_(self) -> list[str]:
        """Return the obs_names, guard for None."""
        return (
            [f"obs{i + 1}" for i in range(self.count)]
            if self.obs_names is None
            else self.obs_names
        )

    @property
    def var_names_(self) -> list[str]:
        """Return the var_names, guard for None."""
        if self.var_names is None:
            return [f"var{i + 1}" for i in range(self.n_vars)]
        return self.var_names

    @property
    def instance_ids_(self) -> list[str] | list[int]:
        """Return the instance_ids, guard for None."""
        if self.instance_ids is None:
            return [f"{self.instance_prefix}{i + 1}" for i in range(self.count)]
        return self.instance_ids

    @property
    def obsm_(self) -> Mapping[str, np.ndarray | ak.Array | pd.DataFrame]:
        """Return the obsm, guard for None."""
        return self._shape("embedding", self.obsm, (self.count, 2))

    @property
    def varm_(self) -> Mapping[str, np.ndarray | ak.Array | pd.DataFrame]:
        """Return the varm, guard for None."""
        return self._shape("loadings", self.varm, (self.n_vars, 2))

    @property
    def obsp_(self) -> Mapping[str, np.ndarray | ak.Array | pd.DataFrame]:
        """Return the obsp, guard for None."""
        return self._shape("obsp_matrix", self.obsp, (self.count, self.count))

    @property
    def varp_(self) -> Mapping[str, np.ndarray | ak.Array | pd.DataFrame]:
        """Return the varp, guard for None."""
        return self._shape("varp_matrix", self.varp, (self.n_vars, self.n_vars))

    @property
    def uns_(self) -> Mapping[str, np.ndarray | ak.Array | pd.DataFrame]:
        """Return the uns, guard for None."""
        return self._shape("uns_data", self.uns, (2, 5))

    @staticmethod
    def _shape(
        name: str, array: Any | None, new_shape: tuple
    ) -> Mapping[str, np.ndarray | ak.Array | pd.DataFrame]:
        size = new_shape[0] * new_shape[1]
        return {name: np.arange(size).reshape(new_shape)} if array is None else array


def _set_columns(
    frame: pd.DataFrame, cols: str | tuple | list | dict[str, list] | None, count: int
) -> None:
    """Add the columns ``obs_cols`` or ``var_cols`` of :class:`~.AnnDataConfig` describe."""
    if cols is None:
        return
    if isinstance(cols, str):
        cols = [cols]
    if isinstance(cols, (list, tuple)):
        cols = {col: [i * 5 for i in range(1, count + 1)] for col in cols}
    if not isinstance(cols, dict):
        msg = (
            "Invalid type for column values; should be a string, list/tuple of column "
            f"name(s) or a dictionary of column names to values. Got {type(cols).__name__}."
        )
        raise TypeError(msg)
    for col, vals in cols.items():
        frame[col] = pd.Categorical(vals) if all(isinstance(v, str) for v in vals) else vals


def create_anndata(config: AnnDataConfig) -> AnnData | SpatialData:
    """Create an AnnData instance that owns copies of the config's fields."""
    # AnnData keeps the arrays and mappings it is given and adds `layers[None]` to the mapping
    fields = deepcopy(
        {
            "X": config.x_,
            "layers": config.layers_,
            "obsm": config.obsm_,
            "varm": config.varm_,
            "obsp": config.obsp_,
            "varp": config.varp_,
            "uns": config.uns_,
        }
    )
    table = AnnData(
        obs=pd.DataFrame(index=config.obs_names_),
        var=pd.DataFrame(index=config.var_names_),
        **fields,
    )
    #
    _set_columns(table.var, config.var_cols, config.n_vars)
    _set_columns(table.obs, config.obs_cols, config.count)
    if config.instance_key is not None:
        table.obs[config.instance_key] = pd.Categorical(config.instance_ids_)
    #
    if config.include_awkward:
        if config.awkward_config is None:
            config.awkward_config = AwkArrayConfig(seed=config.seed, count=config.count)
        table.obsm["awk"] = create_awkward_array(config.awkward_config)
    #
    table.obs["regions"] = pd.Categorical([config.regions] * config.count)
    table.uns["spatialdata_attrs"] = {
        "instance_key": config.instance_key,
        "region_key": "regions",
        "region": [config.regions],
    }
    if config.with_attrs:
        update_sidus_attrs(
            table,
            sampleid=config.sampleid,
            datatype=config.dtype,
            modality=MODALITYCONST.VISIUM_MODALITY_ID,
            merged_key=MODALITYCONST.RNA_MERGED_KEY,
        )
    if config.as_spatialdata:
        return SpatialData(tables={f"{config.sampleid}_{config.dtype}": table})
    return table


@dataclass
class SpatialDataConfig:
    """A configuration to build a :class:`~spatialdata.SpatialData` instance.

    :func:`~.create_sdata` builds the table ``{sampleid}_{dtype}``, the shapes
    ``{sampleid}_shapes`` it annotates, and the points ``{sampleid}_points``. Unless
    ``additional_samples`` is set, it adds a table ``dummy`` with obs columns
    ``total_counts``, ``regions``, and ``another_column`` that annotates ``dummy_shapes``, a
    copy of the shapes.

    Args:
        sampleid: Sample identifier of every element built.
        count: Number of shapes and of table rows.
        table_config: The table's config, its ``sampleid``, ``count``, and ``regions``
            replaced. The default table's instance ids are the shapes' ids.
        polygon_config: The shapes' config, its ``sampleid`` and ``count`` replaced;
            :class:`~.CellPolygonConfig` by default.
        points_config: The points' config, its ``sampleid`` replaced; 100 points by default.
        image: An image stored as ``{sampleid}_hires_image`` and ``{sampleid}_lowres_image``,
            or as ``{sampleid}_image`` when ``use_high_low_res`` is False.
        points_table: Add a table ``{sampleid}_points_table`` that annotates the points by
            their ``instance_id`` column.
        with_annotation: Add ``count`` annotation polygons ``{sampleid}_annotations`` with an
            ``lname`` column.
        with_spots: Add ``count`` spots ``{sampleid}_spots`` of radius 1, indexed by
            ``spot_id``.
        use_high_low_res: Store ``image`` under both resolution keys.
        merged_samples: The samples of one merged table named `merged_{dtype}`, built from
            the primary table's config: `count` rows per sample in the order given, each
            sample's cells `{sampleid}_cell_<n>`, every row annotating the primary
            sample's shapes, obs names suffixed `-<position>`, `X` numbered from 0 across
            the samples unless the config sets `x`, and the first sample's `uns`. No table
            when empty.
        additional_samples: Further samples, each built from its own config, whose elements
            take the place of the dummy table and shapes; none of them adds dummy elements.
            An empty list adds no further elements.
    """

    sampleid: str = "test"
    count: int = 4
    #
    table_config: AnnDataConfig | None = None
    polygon_config: PolygonConfig | None = None
    points_config: PointsConfig | None = None
    image: DataArray | DataTree | None = None
    #
    points_table: bool = False
    with_annotation: bool = False
    with_spots: bool = False
    use_high_low_res: bool = True
    merged_samples: tuple[str, ...] = ()
    additional_samples: Self | list[Self] | None = None


def _create_merged_table(config: AnnDataConfig, sampleids: tuple[str, ...]) -> AnnData:
    """Concatenate one table per sample built from ``config``; see `SpatialDataConfig`."""
    size = config.count * config.n_vars
    samples = []
    for position, sampleid in enumerate(sampleids):
        x = config.x
        if x is None:
            x = np.arange(position * size, (position + 1) * size).reshape(
                config.count, config.n_vars
            )
            x = csr_matrix(x) if config.as_csr_matrix else x
        sample_config = replace(
            config,
            sampleid=sampleid,
            instance_ids=None,
            instance_prefix=f"{sampleid}_cell_",
            x=x,
        )
        samples.append(create_anndata(sample_config))
    #
    return ad.concat(samples, index_unique="-", uns_merge="first")


def _create_additional_samples(
    config: SpatialDataConfig, adata_config: AnnDataConfig, polygons: gpd.GeoDataFrame
) -> dict[str, AnnData | gpd.GeoDataFrame | dd.DataFrame | DataArray | DataTree]:
    """Build the elements beside the primary sample's."""
    if config.additional_samples is None:
        dummy = create_anndata(
            replace(
                adata_config,
                sampleid="dummy",
                regions="dummy_shapes",
                obs_cols={
                    "total_counts": [i * 5 for i in range(1, config.count + 1)],
                    "regions": [f"{config.sampleid}_shapes"] * config.count,
                    "another_column": np.arange(config.count, dtype=float),
                },
            )
        )
        return {"dummy": dummy, "dummy_shapes": polygons.copy()}
    #
    samples = config.additional_samples
    samples = [samples] if isinstance(samples, SpatialDataConfig) else samples
    elements = {}
    for sample in samples:
        sdata = create_sdata(replace(sample, additional_samples=[]))
        elements.update({name: element for _, name, element in sdata.gen_elements()})
    return elements


def create_sdata(config: SpatialDataConfig) -> SpatialData:
    """Create a spatialdata instance from a config."""
    polygon_config = config.polygon_config or CellPolygonConfig()
    polygons = create_polygons(
        replace(polygon_config, sampleid=config.sampleid, count=config.count)
    )
    table_config = config.table_config or AnnDataConfig(instance_ids=polygons.index.array)
    adata_config = replace(
        table_config,
        sampleid=config.sampleid,
        count=config.count,
        regions=f"{config.sampleid}_shapes",
    )
    points_config = replace(
        config.points_config or PointsConfig(count=100), sampleid=config.sampleid
    )
    #
    elements = {
        f"{config.sampleid}_{adata_config.dtype}": create_anndata(adata_config),
        f"{config.sampleid}_shapes": polygons,
        f"{config.sampleid}_points": create_points(points_config),
        **_create_additional_samples(config, adata_config, polygons),
    }
    #
    if config.points_table:
        points_table_config = replace(
            adata_config,
            regions=f"{config.sampleid}_points",
            instance_key="instance_id",
            instance_ids=list(range(config.count)),
        )
        elements[f"{config.sampleid}_points_table"] = create_anndata(points_table_config)
    #
    if config.image is not None:
        suffixes = ("hires_image", "lowres_image") if config.use_high_low_res else ("image",)
        elements.update({f"{config.sampleid}_{suffix}": config.image for suffix in suffixes})
    #
    if config.with_annotation:
        elements[f"{config.sampleid}_annotations"] = create_polygons(
            AnnotationPolygonConfig(sampleid=config.sampleid, count=config.count)
        )
    #
    if config.with_spots:
        elements[f"{config.sampleid}_spots"] = create_polygons(
            SpotPolygonConfig(sampleid=config.sampleid, count=config.count)
        )
    #
    if config.merged_samples:
        elements[f"merged_{adata_config.dtype}"] = _create_merged_table(
            adata_config, config.merged_samples
        )
    #
    return SpatialData.init_from_elements(elements)
