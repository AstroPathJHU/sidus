"""Configurable factories for generating deterministic test data.

This module provides dataclass configurations and factory functions for
creating test data with controlled variations (shapes, channels, scales,
sample sizes, etc.). All random generation uses a fixed seed for
reproducibility.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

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
from spatialdata.models import PointsModel
from spatialdata.transformations import Affine, BaseTransformation, Identity, Sequence
from spatialdata.transformations._utils import _set_transformations
from xarray import DataArray, DataTree

from sidus.shared._constants.pkgconst import MODALITYCONST
from sidus.shared._spatialdata_patch import Bijection, Displacements
from sidus.utils._tables import update_sidus_attrs
from tests._data import AstroPathTestData, ConfigSettings, TransformsTestData


def materialize_mergeconfig_file(data_path: Path) -> None:
    """A mergeconfig file for testing."""
    mergeconfig = AstroPathTestData.MERGECONFIG
    #
    batch_path = data_path / "Batch" / "MergeConfig_01.csv"
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    mergeconfig.to_csv(batch_path, index=False)


def create_axes(ndim: int = 3, dim_names: list[str] | None = None) -> list[dict]:
    """Create OME-ZARR axis metadata.

    Args:
        ndim: Number of dimensions (3 for 2D spatial + channel, 4 for 3D
            spatial + channel). Defaults to 3.
        dim_names: Custom dimension names. If None, defaults based on ndim.
            Defaults to None.

    Returns:
        List of axis metadata dictionaries following OME-ZARR format.
    """
    if dim_names is None:
        dim_names = ["c", "y", "x"] if ndim == 3 else ["c", "z", "y", "x"]

    axes = []
    for name in dim_names:
        if name == "c":
            axes.append({"name": name, "type": "channel"})
        else:
            axes.append({"name": name, "type": "space", "unit": "micrometer"})

    return axes


@dataclass
class ImageConfig:
    """Configuration for generating synthetic spatial images.

    Attributes:
        shape: Spatial dimensions (height, width) for 2D, or (height, width)
            for 3D with z dimension added separately. Defaults to (512, 512).
        n_channels: Number of channels. Defaults to 3.
        ndim: Number of dimensions. 3 means 2D image + channel, 4 means 3D
            image + channel. Defaults to 3.
        multiscale: If True, return DataTree with multiscale levels.
            If False, return single DataArray. Defaults to False.
        scale: Physical scale for spatial dimensions. Defaults to None.
        dims: Dimension names. If None, defaults based on ndim. Defaults to
            None.
        channel_names: Names for channels. If None, generates generic names.
            Defaults to None.
        seed: Random seed for reproducible data generation. Defaults to 42.
    """

    shape: tuple[int, int] = ConfigSettings.DEFAULT_SHAPE
    n_channels: int = 3
    ndim: int = 3
    multiscale: bool = False
    scale: float | None = None
    dims: list[str] | None = None
    channel_names: list[str] | None = None
    transpose: bool = False
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED
    transform: dict | None = field(default_factory=dict)
    #
    image_data: np.ndarray | None = None

    def get_config_dims(self) -> list[str]:
        """Determine dimension names based on ndim and transpose settings."""
        if self.dims is not None:
            return self.dims
        if self.ndim == 3:
            if self.transpose:
                return ["y", "x", "c"]
            return ["c", "y", "x"]
        if self.transpose:
            return ["z", "y", "x", "c"]
        return ["c", "z", "y", "x"]

    def get_channel_names(self) -> list[str]:
        """Generate channel names if not provided."""
        if self.channel_names is not None:
            return self.channel_names
        return [f"Channel_{i}" for i in range(self.n_channels)]

    def get_transform(self) -> dict | None:
        """Return the transform dictionary, defaulting to identity if not set."""
        if self.transform is None:  # set to None does not add transform
            return None
        if not self.transform:  # empty dict means it was not set (add identity)
            return {"global": Identity()}
        return self.transform  # return default


def create_image(config: ImageConfig) -> DataArray | DataTree:
    """Create a synthetic spatial image as DataArray or multiscale DataTree.

    Args:
        config: Configuration specifying shape, channels, dimensions,
            multiscale, etc.

    Returns:
        Single-scale DataArray if config.multiscale=False, else multiscale
        DataTree.
    """
    rng = np.random.default_rng(seed=config.seed)
    # Build shape
    #
    if config.ndim == 3:
        # 2D spatial + channel
        shape = (config.n_channels, config.shape[0], config.shape[1])
    else:
        # 3D spatial + channel (add z dimension)
        shape = (config.n_channels, 64, config.shape[0], config.shape[1])
    # Generate random image data
    image_data = rng.random(shape) if config.image_data is None else config.image_data
    #
    if config.transpose:
        image_data = np.moveaxis(image_data, 0, -1)
    image_data = da.from_array(image_data.astype(np.float64), chunks="auto")
    # Create spatial image
    image = to_spatial_image(
        image_data,
        dims=config.get_config_dims(),
        scale=config.scale,
        c_coords=config.get_channel_names(),
    )
    if config.multiscale:
        image = to_multiscale(image, scale_factors=ConfigSettings.MULTISCALE_FACTORS)
    #
    if config.get_transform() is not None and not config.transpose:
        _set_transformations(image, config.get_transform())
    #
    return image


def create_displacement_field(config: ImageConfig) -> DataArray:
    """Create a synthetic displacement field as a DataArray.

    Args:
        config: Configuration specifying shape, channels, dimensions,
            multiscale, etc.

    Returns:
        DataArray representing the displacement field.
    """
    config.n_channels = 2
    config.dims = ["c", "y", "x"]
    #
    image = create_image(config)
    return da.transpose(image, (1, 2, 0))


@dataclass
class PolygonConfig:
    """Configuration for generating synthetic polygon geometries.

    Attributes:
        count: Number of polygons to generate. Defaults to 6.
        seed: Random seed for reproducible data generation. Defaults to 42.
        sampleid: Sample ID to assign to all polygons. Defaults to "test".
        phenotypes: List of phenotype labels to cycle through. If None, uses
            defaults. Defaults to None.
        regions: List of region labels to cycle through. If None, uses
            defaults. Defaults to None.
    """

    count: int = 6
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED
    sampleid: str = "test"
    phenotypes: list[str] | None = None
    regions: list[str] | None = None
    region_id: str = "region"
    cols: Mapping[str, Any] = MappingProxyType({})
    offset: float = 0.0
    poly_id: str = "default"
    label: str = "default_id"
    radius: float | None = None
    shape_type: str = "polygon"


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


def create_polygons(config: PolygonConfig) -> gpd.GeoDataFrame:
    """Create synthetic polygon geometries with cell metadata.

    Args:
        config: Configuration specifying count, seed, and metadata.
        offset: Offset for randomization.

    Returns:
        GeoDataFrame with geometry column and cell metadata columns.
    """
    rng = np.random.default_rng(seed=config.seed)
    rng_config = (1 / len(config.sampleid)) + config.offset
    #
    records = []
    for i in range(config.count):
        # Generate random coordinates for polygon corners
        x_base = i % 5
        y_base = i // 5
        x_offset = x_base + rng.uniform(rng_config, 2 * rng_config)
        y_offset = y_base + rng.uniform(rng_config, 2 * rng_config)

        if config.shape_type == "polygon":
            # Create a simple square polygon
            coords = [
                (x_offset, y_offset),
                (x_offset + 1, y_offset),
                (x_offset + 1, y_offset + 1),
                (x_offset, y_offset + 1),
            ]
            geom = Polygon(coords)
        else:
            geom = Point(x_offset, y_offset)

        records.append(
            {
                config.label: f"{config.sampleid}_{config.poly_id}_{i + 1}",
                "geometry": geom,
            }
        )

    gdf = gpd.GeoDataFrame(records, geometry="geometry").set_index(config.label)
    gdf.index.name = config.label
    #
    gdf["sampleid"] = config.sampleid
    #
    if config.radius is not None:
        gdf["radius"] = config.radius
    if config.phenotypes is not None:
        gdf["phenotype"] = rng.choice(config.phenotypes, config.count)
        gdf["immune"] = gdf["phenotype"] != "Tumor"
    if config.regions is not None:
        gdf[config.region_id] = rng.choice(config.regions, config.count)
    for name, data in config.cols.items():
        gdf[name] = data
    #
    gdf.attrs = {"transform": {"global": Identity()}}
    return gdf


@dataclass
class TransformConfig:
    """Configuration for generating synthetic coordinate transforms.

    Attributes:
        transform_type: Type of transform ("translation", "affine",
            "displacement"). Defaults to "affine".
        seed: Random seed for reproducible data generation. Defaults to 42.
    """

    transform_type: str = "affine"
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED
    name: str = "global"


def create_transforms(config: TransformConfig) -> dict[str, BaseTransformation]:
    """Create synthetic coordinate transform based on configuration.

    Args:
        config: Configuration specifying transform type and seed.

    Returns:
        Coordinate transformation object following spatialdata format.
    """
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
class OMETransformConfig:
    """Configuration for generating synthetic coordinate transforms.

    Attributes:
        transform_type: Type of transform ("displacement", "affine",
            "bijection"). Defaults to "affine".
        seed: Random seed for reproducible data generation. Defaults to 42.
    """

    transform_type: str = "affine"
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED


def create_ome_transforms(config: OMETransformConfig) -> dict:
    """Create synthetic coordinate transform metadata.

    Args:
        config: Configuration specifying transform type and seed.

    Returns:
        Dictionary with transform metadata following OME-ZARR format.
    """
    if config.transform_type == "affine":
        return TransformsTestData.AFFINE

    if config.transform_type == "displacement":
        return TransformsTestData.DISPLACEMENTS

    if config.transform_type == "bijection":
        return TransformsTestData.BIJECTION

    msg = f"Unknown transform type: {config.transform_type}"
    raise ValueError(msg)


@dataclass
class PointsConfig:
    """Configuration for generating synthetic polygon geometries.

    The points are generated as a Dask DataFrame with associated metadata.
    The shape of the data is (count, 2) for x and y coordinates, and additional
    columns are added for sample ID, phenotype, annotation, and instance ID.

    Args:
        count: Number of polygons to generate. Defaults to 6.
        seed: Random seed for reproducible data generation. Defaults to 42.
        sampleid: Sample ID to assign to all polygons. Defaults to "test".
        phenotypes: List of phenotype labels to cycle through. If None, uses
            defaults. Defaults to None.
        regions: List of region labels to cycle through. If None, uses
            defaults. Defaults to None.
        annos: Number of unique annotations to generate. Defaults to 300.
        instance_key: Column name for instance IDs. Defaults to "instance_id".
    """

    count: int = 400
    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED
    sampleid: str = "test"
    phenotypes: tuple[str, ...] | None = ("CD8", "Treg", "Tumor", "Macrophage")
    feature_key: str = "genes"
    second: str = "genes_anno"
    annos: int = 300
    instance_key: str = "instance_id"


def create_points(config: PointsConfig) -> dd.DataFrame:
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
    return PointsModel.parse(
        arr,
        annotation=annotation,
        feature_key=config.feature_key,
        instance_key=config.instance_key,
    )


@dataclass
class AwkArrayConfig:
    """Configuration for generating synthetic Awkward Arrays.

    Attributes:
        seed: Random seed for reproducible data generation. Defaults to 42.
        n_cells: Number of cells to generate. Defaults to 100.
        avg_records_per_cell: Average number of records per cell. Defaults to 10.
        axis: defaults to 'obs' and is put in the 'obsm' field.
    """

    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED
    n_cells: int = 100
    avg_records_per_cell: int = 1
    axis: str = "obs"


def _normalize_ak_array(_var, variables):
    ak_data = dict.fromkeys(variables)
    ak_data.update(_var)
    return ak_data


def create_awkward_array(config: AwkArrayConfig) -> ak.Array:
    """Create a synthetic Awkward Array with variable-length records per cell.

    Args:
        config: Configuration specifying seed, number of cells, and average
            records per cell.

    Returns:
        Awkward Array with variable-length records per cell.
    """
    rng = np.random.default_rng(seed=config.seed)
    # Generate random lengths for each cell based on a Poisson distribution
    lengths = rng.poisson(lam=config.avg_records_per_cell, size=config.n_cells)

    # random levels of variables in each record
    variables = ["a", "b", "c"]
    string_variables = ["x", "y", "z"]
    string_options = ["g", "h", "i", "j"]

    # Generate random data for each record
    data = []
    for length in lengths[:-1]:
        cell = []
        for _ in range(length):
            record = {
                v: rng.integers(0, 10)
                for v in rng.choice(
                    variables, size=rng.integers(0, len(variables)), replace=False
                )
            }
            record2 = {
                v: rng.choice(string_options, replace=False)
                for v in rng.choice(
                    string_variables,
                    size=rng.integers(0, len(string_variables)),
                    replace=False,
                )
            }
            cell.append({**record, **record2})
        data.append(cell)
    data.append([])  # always include an empty cell for testing
    #
    return ak.Array(
        [
            [_normalize_ak_array(_var, [*variables, *string_variables]) for _var in cell_var]
            for cell_var in data
        ]
    )


@dataclass
class AnnDataConfig:
    """Configuration for generating synthetic AnnData objects.

    Attributes:
        seed: Random seed for reproducible data generation. Defaults to 42.
        n_cells: Number of cells to generate. Defaults to 100.
        obs_cols: Column names and values for the obs DataFrame. If a string is
            provided, generates a single column with values as multiples of 5.
            If a dictionary is provided, uses the keys as column names and the
            values as lists of values. Defaults to "obs_col".
        sampleid: Sample ID to assign to all cells. Defaults to "test".
    """

    seed: int = ConfigSettings.DEFAULT_RANDOM_SEED
    n_cells: int = 4
    n_vars: int = 3

    sampleid: str = "test"
    regions: str = f"{sampleid}_shapes"
    instance_key: str = "cell_id"
    instance_ids: list[str] | list[int] | None = None
    instance_prefix: str = f"{sampleid}_cell_"
    #
    x: np.ndarray | None = None
    layers: str | Mapping[str, np.ndarray] | None = "normalized"
    as_csr_matrix: bool = False
    #
    obs_cols: str | tuple | list | dict[str, list] = "total_counts"
    obs_names: list[str] | None = None
    var_cols: str | tuple | list | dict[str, list] = "var_col"
    var_names: list[str] | None = None
    #
    obsm: Mapping[str, np.ndarray | ak.Array] | None = None
    varm: Mapping[str, np.ndarray | ak.Array] | None = None
    obsp: Mapping[str, np.ndarray | ak.Array] | None = None
    varp: Mapping[str, np.ndarray | ak.Array] | None = None
    uns: Mapping[str, np.ndarray | ak.Array] | None = None
    #
    with_attrs: bool = True
    dtype: str = "rna"
    include_awkward: bool = False
    awkward_config: AwkArrayConfig | None = None
    #

    def __post_init__(self):
        #
        if self.x is None:
            values = np.arange(self.n_cells * self.n_vars).reshape(self.n_cells, self.n_vars)
            self.x = csr_matrix(values) if self.as_csr_matrix else values
        self.layers = self.get_layers(self.layers, self.n_cells, self.n_vars)
        #
        if self.obs_names is None:
            self.obs_names = [f"obs{i + 1}" for i in range(self.n_cells)]
        if self.obsm is None:
            self.obsm = {"embedding": np.arange(2 * self.n_cells).reshape(self.n_cells, 2)}
        if self.obsp is None:
            self.obsp = {
                "obsp_matrix": np.arange(self.n_cells**2).reshape(self.n_cells, self.n_cells)
            }
        #
        if self.var_names is None:
            self.var_names = [f"var{i + 1}" for i in range(self.n_vars)]
        if self.varm is None:
            self.varm = {"loadings": np.arange(2 * self.n_vars).reshape(self.n_vars, 2)}
        if self.varp is None:
            self.varp = {
                "varp_matrix": np.arange(self.n_vars**2).reshape(self.n_vars, self.n_vars)
            }
        if self.uns is None:
            self.uns = {"uns_data": np.arange(10).reshape(2, 5)}

    @staticmethod
    def get_layers(
        layers: str | Mapping[str, np.ndarray] | None, n_cells: int, n_vars: int
    ) -> dict:
        """Get the layers configuration for the AnnData object."""
        if layers is None:
            return {}
        if isinstance(layers, str):
            return {layers: np.arange(100, 100 + n_cells * n_vars).reshape(n_cells, n_vars)}
        #
        return {
            k: np.arange(
                100 + i * n_cells * n_vars,
                100 + (i + 1) * n_cells * n_vars,
            ).reshape()
            for i, (k, v) in enumerate(layers.items())
        }

    def _get_col_values(self, n_cells, cols) -> dict[str, list]:
        """Generate values for obs columns based on configuration."""
        if isinstance(cols, str):
            return {cols: [i * 5 for i in range(1, n_cells + 1)]}
        if isinstance(cols, (list, tuple)):
            return {col: [i * 5 for i in range(1, n_cells + 1)] for col in cols}
        if isinstance(cols, dict):
            return cols
        msg = "invalid type for obs_cols"
        raise ValueError(msg)

    def get_col_values(self, table: AnnData, element: str) -> None:
        """Generate values for obs or var columns based on configuration."""
        cols = self.obs_cols if element == "obs" else self.var_cols
        n_cells = self.n_cells if element == "obs" else self.n_vars
        #
        if cols is None:
            return
        #
        col_values = self._get_col_values(n_cells, cols)
        for col, vals in col_values.items():
            if element == "var":
                table.var[col] = (
                    pd.Categorical(vals) if all(isinstance(v, str) for v in vals) else vals
                )
            else:
                table.obs[col] = (
                    pd.Categorical(vals) if all(isinstance(v, str) for v in vals) else vals
                )

    def get_instance_keys(self, table: AnnData) -> None:
        """Generate instance keys for obs based on configuration."""
        if self.instance_key is None:
            return
        if self.instance_ids is not None:
            table.obs[self.instance_key] = pd.Categorical(self.instance_ids)
        else:
            table.obs[self.instance_key] = pd.Categorical(
                [f"{self.instance_prefix}{i + 1}" for i in range(self.n_cells)]
            )


def create_anndata(config: AnnDataConfig) -> AnnData:
    """Create a synthetic AnnData object.

    Args:
        config: Configuration specifying the parameters for the synthetic data.

    Returns:
        Synthetic AnnData object.
    """
    table = AnnData(
        X=config.x,
        obs=pd.DataFrame(index=config.obs_names),
        var=pd.DataFrame(index=config.var_names),
        layers=config.layers,
        obsm=config.obsm,
        varm=config.varm,
        obsp=config.obsp,
        varp=config.varp,
        uns=config.uns,
    )
    #
    config.get_col_values(table, "var")
    config.get_col_values(table, "obs")
    config.get_instance_keys(table)
    #
    if config.include_awkward:
        if config.awkward_config is None:
            config.awkward_config = AwkArrayConfig(seed=config.seed, n_cells=config.n_cells)
        awk_array = create_awkward_array(config.awkward_config)
        table.obsm["awk"] = awk_array
    #
    table.obs["regions"] = pd.Categorical([config.regions] * config.n_cells)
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
    return table


def copy_and_update_anndata(
    original: AnnData, config: AnnDataConfig, *, drop_instance_key: bool = True
) -> AnnData:
    """Create a copy of an existing AnnData object with specified changes.

    Args:
        original: The original AnnData object to copy.
        config: Configuration specifying the parameters for the new synthetic data.
        drop_instance_key: Whether to drop the instance key from the new table.

    Returns:
        A new AnnData object with the specified changes.
    """
    new_table = original.copy()
    #
    if drop_instance_key:
        old_instance_key = new_table.uns["spatialdata_attrs"]["instance_key"]
        new_table.obs = new_table.obs.drop(columns=[old_instance_key])
    instance_ids = (
        config.instance_ids
        if config.instance_ids is not None
        else [f"{config.instance_prefix}_{i + 1}" for i in range(config.n_cells)]
    )
    new_table.obs[config.instance_key] = pd.Categorical(instance_ids)
    #
    new_table.obs["regions"] = pd.Categorical([config.regions] * config.n_cells)
    new_table.uns["spatialdata_attrs"] = {
        "instance_key": config.instance_key,
        "region_key": "regions",
        "region": [config.regions],
    }
    #
    if config.with_attrs:
        update_sidus_attrs(
            new_table,
            sampleid=config.sampleid,
            datatype=config.dtype,
            modality=MODALITYCONST.VISIUM_MODALITY_ID,
            merged_key=MODALITYCONST.RNA_MERGED_KEY,
            force=True,
        )
    return new_table


@dataclass
class SpatialDataConfig:
    """A configuration to build a spatial data instance.

    This config is used with create_sdata to build a SpatialData instance with the
    following structure:
        - One table with n_cells rows, containing specified obs_cols (default is
          "total_counts").
        - One mock table with the same number of rows and an additional column.
          "another_column" that is pointed to the "dummy_shapes" region.
        - One polygon shape GeoDataFrame with n_cells geometries.
          The default columns are "sampleid", "cell_id", "phenotype", "immune", "region",
          "geometry".
        - A points Dask DataFrame with n_cells points, which can be used
            for testing point-based analyses. Has the columns
            "sampleid", "cell_id", "genes", "genes_anno", "instance_id", "x", "y".
        - Optional image data if provided.
        - Optional table annotating the points element, when `points_table` is True.

    Args:
        image: Optional image data to include in the SpatialData.
        sampleid: Sample identifier for the data.
        dtype: Data type for the table (default is "rna").
        obs_cols: Column(s) to include in the table's obs. Can be a string or a
            mapping of column names to values.
        with_attrs: If True, update the SpatialData with sidus attributes.
        n_cells: Number of cells (rows) in the table.
        n_extra_samples: Number of extra samples to create in the polygon
            shape and the table.
        include_awkward: If True, include an awkward array in the table's obsm.
        points_table: If True, add one extra table named
            "<sampleid>_points_table" that annotates the points element via
            its "instance_id" column (region "<sampleid>_points").
        with_annotation: If True, add an extra shapes element named
            "<sampleid>_annotations" with polygon geometries and an "lname"
            column.
        with_spots: If True, add an extra shapes element named
            "<sampleid>_spots" with point geometries and "radius" and
            "spot_id" columns.
    """

    image: DataArray | DataTree | None = None
    sampleid: str = "test"
    dtype: str = "rna"
    obs_cols: str | Mapping[str, list] = "total_counts"
    with_attrs: bool = True
    n_cells: int = 4
    n_extra_samples: int = 1
    include_awkward: bool = False
    points_table: bool = False
    with_annotation: bool = False
    with_spots: bool = False


def create_sdata(config: SpatialDataConfig) -> SpatialData:
    """Create a spatialdata instance from a config."""
    polygon_config = pd.concat(
        [
            create_polygons(
                CellPolygonConfig(sampleid=sample, count=config.n_cells, offset=float(i))
            )
            for i, sample in enumerate(
                [config.sampleid] + [f"S_{i + 1}" for i in range(config.n_extra_samples)]
            )
        ]
    )
    points_config = create_points(PointsConfig(sampleid=config.sampleid, count=100))
    #
    instance_ids = polygon_config.query("sampleid == @config.sampleid").index
    #
    table = create_anndata(
        AnnDataConfig(
            sampleid=config.sampleid,
            dtype=config.dtype,
            obs_cols=config.obs_cols,
            n_cells=config.n_cells,
            instance_ids=instance_ids.array,
            with_attrs=config.with_attrs,
            include_awkward=config.include_awkward,
            regions=f"{config.sampleid}_shapes",
        )
    )
    #
    dummy = create_anndata(
        AnnDataConfig(
            sampleid="dummy",
            dtype=config.dtype,
            obs_cols={
                "total_counts": [i * 5 for i in range(1, config.n_cells + 1)],
                "regions": [f"{config.sampleid}_shapes"] * config.n_cells,
                "another_column": np.arange(config.n_cells, dtype=float),
            },
            n_cells=config.n_cells,
            instance_ids=instance_ids.array,
            with_attrs=config.with_attrs,
            regions="dummy_shapes",
            include_awkward=config.include_awkward,
        )
    )
    #
    elements = {
        f"{config.sampleid}_{config.dtype}": table,
        "dummy": dummy,
        f"{config.sampleid}_shapes": polygon_config,
        "dummy_shapes": polygon_config.copy(),
        f"{config.sampleid}_points": points_config,
    }
    if config.points_table:
        elements[f"{config.sampleid}_points_table"] = create_anndata(
            AnnDataConfig(
                sampleid=config.sampleid,
                dtype=config.dtype,
                obs_cols=config.obs_cols,
                n_cells=config.n_cells,
                with_attrs=config.with_attrs,
                regions=f"{config.sampleid}_points",
                instance_key="instance_id",
                instance_ids=list(range(config.n_cells)),
                include_awkward=config.include_awkward,
            )
        )
    if config.image is not None:
        elements[f"{config.sampleid}_hires_image"] = config.image
        elements[f"{config.sampleid}_lowres_image"] = config.image
    if config.with_annotation:
        elements[f"{config.sampleid}_annotations"] = create_polygons(
            AnnotationPolygonConfig(sampleid=config.sampleid, count=config.n_cells)
        )
    if config.with_spots:
        elements[f"{config.sampleid}_spots"] = create_polygons(
            SpotPolygonConfig(sampleid=config.sampleid, count=config.n_cells)
        )
    return SpatialData.init_from_elements(elements)
