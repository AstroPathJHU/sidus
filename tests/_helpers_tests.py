# pylint: skip-file

"""my conftest"""

from pathlib import Path

from anndata import AnnData
import awkward as ak
import dask.array as da
import geopandas as gpd
from shapely.geometry import Polygon
import numpy as np
from multiscale_spatial_image import to_multiscale
import pandas as pd
import pyarrow.parquet as pq
import pytest
from spatialdata import SpatialData
from spatialdata.transformations._utils import _set_transformations
from spatialdata.transformations.transformations import Affine, Identity
from spatialdata_io import visium as visum_rna_io
from spatial_image import to_spatial_image
from warnings import catch_warnings, simplefilter
from xarray import DataTree, DataArray
import zarr

from sidus import externals as ext
from sidus import io
from sidus.shared._constants import MODALITYCONST, SpatialDataCONST
from sidus.tools import update_sidus_attrs
from sidus.tools.synthetic_data import SyntheticTissueImageGenerator

from ._data import AstroPathTestData, AxesTestData, DisplacementFieldTestData


def _translated_cs(
    image: DataArray,
    *,
    cs: str = "out",
    tx: float = 10.0,
    ty: float = -5.0,
):
    """Attach a simple 2D translation transform for a coordinate system."""
    m = np.array(
        [
            [1.0, 0.0, tx],
            [0.0, 1.0, ty],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t = Affine(m, input_axes=("x", "y"), output_axes=("x", "y"))
    _set_transformations(image, {cs: t})
    return image


def create_mergeconfig_file(data_path):
    """A mergeconfig file for testing."""
    mergeconfig = AstroPathTestData.MERGECONFIG
    #
    batch_path = data_path / "Batch" / "MergeConfig_01.csv"
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    mergeconfig.to_csv(batch_path, index=False)


def _save_multiscales(multiscale_data: DataTree, root, dimension_names):
    #
    for i, scale_data in enumerate(multiscale_data):
        #
        scale_image = multiscale_data[scale_data].image.data
        #
        z = root.create_array(
            name=str(i),
            shape=scale_image.shape,
            dtype=np.float32,
            overwrite=True,
            dimension_names=dimension_names,
        )
        #
        da.store(scale_image, z, lock=True, compute=True)


def _get_channel_metadata(labels):
    #
    channels_metadata = []
    #
    for label in labels:
        channels_metadata.append({"label": label})
    #
    return channels_metadata


def _get_scale_transforms(multiscale_data, dims):
    #
    scale_transforms = []
    #
    for scale in range(len(multiscale_data)):
        #
        scale_value = 2.0 ** int(scale)
        scale_transform = [
            scale_value if d in ("y", "x") else 1.0 for d in dims
        ]
        #
        translation_value = 0.5 * (2.0 ** int(scale) - 1)
        translation_transform = [
            translation_value if d in ("y", "x") else 0.0 for d in dims
        ]

        transform = {
            "path": str(scale),
            "coordinateTransformations": [
                {
                    "type": "scale",
                    "scale": scale_transform,
                },
                {
                    "type": "translation",
                    "translation": translation_transform,
                },
            ],
        }
        #
        scale_transforms.append(transform)
    #
    return scale_transforms


def _get_ome_metadata(labels, multiscale_data, ome_axes, dims):
    #
    channels_metadata = _get_channel_metadata(labels)
    scale_transforms = _get_scale_transforms(multiscale_data, dims)
    scale = [0.5 if d in ("y", "x") else 1.0 for d in dims]
    #
    return {
        "omero": {"channels": channels_metadata},
        "version": "0.5",
        "multiscales": [
            {
                "name": "/",
                "type": "local_mean",
                "axes": ome_axes,
                "datasets": scale_transforms,
                "coordinateTransformations": [
                    {
                        "type": "scale",
                        "scale": scale,
                    },
                ],
            }
        ],
    }


def _test_spatial_image(
    shape=None, n_channels=3, ndim=3, with_coordinate_system=False, **kwargs
) -> DataArray:
    """create a test spatial image"""
    if n_channels < 0:
        raise ValueError("n_channels must be non-negative")
    if ndim < 3:
        raise ValueError("ndim must be at least 3")
    if shape is None:
        shape = (512, 512)
    shape = (n_channels, *shape)
    # add extra dimensions if needed
    shape = shape + (1,) * (ndim - 3)
    image = np.random.rand(*shape).astype(np.float32)
    spatial_image = to_spatial_image(image, **kwargs)
    if with_coordinate_system:
        spatial_image = _translated_cs(spatial_image, cs="global")
    return spatial_image


def create_ome_zarr(tmp_path, ndim=3):
    """create a synthetic ome-zarr dataset for testing."""
    labels = ["DAPI", "FITC", "Cy3", "Cy5"]
    scale_factors = [2, 2]
    #
    if ndim == 3:
        ome_axes = AxesTestData.AXES2D
    else:
        ome_axes = AxesTestData.AXES3D
    dimension_names = [_["name"] for _ in ome_axes]
    #
    n_channels = len(labels)
    data = _test_spatial_image(
        shape=(512, 512), n_channels=n_channels, ndim=ndim, dims=dimension_names
    )
    #
    multiscale_data = to_multiscale(data, scale_factors=scale_factors)
    ome_metadata = _get_ome_metadata(
        labels, multiscale_data, ome_axes, dimension_names
    )
    #
    test_store = tmp_path / "test_ome_image.zarr"
    root = zarr.open_group(test_store, mode="w")
    #
    _save_multiscales(multiscale_data, root, dimension_names)
    #
    root.attrs["ome"] = ome_metadata
    root.attrs["AstroPath"] = {"ImageVersion": "1.0"}
    #
    return test_store


def create_displacement_zarr(zarr_path):
    """
    Create a synthetic OME-ZARR dataset with displacement fields for testing.
    """
    field = _test_spatial_image(n_channels=2, ndim=3)
    field = da.transpose(field, (1, 2, 0))  # (y, x, d)

    root = zarr.open_group(str(zarr_path), mode="w")
    #
    z = root.create_array(
        name=str("displacements"),
        shape=field.shape,
        dtype=np.float32,
        overwrite=True,
    )
    #
    da.store(field, z, lock=True, compute=True)

    z.attrs["ome"] = DisplacementFieldTestData.OME_METADATA
    return Path(zarr_path) / "displacements"


def create_ome_zarr_with_bijection_transform(tmp_path, ndim=3):
    """Create an OME-ZARR dataset with a bijection transform.

    The transform is a sequence of displacement followed by affine for forward,
    and affine followed by displacement for inverse, following the structure
    of DisplacementFieldTestData metadata.

    Parameters
    ----------
    tmp_path : Path
        Path where the zarr file will be created.
    ndim : int, optional
        Number of dimensions (default 3, meaning 2D spatial + channel).

    Returns
    -------
    Path
        Path to the created OME-ZARR store.
    """
    labels = ["DAPI", "FITC", "Cy3", "Cy5"]
    scale_factors = [2, 2]
    #
    if ndim == 3:
        ome_axes = AxesTestData.AXES2D
    else:
        ome_axes = AxesTestData.AXES3D
    dimension_names = [_["name"] for _ in ome_axes]
    #
    n_channels = len(labels)
    data = _test_spatial_image(
        shape=(512, 512), n_channels=n_channels, ndim=ndim, dims=dimension_names
    )
    #
    multiscale_data = to_multiscale(data, scale_factors=scale_factors)
    ome_metadata = _get_ome_metadata(
        labels, multiscale_data, ome_axes, dimension_names
    )
    #
    # Create displacement field array
    displacement_field = _test_spatial_image(n_channels=2, ndim=3)
    displacement_field_transposed = da.transpose(
        displacement_field, (1, 2, 0)
    )  # (y, x, d)
    #
    # Define bijection transform with forward and inverse sequences
    bijection_transform = {
        "type": "bijection",
        "forward": {
            "type": "sequence",
            "transformations": [
                {
                    "type": "displacements",
                    "path": "displacements",
                    "input": "intrinsic",
                    "output": "deformed",
                },
                {
                    "type": "affine",
                    "affine": [
                        [1.5, 0.0, 10.0],
                        [0.0, 1.5, 10.0],
                    ],
                    "input": "deformed",
                    "output": "global",
                },
            ],
        },
        "inverse": {
            "type": "sequence",
            "transformations": [
                {
                    "type": "affine",
                    "affine": [
                        [1.5, 0.0, 10.0],
                        [0.0, 1.5, 10.0],
                    ],
                    "input": "global",
                    "output": "deformed",
                },
                {
                    "type": "displacements",
                    "path": "displacements",
                    "input": "deformed",
                    "output": "intrinsic",
                },
            ],
        },
    }
    #
    # Add bijection transform to OME metadata
    if "multiscales" in ome_metadata and len(ome_metadata["multiscales"]) > 0:
        ome_metadata["multiscales"][0]["coordinateTransformations"] = [
            bijection_transform
        ]
    #
    test_store = tmp_path / "test_ome_bijection.zarr"
    root = zarr.open_group(test_store, mode="w")
    #
    _save_multiscales(multiscale_data, root, dimension_names)
    #
    # Create displacement field array in the zarr store
    disp_array = root.create_array(
        name="displacements",
        shape=displacement_field_transposed.shape,
        dtype=np.float32,
        overwrite=True,
    )
    da.store(displacement_field_transposed, disp_array, lock=True, compute=True)
    #
    root.attrs["ome"] = ome_metadata
    root.attrs["AstroPath"] = {"ImageVersion": "1.0"}
    #
    return test_store


def create_xarray_zarr(
    tmp_path, transpose_dims=False, multiscale=False, scale=None
):
    """
    Create a synthetic image and save it as an xarray DataArray in Zarr format.
    """
    img_gen = SyntheticTissueImageGenerator(
        n_regions=3, channel_regions=[0, [1], [1, 3], 2]
    )
    #
    if transpose_dims:
        img = np.moveaxis(img_gen.image, 0, -1)
        img = to_spatial_image(img, dims=["y", "x", "c"], scale=scale)
    else:
        img = to_spatial_image(img_gen.image, dims=["c", "y", "x"], scale=scale)
    #
    test_store = tmp_path / "test_image.zarr"
    #
    if multiscale:
        img = to_multiscale(img, [2, 2])
    #
    img.to_zarr(test_store, mode="w", consolidated=False)
    #
    return test_store


def create_astropath_sample(
    tmp_path,
    sampleid,
    cells=False,
    dbload=False,
    batchid=True,
    mergeconfig=True,
):
    """Create a complete synthetic AstroPath sample with realistic structure.

    Creates:
        - image.zarr directory
        - dbload/ folder with annotations, fields, regions CSVs
        - cells.parquet and cells_boundaries.parquet with realistic data
        - nuclei_boundaries.parquet
        - im3/Scan3/ structure with batchid.txt
        - Batch/ folder with MergeConfig_01.csv

    Returns:
        Path: The root sample directory path.
    """

    sample_root = Path(tmp_path) / sampleid
    sample_root.mkdir()

    # Image
    # (sample_root / "image.zarr").mkdir()
    dbload = sample_root / "dbload"
    dbload.mkdir()
    AstroPathTestData.REGIONS.to_csv(
        dbload / f"{sampleid}_regions.csv", index=False
    )

    if dbload:
        # DBload folder with CSV files
        AstroPathTestData.FIELDS.to_csv(
            dbload / f"{sampleid}_fields.csv", index=False
        )
        AstroPathTestData.ANNOTATIONS.to_csv(
            dbload / f"{sampleid}_annotations.csv", index=False
        )

    #
    if cells:
        pq.write_table(AstroPathTestData.CELLS, sample_root / "cells.parquet")
        pq.write_table(
            AstroPathTestData.BOUNDARIES,
            sample_root / "cells_boundaries.parquet",
        )
        pq.write_table(
            AstroPathTestData.NUCLEUS_BOUNDARIES,
            sample_root / "nuclei_boundaries.parquet",
        )
    if batchid:
        # im3/Scan3 structure
        scan = sample_root / "im3" / "Scan3"
        scan.mkdir(parents=True)
        (scan / "batchid.txt").write_text("1")
    #
    if mergeconfig:
        # Batch MergeConfig
        create_mergeconfig_file(tmp_path)
    return sample_root


def load_rna_sdata(sampleid, datafiles, with_attrs=True):
    """A spatial data object for pt15"""
    sample_path = datafiles / sampleid
    #
    with catch_warnings():
        simplefilter("ignore")
        sdata = visum_rna_io(
            path=sample_path / "spatial_rna", dataset_id=sampleid
        )
    #
    if not with_attrs:
        return sdata
    #
    return update_sidus_attrs(
        sdata,
        table_key=SpatialDataCONST.TABLE_ID,
        datatype_key=MODALITYCONST.RNA_DATATYPE,
        modality_key=MODALITYCONST.VISIUM_MODALITY_ID,
        merged_key=MODALITYCONST.RNA_MERGED_KEY,
        sampleid=sampleid,
    )


def load_astropath_plotting_sdata(sampleid, datafiles):
    """Load astropath sdata object"""
    sample_path = datafiles / sampleid
    spatialobj = io.load_astropath(
        1,
        sample_path,
        slideid=sampleid,
        image=True,
        cells_table=True,
        cells_boundaries=True,
    )
    return spatialobj


def preprocessed_sample(
    sampleid,
    datafiles,
    dummy_categories=False,
    dummy_copy=False,
    rank_groups=False,
    awkward_array=False,
):
    """
    Load and preprocess the visium sample
    """
    sample_path = datafiles / sampleid
    sample = io.load_visium(sampleid, sample_path, datatype="rna")
    ext.preprocess(sample)
    #
    sample_name = f"{sampleid}_rna"
    rng = np.random.default_rng(seed=42)
    #
    if dummy_copy:
        sample["dummy"] = sample[sample_name].copy()
    #
    if dummy_categories:
        cat_1 = ["Cat", "Dog", "Hamster", "Rabbit"]
        cat_2 = ["A", "B"]
        #
        _sample_1 = rng.choice(cat_1, len(sample[sample_name].obs.index))
        _sample_2 = rng.choice(cat_2, len(sample[sample_name].obs.index))
        #
        sample[sample_name].obs["cat_1"] = _sample_1
        sample[sample_name].obs["cat_2"] = _sample_2
    #
    if rank_groups:
        ext.basic_scanpy(sample)
        ext.cluster_leiden(sample)
        ext.rank_groups_and_get_dendrogram(sample)
    #
    if awkward_array:
        cat_1 = ["A", "B", "C", "D"]
        _sample_1 = rng.choice(cat_1, len(sample[sample_name].obs.index))
        _sample_2 = rng.integers(
            low=0, high=100, size=len(sample[sample_name].obs.index)
        )
        result = [
            [{"locus": _sample_1[i], "umi_count": _sample_2[i]}]
            for i, _ in enumerate(sample[sample_name].obs.index)
        ]
        sample[sample_name].obsm["airr"] = ak.Array(result)

    #
    return sample


def parametrize_with_names(argnames, argvalues, **kwargs):
    # Split names into a list (e.g., "val,val2" -> ["val", "val2"])
    names = [name.strip() for name in argnames.split(",")]

    # Calculate total number of individual values we expect to process
    # for the ID function (rows * columns)
    names_consumable = names * len(argvalues)

    def idfn(value):
        # Pop the first name off the list to match the current value
        argname = names_consumable.pop(0)
        return f"{argname}:{value}"

    # Only apply our custom ID function if the user didn't provide one
    if "ids" not in kwargs:
        kwargs["ids"] = idfn

    return pytest.mark.parametrize(argnames, argvalues, **kwargs)


def _test_polygons() -> gpd.GeoDataFrame:
    records = [
        {
            "sampleid": "S1",
            "cell_id": "S1_cell_1",
            "phenotype": "CD8",
            "immune": True,
            "region": "tumor",
            "geometry": Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
        },
        {
            "sampleid": "S1",
            "cell_id": "S1_cell_2",
            "phenotype": "Treg",
            "immune": True,
            "region": "tumor",
            "geometry": Polygon([(1.5, 0), (2.5, 0), (2.5, 1), (1.5, 1)]),
        },
        {
            "sampleid": "S1",
            "cell_id": "S1_cell_3",
            "phenotype": "Tumor",
            "immune": False,
            "region": "stroma",
            "geometry": Polygon([(3, 0), (4, 0), (4, 1), (3, 1)]),
        },
        {
            "sampleid": "test",
            "cell_id": "S2_cell_1",
            "phenotype": "CD8",
            "immune": True,
            "region": "tumor",
            "geometry": Polygon([(0, 2), (1, 2), (1, 3), (0, 3)]),
        },
        {
            "sampleid": "test",
            "cell_id": "S2_cell_2",
            "phenotype": "Macrophage",
            "immune": True,
            "region": "stroma",
            "geometry": Polygon([(1.5, 2), (2.5, 2), (2.5, 3), (1.5, 3)]),
        },
        {
            "sampleid": "test",
            "cell_id": "S2_cell_3",
            "phenotype": "Tumor",
            "immune": False,
            "region": "tumor",
            "geometry": Polygon([(3, 2), (4, 2), (4, 3), (3, 3)]),
        },
    ]

    gdf = gpd.GeoDataFrame(records, geometry="geometry")
    gdf.attrs = {"transform": {"global": Identity()}}
    #
    return gdf


def _dummy_sdata(
    image=None,
    sampleid="test",
    dtype="rna",
    obs_cols="total_counts",
    with_attrs=True,
):
    """
    Helper to create a dummy SpatialData with one table, image, shapes.
    """
    table = AnnData(np.zeros((3, 1)))
    table.obs[obs_cols] = pd.Categorical([10, 20, 5])
    table.obs["cell_id"] = [f"S2_cell_{i + 1}" for i in range(3)]
    table.obs["regions"] = pd.Categorical([f"{sampleid}_shapes"] * 3)
    table.uns["spatialdata_attrs"] = {
        "instance_key": "cell_id",
        "region_key": "regions",
        "region": [f"{sampleid}_shapes"],
    }
    #
    elements = {
        f"{sampleid}_{dtype}": table,
        "dummy": table,
        f"{sampleid}_shapes": _test_polygons(),
    }
    if image is not None:
        elements[f"{sampleid}_hires_image"] = image
        elements[f"{sampleid}_lowres_image"] = image
    sdata = SpatialData.init_from_elements(elements)
    #
    if not with_attrs:
        return sdata
    #
    return update_sidus_attrs(
        sdata,
        table_key=f"{sampleid}_{dtype}",
        datatype_key=MODALITYCONST.RNA_DATATYPE,
        modality_key=MODALITYCONST.VISIUM_MODALITY_ID,
        merged_key=MODALITYCONST.RNA_MERGED_KEY,
        sampleid=sampleid,
    )
