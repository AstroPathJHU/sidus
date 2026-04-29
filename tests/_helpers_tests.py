# pylint: skip-file

"""my conftest"""

import awkward as ak
import dask.array as da
import numpy as np
from multiscale_spatial_image import to_multiscale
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


def test_spatial_image(shape=None, n_channels=3, ndim=3, **kwargs) -> DataArray:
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
    return to_spatial_image(image, **kwargs)


def create_ome_zarr(tmp_path, ndim=3):
    """create a synthetic ome-zarr dataset for testing."""
    labels = ["DAPI", "FITC", "Cy3", "Cy5"]
    scale_factors = [2, 2]
    #
    if ndim == 3:
        ome_axes = [
            {"name": "c", "type": "channel"},
            {"name": "y", "type": "space", "unit": "micrometer"},
            {"name": "x", "type": "space", "unit": "micrometer"},
        ]
    else:
        ome_axes = [
            {"name": "c", "type": "channel"},
            {"name": "y", "type": "space", "unit": "micrometer"},
            {"name": "x", "type": "space", "unit": "micrometer"},
            {"name": "z", "type": "space", "unit": "micrometer"},
        ]
    dimension_names = [_["name"] for _ in ome_axes]
    #
    n_channels = len(labels)
    data = test_spatial_image(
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
