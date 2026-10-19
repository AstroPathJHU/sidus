"""Test I/O factories for image data."""

from pathlib import Path

import dask.array as da
import numpy as np
import zarr
from multiscale_spatial_image import MultiscaleSpatialImage, to_multiscale

from sidus.testing._data import ConfigSettings, TransformsTestData
from sidus.testing._factories import (
    ImageConfig,
    create_axes,
    create_displacement_field,
    create_image,
)
from sidus.tools.synthetic_data import SyntheticTissueImageGenerator


def _save_multiscales(
    multiscale_data: MultiscaleSpatialImage, root: zarr.Group, dimension_names: list[str]
) -> None:
    """Store each scale of ``multiscale_data`` under ``root``, arrays named by level."""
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


def _get_channel_metadata(labels: list[str]) -> list[dict]:
    """OMERO channel entries, one per label."""
    #
    return [{"label": label} for label in labels]


def _get_multiscale_transforms(
    multiscale_data: MultiscaleSpatialImage, dims: list[str]
) -> list[dict]:
    """Per-scale ``datasets`` entries: a scale and a translation for each level."""
    #
    scale_transforms = []
    #
    for scale in range(len(multiscale_data)):
        #
        scale_value = 2.0 ** int(scale)
        scale_transform = [scale_value if d in ("y", "x") else 1.0 for d in dims]
        #
        translation_value = 0.5 * (2.0 ** int(scale) - 1)
        translation_transform = [translation_value if d in ("y", "x") else 0.0 for d in dims]

        transform = {
            "path": str(scale),
            "coordinateTransformations": [
                {"type": "scale", "scale": scale_transform},
                {"type": "translation", "translation": translation_transform},
            ],
        }
        #
        scale_transforms.append(transform)
    #
    return scale_transforms


def _get_ome_metadata(
    labels: list[str],
    multiscale_data: MultiscaleSpatialImage,
    ome_axes: list[dict],
    dims: list[str],
    *,
    use_multiscales: bool = True,
) -> dict:
    """OME-Zarr v0.5 image metadata, with or without a ``multiscales`` block."""
    #
    channels_metadata = _get_channel_metadata(labels)
    scale_transforms = _get_multiscale_transforms(multiscale_data, dims)
    scale = [0.5 if d in ("y", "x") else 1.0 for d in dims]
    #
    if not use_multiscales:
        return {
            "omero": {"channels": channels_metadata},
            "version": "0.5",
            "axes": ome_axes,
            "coordinateTransformations": [{"type": "scale", "scale": scale}],
        }
    return {
        "omero": {"channels": channels_metadata},
        "version": "0.5",
        "multiscales": [
            {
                "name": "/",
                "type": "local_mean",
                "axes": ome_axes,
                "datasets": scale_transforms,
                "coordinateTransformations": [{"type": "scale", "scale": scale}],
            }
        ],
    }


def create_ome_zarr(tmp_path: Path, ndim: int = 3, *, use_multiscales: bool = True) -> Path:
    """Create a synthetic ome-zarr dataset for testing."""
    labels = ["DAPI", "FITC", "Cy3", "Cy5"]
    scale_factors = [2, 2]
    #
    ome_axes = create_axes(ndim=ndim)
    dimension_names = [_["name"] for _ in ome_axes]
    #
    data = create_image(
        ImageConfig(
            n_channels=len(labels),
            ndim=ndim,
            channel_names=labels,
            dims=dimension_names,
            transform=None,
        )
    )
    #
    multiscale_data = to_multiscale(data, scale_factors=scale_factors)
    ome_metadata = _get_ome_metadata(
        labels, multiscale_data, ome_axes, dimension_names, use_multiscales=use_multiscales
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


def create_displacement_zarr(zarr_path: Path | str) -> Path:
    """Create an OME-ZARR dataset with displacement fields for testing."""
    field = create_displacement_field(ImageConfig())

    root = zarr.open_group(str(zarr_path), mode="w")
    #
    z = root.create_array(
        name="displacements", shape=field.shape, dtype=np.float32, overwrite=True
    )
    #
    da.store(field, z, lock=True, compute=True)

    z.attrs["ome"] = TransformsTestData.DISPLACEMENTS
    return Path(zarr_path) / "displacements"


def create_ome_zarr_with_bijection_transform(tmp_path: Path, ndim: int = 3) -> Path:
    """Create an OME-ZARR dataset with a bijection transform.

    The transform is a sequence of displacement followed by affine for forward,
    and affine followed by displacement for inverse, following the structure
    of TransformsTestData metadata.

    Args:
        tmp_path: Path where the zarr file will be created.
        ndim: Number of dimensions (default 3, meaning 2D spatial + channel).

    Returns:
        Path to the created OME-ZARR store.
    """
    labels = ["DAPI", "FITC", "Cy3", "Cy5"]
    scale_factors = [2, 2]
    #
    ome_axes = create_axes(ndim=ndim)
    dimension_names = [_["name"] for _ in ome_axes]
    #
    image_config = ImageConfig(
        n_channels=len(labels),
        ndim=ndim,
        dims=dimension_names,
        channel_names=labels,
        transform=None,
    )
    data = create_image(image_config)
    #
    multiscale_data = to_multiscale(data, scale_factors=scale_factors)
    ome_metadata = _get_ome_metadata(labels, multiscale_data, ome_axes, dimension_names)
    #
    # Create displacement field array
    displacement_field = create_displacement_field(image_config)
    #
    # Define bijection transform with forward and inverse sequences

    # Add bijection transform to OME metadata
    if "multiscales" in ome_metadata and len(ome_metadata["multiscales"]) > 0:
        ome_metadata["multiscales"][0]["coordinateTransformations"] = [
            TransformsTestData.BIJECTION
        ]
    #
    test_store = tmp_path / "test_ome_bijection.zarr"
    root = zarr.open_group(test_store, mode="w")
    #
    _save_multiscales(multiscale_data, root, dimension_names)
    #
    # Create displacement field array in the zarr store
    disp_array = root.create_array(
        name="displacements", shape=displacement_field.shape, dtype=np.float32, overwrite=True
    )
    da.store(displacement_field, disp_array, lock=True, compute=True)
    #
    root.attrs["ome"] = ome_metadata
    root.attrs["AstroPath"] = {"ImageVersion": "1.0"}
    #
    return test_store


def create_xarray_zarr(
    tmp_path: Path,
    *,
    transpose_dims: bool = False,
    multiscale: bool = False,
    scale: float | None = None,
) -> Path:
    """Create a synthetic image and save it as an xarray in Zarr format."""
    img_gen = SyntheticTissueImageGenerator(n_regions=3, channel_regions=[0, [1], [1, 3], 2])
    config = ImageConfig(
        shape=(512, 512),
        n_channels=4,
        ndim=3,
        seed=ConfigSettings.DEFAULT_RANDOM_SEED,
        scale=scale,
        transpose=transpose_dims,
        image_data=img_gen.image,
        multiscale=multiscale,
        transform=None,
    )
    #
    img = create_image(config)
    #
    test_store = tmp_path / "test_image.zarr"
    #
    if multiscale:
        encoding = {i: {"c": {"dtype": "object"}} for i in img.groups if i != "/"}
    else:
        encoding = {"c": {"dtype": "object"}}
    img.to_zarr(test_store, mode="w", consolidated=False, encoding=encoding)
    #
    return test_store
