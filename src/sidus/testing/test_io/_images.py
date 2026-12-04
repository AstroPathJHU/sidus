"""Test I/O factories for image data."""

import struct
from pathlib import Path

import dask.array as da
import numpy as np
import zarr
from multiscale_spatial_image import to_multiscale
from xarray import DataTree

from sidus.testing._data import ConfigSettings, TransformsTestData
from sidus.testing._factories import (
    ImageConfig,
    create_axes,
    create_displacement_field,
    create_image,
)
from sidus.tools.synthetic_data import SyntheticTissueImageGenerator


def _save_multiscales(
    multiscale_data: DataTree, root: zarr.Group, dimension_names: list[str]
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


def _get_multiscale_transforms(multiscale_data: DataTree, dims: list[str]) -> list[dict]:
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
    multiscale_data: DataTree,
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


def _pack_ndpi_directory(tags: list[tuple[int, int, int, bytes]]) -> bytes:
    """Pack an NDPI directory from each tag's code, type, count, and value.

    A directory is its 12-byte entries, an 8-byte link to the next directory, and then the
    high four bytes of each entry's value.
    """
    entries, high = bytearray(), bytearray()
    for code, dtype, count, value in tags:
        padded = value.ljust(8, b"\0")
        entries += struct.pack("<HHI", code, dtype, count) + padded[:4]
        high += padded[4:]
    return struct.pack("<H", len(tags)) + entries + bytes(8) + high


def create_ndpi(tmp_path: Path, levels: list[np.ndarray], resolution: tuple[int, int]) -> Path:
    """Write fine-to-coarse RGB levels as a slide in Hamamatsu's NDPI layout.

    Each level is one page holding a single uncompressed strip, in place of the JPEG tiles a
    scanner writes.

    Args:
        tmp_path: The directory the slide is written into.
        levels: The levels, finest first, each ``uint8`` of shape ``(y, x, 3)``.
        resolution: Level 0's pixels per centimeter in x and y; each coarser level halves it.

    Returns:
        The path of the slide, *slide.ndpi*.
    """
    out = bytearray(b"II*\0" + bytes(8))

    def place(data: bytes) -> bytes:
        """Append ``data`` and return its offset, packed as a tag value."""
        offset = struct.pack("<Q", len(out))
        out.extend(data)
        return offset

    link = 4
    for index, level in enumerate(levels):
        height, width = level.shape[:2]
        x_resolution, y_resolution = (value // 2**index for value in resolution)
        # tag types are 2 ASCII, 3 SHORT, 4 LONG, 5 RATIONAL, and 11 FLOAT; a value over four
        # bytes, and any string, is placed in the file and the tag holds its offset
        tags = [
            (256, 4, 1, struct.pack("<I", width)),
            (257, 4, 1, struct.pack("<I", height)),
            (258, 3, 3, place(struct.pack("<3H", 8, 8, 8))),
            (259, 3, 1, struct.pack("<H", 1)),  # uncompressed
            (262, 3, 1, struct.pack("<H", 2)),  # RGB
            (271, 2, 10, place(b"Hamamatsu\0")),
            (273, 4, 1, place(level.astype(np.uint8).tobytes())),
            (277, 3, 1, struct.pack("<H", 3)),
            (278, 4, 1, struct.pack("<I", height)),
            (279, 4, 1, struct.pack("<I", level.size)),
            (282, 5, 1, place(struct.pack("<II", x_resolution, 1))),
            (283, 5, 1, place(struct.pack("<II", y_resolution, 1))),
            (296, 3, 1, struct.pack("<H", 3)),  # centimeters
            (65420, 3, 1, struct.pack("<H", 1)),  # NDPI format flag
            (65421, 11, 1, struct.pack("<f", 20 / 2**index)),  # magnification
        ]
        struct.pack_into("<Q", out, link, len(out))
        link = len(out) + 2 + 12 * len(tags)
        out.extend(_pack_ndpi_directory(tags))
    #
    path = tmp_path / "slide.ndpi"
    path.write_bytes(out)
    return path
