"""Test methods for reading image data."""

import pickle

import numpy as np
import pytest
import tifffile
import zarr
from xarray import DataArray

from sidus.io.loaders._images import ImageReader, read_image
from sidus.logging.exceptions import TIFFReadError
from sidus.logging.exceptions._image_io_errors import (
    DisplacementFieldReadError,
    OMEZarrReadError,
    OMEZarrTransformError,
)
from sidus.testing import ImageConfig, create_image
from sidus.testing.test_io import (
    create_displacement_zarr,
    create_ndpi,
    create_ome_zarr,
    create_xarray_zarr,
)


class TestImageReader:
    """A path's suffix picks the reader for its image."""

    @pytest.mark.parametrize(
        ("name", "image_type"),
        [("a.ndpi", "ndpi"), ("a.ome.tif", "ome_tiff"), ("a.ome.tiff", "ome_tiff")],
        ids=["ndpi", "ome-tif", "ome-tiff"],
    )
    def test_infers_tiff_type_when_given_suffix(self, tmp_path, name, image_type):
        """A TIFF image's type is inferred from its file suffix."""
        assert ImageReader.create(tmp_path / name).type_of == image_type


class TestReadImage:
    """Each image format reads channel-first, with its transforms to physical and global."""

    @pytest.mark.parametrize(
        ("transpose", "scale", "kind", "step"),
        [
            (False, None, "identity", None),
            (True, {"y": [0.49], "x": [0.49]}, "scale", [0.49, 0.49]),
        ],
        ids=["plain", "transposed-scaled"],
    )
    def test_dataarray_reads_cyx_when_stored(self, tmp_path, transpose, scale, kind, step):
        """A stored DataArray reads as ``(c, y, x)``, its spacing the physical transform."""
        store = create_xarray_zarr(tmp_path, transpose_dims=transpose, scale=scale)
        image = read_image(store)
        transforms = image.attrs["transform_dict"]

        assert ImageReader.create(store).type_of == "dataarray"
        assert image.dims == ("c", "y", "x")
        assert image.shape == (4, 512, 512)
        assert [t["type"] for t in transforms] == [kind, "identity"]
        assert [t["output"]["name"] for t in transforms] == ["physical", "global"]
        assert transforms[0].get("scale") == step

    def test_datatree_keeps_scales_when_stored(self, tmp_path):
        """A stored pyramid reads each scale on its own grid, with level 0's transforms."""
        store = create_xarray_zarr(tmp_path, multiscale=True, scale={"y": [0.49], "x": [0.49]})
        image = read_image(store)
        levels = [image[f"scale{i}"]["image"] for i in range(3)]
        transforms = levels[0].attrs["transform_dict"]

        assert ImageReader.create(store).type_of == "datatree"
        assert [lv.shape for lv in levels] == [(4, 512, 512), (4, 256, 256), (4, 128, 128)]
        assert [lv.coords["y"].values[0] for lv in levels] == [0.5, 1.0, 2.0]
        assert [lv.coords["x"].values[0] for lv in levels] == [0.5, 1.0, 2.0]
        assert [t["type"] for t in transforms] == ["scale", "identity"]
        assert [t["output"]["name"] for t in transforms] == ["physical", "global"]
        assert transforms[0]["scale"] == [0.49, 0.49]

    def test_datatree_keeps_scales_when_given_in_memory(self):
        """An in-memory multiscale image reads back with each scale and its transforms."""
        tree = create_image(ImageConfig(n_channels=4, multiscale=True, transform=None))
        image = read_image(tree)
        levels = [image[f"scale{i}"]["image"] for i in range(3)]
        transforms = levels[0].attrs["transform_dict"]

        assert [lv.shape for lv in levels] == [(4, 512, 512), (4, 256, 256), (4, 128, 128)]
        assert [lv.coords["y"].values[0] for lv in levels] == [0.5, 1.0, 2.0]
        assert [lv.coords["x"].values[0] for lv in levels] == [0.5, 1.0, 2.0]
        assert [t["type"] for t in transforms] == ["identity", "identity"]
        assert [t["output"]["name"] for t in transforms] == ["physical", "global"]

    def test_ndpi_pyramid_extends_to_target_scales_when_given(self, tmp_path):
        """An NDPI image holds its stored levels and computes the rest of ``target_scales``."""
        level0 = (np.arange(64 * 48 * 3) % 251).astype(np.uint8).reshape(64, 48, 3)
        level1 = level0[::2, ::2] + 1
        path = create_ndpi(tmp_path, [level0, level1], resolution=(20000, 40000))
        image = read_image(path, target_scales=3)
        scale0, scale1 = image["scale0"]["image"], image["scale1"]["image"]
        to_physical, to_global = scale0.attrs["transform_dict"]
        shapes = [(3, 64, 48), (3, 32, 24), (3, 16, 12)]

        assert [level["image"].shape for level in image.children.values()] == shapes
        assert scale0.coords["c"].values.tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(scale0.values, level0.transpose(2, 0, 1))
        np.testing.assert_array_equal(scale1.values, level1.transpose(2, 0, 1))
        # 10000 microns per centimeter over 40000 and 20000 pixels per centimeter in y and x
        assert to_physical["scale"] == [0.25, 0.5]
        assert to_global["type"] == "identity"

    @pytest.mark.parametrize(
        "xenium_sample", [{"aligned_images": ("he",)}], indirect=True, ids=["he"]
    )
    def test_ome_tiff_levels_compute_when_unpickled(self, xenium_sample):
        """An OME-TIFF image's lazy levels compute their stored values after pickling."""
        image = read_image(xenium_sample / "spatial_rna" / "dataset_he_image.ome.tif")
        scale1 = pickle.loads(pickle.dumps(image["scale1"]["image"]))  # noqa: S301

        np.testing.assert_array_equal(scale1[:, 28, 40].values, [80, 81, 82])

    def test_ome_zarr_reads_multiscale_metadata_when_stored(self, tmp_path):
        """An OME-Zarr store reads as a pyramid, its physical scale from the store metadata."""
        store = create_ome_zarr(tmp_path)
        image = read_image(store)
        levels = [image[f"scale{i}"]["image"] for i in range(3)]
        transforms = levels[0].attrs["transform_dict"]

        assert ImageReader.create(store).type_of == "ome_zarr"
        assert [lv.shape for lv in levels] == [(4, 512, 512), (4, 256, 256), (4, 128, 128)]
        assert [t["type"] for t in transforms] == ["scale", "identity"]
        assert [t["output"]["name"] for t in transforms] == ["physical", "global"]
        assert transforms[0]["scale"] == [0.5, 0.5]

    @pytest.mark.parametrize(
        ("steps", "y", "x"),
        [
            ([], [0.5, 1.5], [0.5, 1.5]),
            ([("scale", [4.0, 4.0])], [0.5, 4.5], [0.5, 4.5]),
            ([("translation", [0.0, 0.0])], [0.5, 1.5], [0.5, 1.5]),
            ([("scale", [4.0, 2.0]), ("translation", [1.5, 0.5])], [2.0, 6.0], [1.0, 3.0]),
        ],
        ids=["no-steps", "scale-only", "zero-translation", "anisotropic"],
    )
    def test_displacement_field_reads_on_its_steps_when_given(self, tmp_path, steps, y, x):
        """A field reads as ``(c, y, x)`` by scale, from half a pixel past translation."""
        zarr_path = create_displacement_zarr(tmp_path)
        store = zarr.open(zarr_path, mode="a")
        ome = store.attrs["ome"]
        steps = [{"type": kind, kind: values} for kind, values in steps]
        ome["coordinateTransformations"] = [{"type": "sequence", "transformations": steps}]
        store.attrs["ome"] = ome

        field = read_image(zarr_path)
        (to_global,) = field.attrs["transform_dict"]

        assert isinstance(field, DataArray)
        assert field.dims == ("c", "y", "x")
        assert field.shape == (2, 512, 512)
        assert [to_global["type"], to_global["output"]["name"]] == ["identity", "global"]
        np.testing.assert_allclose(field.coords["y"].values[:2], y, rtol=1e-12)
        np.testing.assert_allclose(field.coords["x"].values[:2], x, rtol=1e-12)


class TestReadImageErrors:
    """Each reader refuses an image its format cannot describe."""

    def test_raises_when_tiff_axes_unsupported(self, tmp_path):
        """A TIFF neither interleaved RGB nor channel-first is refused at read."""
        image = tmp_path / "stack.ome.tif"
        tifffile.imwrite(image, np.zeros((2, 8, 8), np.uint8), metadata={"axes": "ZYX"})
        with pytest.raises(TIFFReadError, match="neither interleaved RGB"):
            read_image(image)

    def test_raises_when_ome_zarr_lacks_multiscales(self, tmp_path):
        """An OME-Zarr store without a multiscale definition is refused."""
        test_store = create_ome_zarr(tmp_path, use_multiscales=False)
        with pytest.raises(OMEZarrReadError, match="one 'multiscale definition'"):
            read_image(test_store)

    def test_raises_when_transform_steps_lack_input_output(self, tmp_path):
        """Several multiscale transform steps with no input or output systems are refused."""
        test_store = create_ome_zarr(tmp_path)
        root = zarr.open_group(test_store, mode="a")
        ome = root.attrs["ome"]
        step = {"type": "scale", "scale": [2.0, 2.0]}
        ome["multiscales"][0]["coordinateTransformations"] = [step, step]
        root.attrs["ome"] = ome
        with pytest.raises(OMEZarrTransformError, match="'Input' and 'output'"):
            read_image(test_store)

    def test_raises_when_displacement_has_two_coordinate_systems(self, tmp_path):
        """A displacement field declaring two coordinate systems is refused."""
        zarr_path = create_displacement_zarr(tmp_path)
        store = zarr.open(zarr_path, mode="a")
        ome = store.attrs["ome"]
        ome["coordinateSystems"] = ome["coordinateSystems"] * 2
        store.attrs["ome"] = ome
        with pytest.raises(DisplacementFieldReadError, match="coordinateSystems"):
            read_image(zarr_path)
