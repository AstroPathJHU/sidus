"""
Docstring for sidus.apply_transforms
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Optional, Union

import numpy as np
from scipy.ndimage import map_coordinates
from xarray import DataArray

from sidus.io._images import read_image, ImageInputTypes
from sidus.shared._constants import DCONST
from sidus.shared._docs import _docstring
from sidus.tools._utils import _as_2d
from sidus.tools.sdata_utils._images import ImageProperties
from sidus.tools.transforms._types import (
    transform,
    TransformType,
    TransformInputTypes,
    TransformBase,
)


class ApplyTransformsBase:
    """
    Utility class for applying transforms.

    Args:
        transforms: List of transforms or paths to apply.
        which_to_invert: Whether to apply the inverse transformation.
    """

    def __init__(
        self,
        transforms: TransformInputTypes,
        which_to_invert: Optional[bool] = None,
        units: Optional[str] = "um",
    ):
        if isinstance(transforms, (str)) and transforms == "identity":
            transforms = np.eye(3)
        #
        transforms = transform(transforms, override=TransformType.COMPOSITE)
        #
        self.transforms = transforms
        self.which_to_invert = which_to_invert
        self._units = units

    def __repr__(self):
        o = "ApplyTransformsUtils(\n"
        o += f"  transforms: {self.transforms.transform}\n"
        o += f"  which_to_invert: {self.which_to_invert}\n"
        o += ")"
        return o

    def __str__(self):
        return self.__repr__()

    @property
    def which_to_invert(self) -> list[bool]:
        """
        Determine which transforms to invert based on the overall invert flag.

        If `which_to_invert` is a single boolean, it is expanded to a list
        matching the number of transforms, with displacement transforms
        never being inverted.

        If `which_to_invert` is a list, it is used directly after validation.
        Should match the number of transforms.

        If `which_to_invert` is not set, defaults to inverting affine
        transforms when there are two transforms: an affine followed
        by a displacement. Otherwise, no transforms are inverted.
        """
        return self.__which_to_invert

    @which_to_invert.setter
    def which_to_invert(self, value: Union[list[bool], bool]):
        #
        transforms = self.transforms.transform
        n_transforms = len(transforms)
        #
        if value is None:
            if (
                n_transforms == 2
                and transforms[0].type == TransformType.AFFINE
                and transforms[1].type == TransformType.DISPLACEMENT
            ):
                value = [True, False]
            else:
                value = [False]
        #
        value = [value] if isinstance(value, bool) else value
        #
        if not isinstance(value, list):
            raise TypeError(
                "Expected value to be bool or list of bool; "
                f"got: {type(value)!r}"
            )
        for v in value:
            if not isinstance(v, bool):
                raise TypeError(
                    "Expected value to be bool or list of bool; "
                    f"got: {type(v)!r}"
                )
        #
        if len(value) == 1 and n_transforms > 1:
            input_value = value[0]
            value = []
            for tform in transforms:
                if tform.type == TransformType.DISPLACEMENT:
                    value.append(False)
                else:
                    value.append(input_value)
        elif len(value) != n_transforms:
            raise ValueError(
                "Length of 'which_to_invert' must be one or match number of "
                f"transforms; got: {len(value)} vs {n_transforms}"
            )
        self.__which_to_invert = value


@_docstring.interpd
class ApplyTransforms(ApplyTransformsBase):
    """
    Class for applying transforms to points and images.

    Args:
        %(ApplyTransformsBase:args)s
        displacement_interp: kwargs for :func:`scipy.ndimage.map_coordinates`
            when interpolating displacement fields.
        image_interp: kwargs for :func:`scipy.ndimage.map_coordinates`
            when interpolating image data.
    """

    def __init__(
        self,
        transforms: TransformInputTypes,
        which_to_invert: Optional[bool] = None,
        displacement_interp: Mapping[str, Any] = MappingProxyType({}),
    ):
        super().__init__(transforms, which_to_invert)
        #
        self._displacement_interp = DCONST.DISPLACEMENT_INTERP.copy()
        self._displacement_interp.update(displacement_interp)

    def __repr__(self):
        o = "ApplyTransforms(\n"
        o += f"  transforms: {self.transforms.transform}\n"
        o += f"  which_to_invert: {self.which_to_invert}\n"
        o += f"  displacement_kwargs: {self._displacement_interp}\n"
        o += ")"
        return o

    def __str__(self):
        return self.__repr__()

    def _apply_affine_transform_to_points(
        self, coords: np.ndarray, affine: TransformBase, invert: bool
    ):
        """
        Apply an affine transform to the input data.
        """
        affine = affine.transform
        #
        if isinstance(affine, tuple):
            #
            a, t, c = affine
            b = c + t
            #
            if invert:
                a = np.linalg.inv(a)
                return a @ (coords - b[:, None]) + c[:, None]
            #
            return a @ (coords - c[:, None]) + b[:, None]
        #
        if invert:
            affine = np.linalg.inv(affine)
        #
        a = affine[:2, :2]
        b = affine[:2, 2]
        #
        return a @ coords + b[:, None]

    def _apply_displacement_field_to_points(
        self, coords: np.ndarray, displacement_field: TransformBase
    ):
        """
        Apply a displacement field to the input data.
        """
        d_field = displacement_field.transform
        properties = ImageProperties.from_spatial_image(d_field)
        #
        coords_d = (coords - properties.origin[:, None]) / properties.spacing[
            :, None
        ]
        #
        du = np.empty_like(coords_d, dtype=np.float64)
        #
        for d in range(d_field.shape[0]):
            map_coordinates(
                d_field[d], coords_d, output=du[d], **self._displacement_interp
            )
        #
        return coords + du

    def _apply_transform(
        self, coords: np.ndarray, tform: TransformBase, invert: bool
    ):
        """
        Apply a single transform to the input points.
        """
        if tform.type == TransformType.AFFINE:
            return self._apply_affine_transform_to_points(coords, tform, invert)
        if tform.type == TransformType.DISPLACEMENT:
            return self._apply_displacement_field_to_points(coords, tform)
        raise TypeError(
            "Unsupported transform type in apply transforms: " f"{tform.type!r}"
        )

    def apply_transforms_to_points(self, y, x):
        """
        Apply a series of transforms to the input points.

        Args:
            y: The y-coordinates to transform.
            x: The x-coordinates to transform.

        Returns:
            Transformed y and x coordinates.
        """
        #
        coords = np.stack([y, x], axis=0, dtype=np.float64)
        if self._units == "um":
            coords = coords / 1000.0
        #
        for ind, t in enumerate(self.transforms.transform):
            coords = self._apply_transform(coords, t, self.which_to_invert[ind])
        #
        if self._units == "um":
            coords = coords * 1000.0
        #
        return coords


@_docstring.interpd
def apply_transforms_to_points(
    y: np.ndarray, x: np.ndarray, *args, **kwargs
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply a series of transforms to the input points.

    Args:
        y: The y-coordinates to transform.
        x: The x-coordinates to transform.
        %(ApplyTransforms:args)s
        **kwargs: Additional keyword arguments for
            :class:`~.ApplyTransforms`.

    Returns:
        Transformed y and x coordinates.
    """
    transformer = ApplyTransforms(*args, **kwargs)
    return transformer.apply_transforms_to_points(y, x)


@_docstring.interpd
class ApplyTransformsToImages(ApplyTransforms):
    """
    Class for applying transforms to images.

    Args:
        image: The image to transform.
        %(ApplyTransforms:args)s
        output_shape: The shape of the output image.
        output_spacing: The spacing of the output image. By default the
            spacing of the input image is used.
        output_origin: The origin of the output image. By default the
            origin is interpolated from (0.0, 0.0) to physical space
            using output spacing.
        as_xarray: Whether to return the output as an xarray DataArray.
        image_interp: kwargs for :func:`scipy.ndimage.map_coordinates`
            when interpolating image data.
        **image_io_kwargs: Additional keyword arguments for
            :func:`~.read_image`.
    """

    def __init__(
        self,
        image: ImageInputTypes,
        transforms: TransformInputTypes,
        which_to_invert: Optional[bool] = None,
        displacement_interp: Mapping[str, Any] = MappingProxyType({}),
        output_shape: Optional[tuple[int, int]] = None,
        output_spacing: Optional[tuple[float, float]] = None,
        output_origin: Optional[tuple[int, int]] = None,
        as_xarray: Optional[bool] = True,
        image_interp: Mapping[str, Any] = MappingProxyType({}),
        **image_io_kwargs,
    ):
        super().__init__(transforms, which_to_invert, displacement_interp)
        #
        self._image_interp = DCONST.IMAGE_INTERP.copy()
        self._image_interp.update(image_interp)
        self._image = read_image(image, **image_io_kwargs)
        #
        if self._image.ndim < 2 or self._image.ndim > 3:
            raise ValueError(
                "Unsupported image shape. Must be 2D or 3D with "
                f"channel dimension. Got shape {self._image.shape}."
            )
        #
        self._properties = ImageProperties.from_spatial_image(self._image)
        self._validate_output_domain(
            output_shape, output_spacing, output_origin
        )
        self._as_xarray = as_xarray

    def __repr__(self):
        o = "ApplyTransformsToImages(\n"
        o += f"  transforms: {self.transforms.transform}\n"
        o += f"  which_to_invert: {self.which_to_invert}\n"
        o += f"  displacement_kwargs: {self._displacement_interp}\n"
        o += f"  image_interp: {self._image_interp}\n"
        o += ")"
        return o

    @staticmethod
    def _validate_output_domain_param(
        input_param, default, dtype=np.float64
    ) -> np.ndarray:
        """Validate output domain parameter as 2D array."""
        return _as_2d(
            input_param if input_param is not None else default,
            dtype=dtype,
        )

    def _validate_output_domain(
        self,
        output_shape: tuple[int, int] = None,
        output_spacing: tuple[float, float] = None,
        output_origin: tuple[int, int] = None,
    ):
        """Check output domain parameters."""
        self._output_spacing = self._validate_output_domain_param(
            output_spacing, default=self._properties.spacing
        )
        #
        self._output_shape = tuple(
            self._validate_output_domain_param(
                output_shape, default=self._image.shape[-2:], dtype=np.int64
            )
        )
        self._output_origin = self._validate_output_domain_param(
            output_origin, default=self._output_spacing / 2.0
        )

    def apply_transforms_to_image(self):
        """
        Apply a series of transforms to the input image.

        Returns:
            Transformed image.
        """
        yy, xx = np.meshgrid(
            np.arange(self._output_shape[0]),
            np.arange(self._output_shape[1]),
            indexing="ij",
        )
        #
        yy = yy * self._output_spacing[0] + self._output_origin[0]
        xx = xx * self._output_spacing[1] + self._output_origin[1]
        #
        coords = self.apply_transforms_to_points(yy.flatten(), xx.flatten())
        #
        coords = (
            coords - self._properties.origin[:, None]
        ) / self._properties.spacing[:, None]
        #
        if self._image.ndim == 3:
            #
            ndims = self._image.shape[0]
            out_image = np.empty(
                (ndims,) + self._output_shape, dtype=np.float64
            )
            #
            for d in range(ndims):
                out_image[d] = map_coordinates(
                    self._image[d], coords, **self._image_interp
                ).reshape(self._output_shape)
            #
        else:
            out_image = map_coordinates(
                self._image.astype(np.float64), coords, **self._image_interp
            ).reshape(self._output_shape)
        #
        out_image = out_image.astype(self._image.dtype)
        #
        if not self._as_xarray:
            return out_image
        #
        return read_image(out_image)
        # out_image, spacing=self._output_spacing, origin=self._output_origin
        # )


@_docstring.interpd
def apply_transforms_to_image(*args, **kwargs) -> Union[np.ndarray, DataArray]:
    """
    Apply a series of transforms to the input image.

    Args:
        image: The image to transform.
        %(ApplyTransformsToImages:args)s
        **kwargs: Additional keyword arguments for
            :func:`~.read_image`.

    Returns:
        Transformed image as a NumPy array or DataArray.
    """
    transformer = ApplyTransformsToImages(*args, **kwargs)
    return transformer.apply_transforms_to_image()
