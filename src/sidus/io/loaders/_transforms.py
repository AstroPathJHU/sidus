"""Docstring for sidus.shared.transform_types."""

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import dask.array as da
import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import matfile_version
from xarray import DataArray

from sidus.io._utils import _resolve_path
from sidus.shared._constants import (
    ImageIOCONST,
    SpatialCONST,
    SpatialDataCONST,
    TransformCONST,
)
from sidus.shared._types import TransformInputTypes
from sidus.utils._images import ImageProperties


class TransformFromPathType(StrEnum):
    """Types of transforms supported."""

    AFFINE = "Affine"
    ROATATION = "Rotation"
    DISPLACEMENT = "DisplacementField"
    COORDINATES = "Coordinates"


@dataclass(init=False)
class TransformFromPathBase:
    """Base class for handling transforms from paths.

    Args:
        transform_path: Optional path to use for writing transforms.
    """

    _type: TransformFromPathType
    _transform_path: str | Path | None
    """
    Path to original transform, if any.
    """
    _base_path: str | Path | None
    """
    Base path for writing files.
    """

    def __init__(self, transform_path: str | Path | None = None) -> None:
        self._transform_path = None
        self._base_path = Path(transform_path) if transform_path is not None else None

    @property
    def type_of(self) -> TransformFromPathType:
        """Transform type."""
        return self._type

    @property
    def transform_path(self) -> Path:
        """Original transform path, if any."""
        if self._base_path is not None:
            return self._base_path
        if self._transform_path is not None:
            return self._transform_path
        with NamedTemporaryFile() as tmpfile:
            self._transform_path = Path(tmpfile.name)
        return self._transform_path

    @transform_path.setter
    def transform_path(self, path: str | Path | None) -> None:
        """Set the original transform path."""
        self._update_transform_path(path)

    @property
    def has_path(self) -> bool:
        """Check if the transform has an associated path."""
        return self._transform_path is not None or self._base_path is not None

    @property
    @abstractmethod
    def transform(
        self,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray] | DataArray:
        """Get the transform data."""

    def _update_transform_path(self, path: str | Path | None) -> None:
        """Update the transform path."""
        self._transform_path = Path(path) if path is not None else self._transform_path


AFFINE_2D_SHAPE = (3, 3)
AFFINE_2D_NDIMS = 3


@dataclass(init=False)
class AffineFromPath(TransformFromPathBase):
    """Supports 2D affine transforms as 3x3 numpy arrays.

    Args:
        x: 3x3 affine matrix as numpy array or path to .mat/.npy/.csv file.
        transform_path: Optional path to use for writing transforms.
    """

    _affine: np.ndarray
    """
    The affine parameters.

    Stored either as a 3x3 affine transformation matrix or
    as a tuple of (a, t, center) with a as the
    2x2 linear part of the affine transform, t as the translation,
    and center as the center of rotation.
    """

    def __init__(
        self,
        x: str | Path | np.ndarray | da.Array | tuple[np.ndarray, np.ndarray, np.ndarray],
        transform_path: str | Path | None = None,
        *,
        deshear: bool = False,
        **_,
    ) -> None:
        super().__init__(transform_path=transform_path)
        self._type = TransformFromPathType.AFFINE
        self._deshear = deshear
        if isinstance(x, str) and x.lower() == TransformCONST.IDENTITY:
            a = np.eye(2, dtype=np.float64)
            t = np.zeros(2, dtype=np.float64)
            c = np.zeros(2, dtype=np.float64)
            x = (a, t, c)
        self._affine = self._parse_affine(x)
        if isinstance(x, (str, Path)):
            self._transform_path = Path(x)

    @property
    def transform(
        self,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._affine

    @property
    def affine_matrix(self) -> np.ndarray:
        """Extract the affine transformation matrix from centered transform.

        The form is described in the ANTs documentation:
        https://github.com/ANTsX/ANTsPy/wiki/ANTs-transform-concepts-and-file-formats

        Returns:
            2D affine transformation matrix.
        """
        #
        if isinstance(self.transform, np.ndarray):
            return self.transform
        # Extract the parameters and reshape them into a 3x3 matrix
        a, t, center = self.transform
        b = t + center - a @ center
        #
        x = np.eye(3, dtype=np.float64)
        x[:2, :2] = a
        x[:2, 2] = b
        #
        return x

    def _deshear_affine(self, a: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        """Remove shear and scaling from an affine matrix.

        Uses column-preserving Gram Schmidt.

        Args:
            a: 2x2 affine matrix to deshear.
            eps: Small value to guard against near-zero scales
        """
        if not self._deshear:
            return a
        # Perform QR decomposition
        q, r = np.linalg.qr(a)
        # Force positive scales on the diagonal of R
        # (avoid reflections / sign flips)
        d = np.sign(np.diag(r))
        # don't flip near-zero
        d[np.abs(np.diag(r)) < eps] = 1.0
        d = np.diag(d)

        return q @ d  # flip columns of Q as needed

    def _coerce_affine(
        self, x: tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        #
        if isinstance(x, np.ndarray):
            x = np.asarray(x, dtype=np.float64)
            #
            if x.shape != AFFINE_2D_SHAPE:
                msg = f"Affine must be shape {AFFINE_2D_SHAPE}; got {x.shape}"
                raise ValueError(msg)
            #
            x[:2, :2] = self._deshear_affine(x[:2, :2])
            return x
        #
        if len(x) != AFFINE_2D_NDIMS:
            msg = f"Affine must be a tuple of (a, t, center); got {len(x)} elements"
            raise ValueError(msg)
        #
        x = list(x)
        x[0] = self._deshear_affine(np.asarray(x[0], dtype=np.float64))
        #
        return tuple(np.asarray(t, dtype=np.float64) for t in x)

    def _from_mat(
        self, transform_path: str | Path
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract the centered transformation matrix from a .mat file.

        Assumes a center based transform format described by ITK, also
        used in the ANTs library.

        Args:
            transform_path: Path to the .mat file containing the transformation.

        Returns:
            centered transformation as a tuple of (affine, translation, center)
            with shape ((2,2), (2,), (2,))
        """
        if not isinstance(transform_path, (str, Path)):
            msg = f"Expected string or Path for transform_path; got: {type(transform_path)!r}"
            raise TypeError(msg)

        mat_mjr_version = matfile_version(transform_path)[0]
        if mat_mjr_version > 1:
            msg = f"Unsupported .mat file version: {mat_mjr_version}. "
            raise ValueError(msg)
        xform = loadmat(str(transform_path))
        #
        transform_keys = set(xform.keys())
        #
        if not transform_keys.issubset(
            {
                "AffineTransform_double_2_2",
                "AffineTransform_float_2_2",
                "fixed",
            }
        ):
            msg = (
                "Expected 'AffineTransform_double_2_2' or "
                "'AffineTransform_float_2_2' and 'fixed' keys in .mat file; "
                f"got: {transform_keys}"
            )
            raise ValueError(msg)
        # Extract the parameters and reshape them into a 3x3 matrix
        if "AffineTransform_double_2_2" in xform:
            params = xform["AffineTransform_double_2_2"].flatten()
        else:
            params = xform["AffineTransform_float_2_2"].flatten()
        #
        center = xform["fixed"].flatten()
        #
        a = params[:4].reshape(2, 2)
        t = params[4:]
        #
        return a, t, center

    def _parse_affine(
        self,
        x: str | Path | np.ndarray | da.Array | tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        if isinstance(x, (str, Path)):
            p = Path(x)
            suf = "".join(p.suffixes).lower()
            #
            if suf.endswith(ImageIOCONST.NPY_SUFFIX):
                return self._coerce_affine(np.load(str(p)))
            #
            if suf.endswith(ImageIOCONST.CSV_SUFFIX):
                return self._coerce_affine(np.loadtxt(p, delimiter=",", ndmin=2))
            #
            if not suf.endswith(ImageIOCONST.MAT_SUFFIX):
                msg = f"Expected .mat, .npy, or .csv for affine; got: {p}"
                raise ValueError(msg)
            #
            x = self._from_mat(str(p))

        if isinstance(x, da.Array):
            x = x.compute()

        if isinstance(x, (np.ndarray, tuple)):
            return self._coerce_affine(x)

        msg = f"Cannot parse affine from: {type(x)!r}"
        raise TypeError(msg)


TRANSFORM_REGISTRY = {
    TransformFromPathType.AFFINE: AffineFromPath,
    # TransformFromPathType.DISPLACEMENT: DisplacementFieldFromPath,
}


class TransformFromPath:
    """Factory class for handling transforms."""

    _transform_types = TRANSFORM_REGISTRY

    @classmethod
    def create_transform(
        cls,
        x: TransformInputTypes | TransformFromPathBase,
        transform_path: str | Path | None = None,
        transform_type: TransformFromPathType | None = None,
        **kwargs,
    ) -> TransformFromPathBase:
        """Create a TransformFromPathBase instance from input.

        Args:
            x: Input transform (path, array, etc).
            transform_path: Optional path to use for writing transforms.
            transform_type: Optional override for transform type inference.
            **kwargs: Additional arguments passed to transform constructors.

        Returns:
            An instance of a TransformFromPathBase subclass.
        """
        #
        instance = cls()
        #
        x = x[0] if isinstance(x, list) and len(x) == 1 else x
        #
        if isinstance(x, TransformFromPathBase):
            #
            if transform_type is not None and x.type != transform_type:
                msg = (
                    f"Transform type override {transform_type} does not "
                    f"match input transform type {x.type}"
                )
                raise ValueError(msg)
            #
            if transform_path is not None:
                x.transform_path = transform_path
            #
            return x
        #
        inferred = instance._infer_transform_type(x, input_transform_type=transform_type)
        transform_class = instance.get_transform(inferred)
        #
        return transform_class(x, transform_path=transform_path, **kwargs)

    @staticmethod
    def _transform_type_from_shape(shape: tuple[int]) -> TransformFromPathType:
        """Infer transform type from array shape."""
        if shape == (3, 3):
            return TransformFromPathType.AFFINE
        return TransformFromPathType.DISPLACEMENT

    def get_transform(self, transform_type: TransformFromPathType) -> TransformFromPathBase:
        """Get the transform class for a given transform type.

        Args:
            transform_type: The type of the transform.

        Returns:
            The class implementing the transform.
        """
        transform_class = self._transform_types.get(transform_type, None)
        if transform_class is None:
            msg = f"Transform type {transform_type} is not valid."
            raise ValueError(msg)
        return transform_class

    def _transform_type_from_path(self, path: str | Path) -> TransformFromPathType:
        """Infer transform type from file path."""
        p = Path(path)
        suf = "".join(p.suffixes).lower()
        if suf.endswith((ImageIOCONST.MAT_SUFFIX, ImageIOCONST.CSV_SUFFIX)):
            return TransformFromPathType.AFFINE
        field_suffixes = (*ImageIOCONST.NIFTI_SUFFIXES, ImageIOCONST.ZARR_SUFFIX)
        if suf.endswith(field_suffixes) or p.is_dir():
            return TransformFromPathType.DISPLACEMENT
        if suf.endswith(ImageIOCONST.NPY_SUFFIX):
            # ambiguous; need to load to check shape
            arr = np.load(str(p), mmap_mode="r")
            shape = arr.shape
            del arr
            return self._transform_type_from_shape(shape)
        msg = f"Unrecognized transform path: {p}"
        raise ValueError(msg)

    def _infer_transform_type(
        self,
        x: TransformInputTypes | TransformFromPathBase,
        input_transform_type: TransformFromPathType | None = None,
    ) -> TransformFromPathType:
        """Infer transform type from input.

        Args:
            x: Input transform (path, array, etc).
            input_transform_type: Optional override for transform type
                inference.
        """
        if input_transform_type is not None:
            return input_transform_type
        if isinstance(x, str) and x.lower() == TransformCONST.IDENTITY:
            x = np.eye(3, dtype=np.float64)

        if isinstance(x, (str, Path)):
            return self._transform_type_from_path(x)

        if isinstance(x, tuple):
            return TransformFromPathType.AFFINE

        if isinstance(x, (da.Array, np.ndarray)):
            return self._transform_type_from_shape(tuple(x.shape))

        if isinstance(x, DataArray):
            return TransformFromPathType.DISPLACEMENT

        msg = f"Unsupported transform input type: {type(x)!r}"
        raise TypeError(msg)


def parse_transform_path(
    x: TransformInputTypes | TransformFromPathBase,
    transform_path: str | Path | None = None,
    **kwargs,
) -> TransformFromPathBase:
    """Factory function for handling transforms.

    Args:
        x: Input transform (path, array, etc).
        transform_path: Optional path to use for writing transforms.
        **kwargs: Additional arguments passed to transform constructors.
            For affine transforms this includes 'rotate' to indicate
            whether to rotate the axes. For displacement fields this includes
            any arguments supported by :func:`~.read_image`.

    Returns:
        An instance of a TransformFromPathBase subclass.
    """
    return TransformFromPath.create_transform(x, transform_path=transform_path, **kwargs)


def _get_spatial_axes(
    axes: list[Mapping], *, use_spatial_axes: bool = True
) -> list[dict[str, Any]]:
    """Get spatial axes from a list of axis metadata."""
    if not use_spatial_axes:
        return list(axes)
    # first check if it's a list of mappings
    if not isinstance(axes, list):
        axes = list(axes)
    #
    axes = [
        axis if isinstance(axis, Mapping) else {TransformCONST.NAME: str(axis)}
        for axis in axes
    ]
    #
    spatial_axes = [
        axis for axis in axes if axis.get(TransformCONST.TYPE) == TransformCONST.SPACE
    ]
    #
    if not spatial_axes:
        spatial_axes = [
            axis for axis in axes if axis.get(TransformCONST.NAME) != SpatialCONST.C
        ]
    #
    if not spatial_axes:
        return axes
    #
    return spatial_axes


def _spatial_indices(
    axes: list[Mapping[str, Any]],
    spatial_axes: list[Mapping[str, Any]] | None = None,
) -> list[int]:
    """Get indices of spatial axes from a list of axis metadata."""
    if spatial_axes is None:
        spatial_axes = _get_spatial_axes(axes)
    spatial_names = {axis.get(TransformCONST.NAME) for axis in spatial_axes}
    return [i for i, axis in enumerate(axes) if axis.get(TransformCONST.NAME) in spatial_names]


def _normalize_transform_parameters(
    xform: list, transform_type: str, axes: list[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Drop non-spatial parameters from inline vector/matrix transforms.

    Path-valued transforms are handled elsewhere.
    """
    vector_types = {TransformCONST.SCALE, TransformCONST.TRANSLATION}
    matrix_types = {TransformCONST.ROTATION, TransformCONST.AFFINE}
    #
    if transform_type not in vector_types | matrix_types:
        return xform
    #
    if transform_type in vector_types:
        idx = _spatial_indices(axes)
        if len(xform) == len(idx):
            return list(xform)

        if len(xform) == len(axes):
            return [xform[i] for i in idx]

        msg = (
            "Could not resolve vector-valued transformation. "
            f"Expected length {len(idx)} "
            f"for spatial axes or {len(axes)} for all axes; got {len(xform)}."
        )
        raise ValueError(msg)
    matrix = [list(row) for row in xform]
    keep = _spatial_indices(axes)
    #
    n_spatial = len(keep)
    n_all = len(axes)

    dims = (len(matrix), len(matrix[0]) if matrix else 0)

    # Full-axis rotation: n x n -> spatial x spatial.
    if transform_type == TransformCONST.ROTATION:
        if dims == (n_spatial, n_spatial):
            return matrix
        if dims == (n_all, n_all):
            return [[matrix[i][j] for j in keep] for i in keep]
    #
    if transform_type == TransformCONST.AFFINE:
        if dims == (n_spatial, n_spatial + 1):
            return matrix
        # homogeneous full-axis affine: (n_spatial + 1) x (n_spatial + 1) ->
        # spatial x (spatial + 1).
        if dims == (n_spatial + 1, n_spatial + 1):
            return matrix[:n_spatial]
        # Full-axis affine: n x (n + 1) -> spatial x (spatial + 1).
        if dims == (n_all, n_all + 1):
            return [[matrix[i][j] for j in keep] + [matrix[i][-1]] for i in keep]

    msg = (
        "Could not resolve matrix-valued transformation. "
        f"Transform={matrix!r}. Expected spatial or full-axis matrix; "
        f"got shape {dims}."
    )
    raise ValueError(msg)


def _reorder_affine_axes(
    matrix: list[list[float]], declared: list[str], spatial_axes: list[Mapping[str, Any]]
) -> list[list[float]]:
    """Re-express a spatial affine written on the ``declared`` axes on ``spatial_axes``.

    The map is unchanged; its rows and its linear columns move to the order of
    ``spatial_axes``, and the translation column stays last.
    """
    names = [axis[TransformCONST.NAME] for axis in spatial_axes]
    declared = list(declared)
    if sorted(declared) != sorted(names):
        msg = (
            f"Affine axes {declared} must be a permutation of the spatial axes {names} of "
            "the image."
        )
        raise ValueError(msg)
    #
    order = [declared.index(name) for name in names]
    return [[matrix[i][j] for j in order] + [matrix[i][-1]] for i in order]


def _normalize_transform(
    axes: list[Mapping[str, Any]],
    transform: Mapping[str, Any],
    input_name: str = SpatialCONST.INTRINSIC,
    output_name: str = SpatialDataCONST.GLOBAL_CS,
    reference_path: str | Path | None = None,
) -> dict:
    """Normalize a transform dictionary."""
    transform_type = transform.get(TransformCONST.TYPE)
    #
    input_name = transform.get(TransformCONST.INPUT, input_name)
    output_name = transform.get(TransformCONST.OUTPUT, output_name)
    spatial_axes = _get_spatial_axes(axes)
    #
    output_transform = {TransformCONST.TYPE: transform_type}
    output_transform[TransformCONST.INPUT] = {
        TransformCONST.NAME: input_name,
        TransformCONST.AXES: spatial_axes,
    }
    output_transform[TransformCONST.OUTPUT] = {
        TransformCONST.NAME: output_name,
        TransformCONST.AXES: spatial_axes,
    }
    #
    if transform_type == TransformCONST.IDENTITY:
        return output_transform

    if transform_type == TransformCONST.SEQUENCE:
        output_transform[TransformCONST.TRANSFORMATIONS] = [
            _normalize_transform(
                axes=axes,
                transform=t,
                input_name=input_name,
                output_name=output_name,
                reference_path=reference_path,
            )
            for t in transform.get(TransformCONST.TRANSFORMATIONS, [])
        ]
        return output_transform

    if transform_type == TransformCONST.BIJECTION:
        output_transform[TransformCONST.FORWARD] = _normalize_transform(
            axes=axes,
            transform=transform.get(TransformCONST.FORWARD, {}),
            input_name=input_name,
            output_name=output_name,
            reference_path=reference_path,
        )
        output_transform[TransformCONST.INVERSE] = _normalize_transform(
            axes=axes,
            transform=transform.get(TransformCONST.INVERSE, {}),
            input_name=output_name,
            output_name=input_name,
            reference_path=reference_path,
        )
        return output_transform

    #
    path = transform.get(TransformCONST.PATH)
    input_transform = transform.get(transform_type)
    #
    if path is not None:
        resolved = _resolve_path(path, reference_path)
        if transform_type == TransformCONST.ROTATION:
            msg = "Rotation from path not yet supported."
            raise NotImplementedError(msg)
        if transform_type in {TransformCONST.ROTATION, TransformCONST.AFFINE}:
            input_transform = parse_transform_path(resolved)
            input_transform = input_transform.affine_matrix.tolist()
        else:
            output_transform[TransformCONST.PATH] = resolved
    #
    if input_transform is not None:
        parameters = _normalize_transform_parameters(input_transform, transform_type, axes)
        # an affine step may declare the axis order its matrix is written in
        declared = transform.get(TransformCONST.AXES)
        if transform_type == TransformCONST.AFFINE and declared is not None:
            parameters = _reorder_affine_axes(parameters, declared, spatial_axes)
        output_transform[transform_type] = parameters
    #
    if path is None and input_transform is None:
        msg = (
            f"Transform of type {transform_type} must have either inline "
            "parameters or a path to parameters."
        )
        raise ValueError(msg)
    #
    return output_transform


def validate_transform_dict(
    image: DataArray | None = None,
    axes: list[Mapping[str, Any]] | None = None,
    transform: Mapping[str, Any] | None = None,
    input_name: str = SpatialCONST.INTRINSIC,
    output_name: str = SpatialDataCONST.GLOBAL_CS,
    reference_path: str | Path | None = None,
) -> dict:
    """Normalize transform dictionary into a SpatialData transform dictionary.

    Args:
        image: Image used to infer axes if `axes` is not provided.
        axes: Full image axes from OME-Zarr metadata.
        transform: Single transform dictionary. If None, identity is used.
        input_name: Name of the input coordinate system.
        output_name: Name of the output coordinate system.
        reference_path: Optional path to resolve relative paths in the
            transform dictionary.

    Returns:
        SpatialData-compatible transform dictionary.
    """
    if axes is None:
        if image is None:
            msg = "Must provide either `image` or `axes`."
            raise ValueError(msg)
        axes = ImageProperties.from_spatial_image(image).axes

    if transform is None:
        transform = {TransformCONST.TYPE: TransformCONST.IDENTITY}

    return _normalize_transform(
        axes=axes,
        transform=transform,
        input_name=input_name,
        output_name=output_name,
        reference_path=reference_path,
    )


def _transform_from_xarray(image: DataArray) -> dict:
    """Get the transformation from a spatial image.

    Args:
        image: The spatial image.
    """
    properties = ImageProperties.from_spatial_image(image)
    prop_dict = properties.as_dict
    #
    transformations = []
    #
    if prop_dict[SpatialCONST.SPACING] != [1.0] * properties.ndim:
        transform = {
            TransformCONST.TYPE: TransformCONST.SCALE,
            TransformCONST.SCALE: [properties.spacing[i] for i in range(properties.ndim)],
        }
        transformations.append(transform)
    #
    if prop_dict[SpatialCONST.ORIGIN] != [SpatialCONST.PIXEL_CENTER] * properties.ndim:
        transform = {
            TransformCONST.TYPE: TransformCONST.TRANSLATION,
            TransformCONST.TRANSLATION: [properties.origin[i] for i in range(properties.ndim)],
        }
        transformations.append(transform)
    #
    if not transformations:
        return {TransformCONST.TYPE: TransformCONST.IDENTITY}
    if len(transformations) > 1:
        return {
            TransformCONST.TYPE: TransformCONST.SEQUENCE,
            TransformCONST.TRANSFORMATIONS: transformations,
        }
    return transformations[0]
