"""
Docstring for sidus.shared.transform_types
"""

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import MutableMapping, Optional, Sequence, TypeAlias, Union

import dask.array as da
import numpy as np
from scipy.io.matlab import matfile_version
from scipy.io import loadmat
from xarray import DataArray

from sidus.io._utils import _resolve_path
from sidus.tools.sdata_utils._images import ImageProperties


class TransformFromPathType(str, Enum):
    """Types of transforms supported."""

    AFFINE = "Affine"
    ROATATION = "Rotation"
    DISPLACEMENT = "DisplacementField"
    COORDINATES = "Coordinates"


@dataclass(init=False)
class TransformFromPathBase:
    """
    Base class for handling transforms from paths.

    Args:
        transform_path: Optional path to use for writing transforms.
    """

    _type: TransformFromPathType
    _transform_path: Optional[Union[str, Path]]
    """
    Path to original transform, if any.
    """
    _base_path: Optional[Union[str, Path]]
    """
    Base path for writing files.
    """

    def __init__(self, transform_path: Optional[Union[str, Path]] = None):
        self._transform_path = None
        self._base_path = (
            Path(transform_path) if transform_path is not None else None
        )

    @property
    def type(self) -> TransformFromPathType:
        """Transform type."""
        return self._type

    @property
    def transform_path(self) -> Optional[Path]:
        """Original transform path, if any."""
        if self._base_path is not None:
            return self._base_path
        if self._transform_path is not None:
            return self._transform_path
        with NamedTemporaryFile() as tmpfile:
            self._transform_path = Path(tmpfile.name)
        return self._transform_path

    @transform_path.setter
    def transform_path(self, path: Optional[Union[str, Path]]):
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
    ) -> Union[
        np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], DataArray
    ]:
        """Get the transform data."""

    def _update_transform_path(self, path: Optional[Union[str, Path]]):
        """Update the transform path."""
        self._transform_path = (
            Path(path) if path is not None else self._transform_path
        )


TransformInputTypes: TypeAlias = Union[
    str,
    Path,
    np.ndarray,
    da.Array,
    TransformFromPathBase,
    list,
    tuple[np.ndarray, np.ndarray, np.ndarray],
]


@dataclass(init=False)
class AffineFromPath(TransformFromPathBase):
    """
    Supports 2D affine transforms as 3x3 numpy arrays.

    Args:
        x: 3x3 affine matrix as numpy array or path to .mat/.npy file.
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
        x: Union[
            str,
            Path,
            np.ndarray,
            da.Array,
            tuple[np.ndarray, np.ndarray, np.ndarray],
        ],
        transform_path: Optional[Union[str, Path]] = None,
        deshear: bool = False,
        **_,
    ):
        super().__init__(transform_path=transform_path)
        self._type = TransformFromPathType.AFFINE
        self._deshear = deshear
        if isinstance(x, str) and x.lower() == "identity":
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
    ) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return self._affine

    @property
    def affine_matrix(self) -> np.ndarray:
        """
        Extract the affine transformation matrix from centered transform object.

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
        """
        Remove shear and scaling from an affine matrix

        Uses column-preserving Gram–Schmidt.

        Args:
            a: 2x2 affine matrix to deshear.
            eps: Small value to guard against near-zero scales.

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
        self, x: Union[tuple, np.ndarray]
    ) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        #
        if isinstance(x, np.ndarray):
            x = np.asarray(x, dtype=np.float64)
            #
            if x.shape != (3, 3):
                raise ValueError(f"Affine must be shape (3,3); got {x.shape}")
            #
            x[:2, :2] = self._deshear_affine(x[:2, :2])
            return x
        #
        if len(x) != 3:
            raise ValueError(
                f"Affine must be a tuple of (a, t, center); got {len(x)} "
                "elements"
            )
        #
        x = list(x)
        x[0] = self._deshear_affine(np.asarray(x[0], dtype=np.float64))
        #
        return tuple(np.asarray(t, dtype=np.float64) for t in x)

    def _from_mat(
        self, transform_path: Union[str, Path]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract the centered transformation matrix from a .mat file.

        Assumes a center based transform format described by ITK, also
        used in the ANTs library.

        Args:
            transform_path: Path to the .mat file containing the transformation.

        Returns:
            centered transformation as a tuple of (affine, translation, center)
            with shape ((2,2), (2,), (2,))
        """
        if not isinstance(transform_path, (str, Path)):
            raise TypeError(
                "Expected string or Path for transform_path; "
                f"got: {type(transform_path)!r}"
            )

        mat_mjr_version = matfile_version(transform_path)[0]
        if mat_mjr_version > 1:
            raise ValueError(
                f"Unsupported .mat file version: {mat_mjr_version}. "
            )
        xform = loadmat(str(transform_path))
        #
        transform_keys = set(list(xform.keys()))
        #
        if not transform_keys.issubset(
            set(
                [
                    "AffineTransform_double_2_2",
                    "AffineTransform_float_2_2",
                    "fixed",
                ]
            )
        ):
            raise ValueError(
                "Expected 'AffineTransform_double_2_2' or "
                "'AffineTransform_float_2_2' and 'fixed' keys in .mat file; "
                f"got: {transform_keys}"
            )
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
        x: Union[
            str,
            Path,
            np.ndarray,
            da.Array,
            tuple[np.ndarray, np.ndarray, np.ndarray],
        ],
    ) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if isinstance(x, (str, Path)):
            p = Path(x)
            suf = "".join(p.suffixes).lower()
            #
            if suf.endswith(".npy"):
                return self._coerce_affine(np.load(str(p)))
            #
            if not suf.endswith(".mat"):
                raise ValueError(f"Expected .mat or .npy for affine; got: {p}")
            #
            x = self._from_mat(str(p))

        if isinstance(x, da.Array):
            x = x.compute()

        if isinstance(x, (np.ndarray, tuple)):
            return self._coerce_affine(x)

        raise TypeError(f"Cannot parse affine from: {type(x)!r}")


TRANSFORM_REGISTRY = {
    TransformFromPathType.AFFINE: AffineFromPath,
    # TransformFromPathType.DISPLACEMENT: DisplacementFieldFromPath,
}


class TransformFromPath:
    """
    Factory class for handling transforms.
    """

    _transform_types = TRANSFORM_REGISTRY

    @classmethod
    def create_transform(
        cls,
        x: TransformInputTypes,
        transform_path: Optional[str | Path] = None,
        transform_type: Optional[TransformFromPathType] = None,
        **kwargs,
    ) -> TransformFromPathBase:
        """
        Create a TransformFromPathBase instance from input.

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
            if transform_type is not None:
                #
                if x.type != transform_type:
                    raise ValueError(
                        f"Transform type override {transform_type} does not "
                        f"match input transform type {x.type}"
                    )
            #
            if transform_path is not None:
                x.transform_path = transform_path
            #
            return x
        #
        inferred = instance._infer_transform_type(
            x, input_transform_type=transform_type
        )
        transform_class = instance.get_transform(inferred)
        #
        return transform_class(x, transform_path=transform_path, **kwargs)

    @staticmethod
    def _transform_type_from_shape(shape: tuple[int]) -> TransformFromPathType:
        """Infer transform type from array shape."""
        if shape == (3, 3):
            return TransformFromPathType.AFFINE
        return TransformFromPathType.DISPLACEMENT

    def get_transform(
        self, transform_type: TransformFromPathType
    ) -> TransformFromPathBase:
        """
        Get the transform class for a given transform type.

        Args:
            transform_type: The type of the transform.

        Returns:
            The class implementing the transform.
        """
        transform_class = self._transform_types.get(transform_type, None)
        if transform_class is None:
            raise ValueError(f"Transform type {transform_type} is not valid.")
        return transform_class

    def _transform_type_from_path(
        self, path: Union[str, Path]
    ) -> TransformFromPathType:
        """Infer transform type from file path."""
        p = Path(path)
        suf = "".join(p.suffixes).lower()
        if suf.endswith(".mat"):
            return TransformFromPathType.AFFINE
        if (
            suf.endswith((".nii", ".nii.gz"))
            or suf.endswith(".zarr")
            or p.is_dir()
        ):
            return TransformFromPathType.DISPLACEMENT
        if suf.endswith(".npy"):
            # ambiguous; need to load to check shape
            arr = np.load(str(p), mmap_mode="r")
            shape = arr.shape
            del arr
            return self._transform_type_from_shape(shape)
        raise ValueError(f"Unrecognized transform path: {p}")

    def _infer_transform_type(
        self,
        x: TransformInputTypes,
        input_transform_type: Optional[TransformFromPathType] = None,
    ) -> TransformFromPathType:
        """
        Infer transform type from input.

        Args:
            x: Input transform (path, array, etc).
            input_transform_type: Optional override for transform type
                inference.
        """
        if input_transform_type is not None:
            return input_transform_type
        if isinstance(x, str) and x.lower() == "identity":
            x = np.eye(3, dtype=np.float64)

        # if isinstance(x, list):
        #    return TransformFromPathType.COMPOSITE

        if isinstance(x, (str, Path)):
            return self._transform_type_from_path(x)

        if isinstance(x, tuple):
            return TransformFromPathType.AFFINE

        if isinstance(x, (da.Array, np.ndarray)):
            return self._transform_type_from_shape(tuple(x.shape))

        if isinstance(x, DataArray):
            return TransformFromPathType.DISPLACEMENT

        raise TypeError(f"Unsupported transform input type: {type(x)!r}")


def parse_transform_path(
    x: TransformInputTypes,
    transform_path: Optional[Union[str, Path]] = None,
    **kwargs,
) -> TransformFromPathBase:
    """
    Factory function for handling transforms.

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
    return TransformFromPath.create_transform(
        x, transform_path=transform_path, **kwargs
    )


def _get_spatial_axes(
    axes: Sequence[Mapping], use_spatial_axes: bool = True
) -> list[Mapping]:
    """Get spatial axes from a list of axis metadata."""
    if not use_spatial_axes:
        return list(axes)
    # first check if it's a list of mappings
    if not isinstance(axes, list):
        axes = list(axes)
    #
    axes = [
        axis if isinstance(axis, Mapping) else {"name": str(axis)}
        for axis in axes
    ]
    #
    spatial_axes = [axis for axis in axes if axis.get("type") == "space"]
    #
    if not spatial_axes:
        spatial_axes = [axis for axis in axes if axis.get("name") != "c"]
    #
    if not spatial_axes:
        return axes
    #
    return spatial_axes


def _spatial_indices(
    axes: Sequence[Mapping], spatial_axes: Sequence[Mapping] = None
) -> list[int]:
    """Get indices of spatial axes from a list of axis metadata."""
    if spatial_axes is None:
        spatial_axes = _get_spatial_axes(axes)
    spatial_names = {axis.get("name") for axis in spatial_axes}
    return [
        i for i, axis in enumerate(axes) if axis.get("name") in spatial_names
    ]


def _normalize_transform_parameters(
    xform: list, transform_type: str, axes: Sequence[Mapping]
) -> MutableMapping:
    """
    Drop non-spatial parameters from inline vector/matrix transforms.
    Path-valued transforms are handled elsewhere.
    """
    if transform_type not in {"scale", "translation", "rotation", "affine"}:
        return xform
    #
    if transform_type in {"scale", "translation"}:
        idx = _spatial_indices(axes)
        if len(xform) == len(idx):
            return list(xform)

        if len(xform) == len(axes):
            return [xform[i] for i in idx]

        raise ValueError(
            "Could not resolve vector-valued transformation. "
            f"Expected length {len(idx)} "
            f"for spatial axes or {len(axes)} for all axes; got {len(xform)}."
        )

    matrix = [list(row) for row in xform]
    keep = _spatial_indices(axes)
    #
    n_spatial = len(keep)
    n_all = len(axes)

    dims = (len(matrix), len(matrix[0]) if matrix else 0)

    # Full-axis rotation: n x n -> spatial x spatial.
    if transform_type == "rotation":
        if dims == (n_spatial, n_spatial):
            return matrix
        if dims == (n_all, n_all):
            return [[matrix[i][j] for j in keep] for i in keep]
    #
    if transform_type == "affine":
        if dims == (n_spatial, n_spatial + 1):
            return matrix
        # homogeneous full-axis affine: (n_spatial + 1) x (n_spatial + 1) ->
        # spatial x (spatial + 1).
        if dims == (n_spatial + 1, n_spatial + 1):
            return matrix[:n_spatial]
        # Full-axis affine: n x (n + 1) -> spatial x (spatial + 1).
        if dims == (n_all, n_all + 1):
            return [
                [matrix[i][j] for j in keep] + [matrix[i][-1]] for i in keep
            ]

    raise ValueError(
        "Could not resolve matrix-valued transformation. "
        f"Transform={matrix!r}. Expected spatial or full-axis matrix; "
        f"got shape {dims}."
    )


def _normalize_transform(
    axes: Sequence[Mapping],
    transform: Mapping,
    input_name: str = "intrinsic",
    output_name: str = "global",
    reference_path: Optional[str | Path] = None,
) -> dict:
    """Normalize a transform dictionary."""
    transform_type = transform.get("type")
    #
    input_name = transform.get("input", input_name)
    output_name = transform.get("output", output_name)
    spatial_axes = _get_spatial_axes(axes)
    #
    output_transform = {"type": transform_type}
    output_transform["input"] = {"name": input_name, "axes": spatial_axes}
    output_transform["output"] = {"name": output_name, "axes": spatial_axes}
    #
    if transform_type == "identity":
        return output_transform

    if transform_type == "sequence":
        output_transform["transformations"] = [
            _normalize_transform(
                axes=axes,
                transform=t,
                input_name=input_name,
                output_name=output_name,
                reference_path=reference_path,
            )
            for t in transform.get("transformations", [])
        ]
        return output_transform

    if transform_type == "bijection":
        output_transform["forward"] = _normalize_transform(
            axes=axes,
            transform=transform.get("forward", {}),
            input_name=input_name,
            output_name=output_name,
            reference_path=reference_path,
        )
        output_transform["inverse"] = _normalize_transform(
            axes=axes,
            transform=transform.get("inverse", {}),
            input_name=output_name,
            output_name=input_name,
            reference_path=reference_path,
        )
        return output_transform

    #
    path = transform.get("path")
    input_transform = transform.get(transform_type)
    #
    if path is not None:
        resolved = _resolve_path(path, reference_path)
        if transform_type == "rotation":
            raise NotImplementedError("Rotation from path not yet supported.")
        if transform_type in {"rotation", "affine"}:
            input_transform = parse_transform_path(resolved)
            input_transform = input_transform.affine_matrix.tolist()
        else:
            output_transform["path"] = resolved
    #
    if input_transform is not None:
        output_transform[transform_type] = _normalize_transform_parameters(
            input_transform, transform_type, axes
        )
    #
    if path is None and input_transform is None:
        raise ValueError(
            f"Transform of type {transform_type} must have either inline "
            "parameters or a path to parameters."
        )
    #
    return output_transform


def validate_transform_dict(
    image: Optional[DataArray] = None,
    axes: Optional[list[Mapping]] = None,
    transform: Optional[Mapping] = None,
    input_name: str = "intrinsic",
    output_name: str = "global",
    reference_path: Optional[str | Path] = None,
) -> dict:
    """
    Normalize an NGFF-ish transform dictionary into a SpatialData-compatible
    transform dictionary.

    Parameters
    ----------
    image
        Image used to infer axes if `axes` is not provided.
    axes
        Full image axes from OME-Zarr metadata.
    transform
        Single transform dictionary. If None, identity is used.
    input_name, output_name
        Defaults used when the transform does not define input/output.
    reference_path
        Zarr group/store path used to resolve relative transform paths.

    Returns
    -------
    dict
        SpatialData-compatible transform dictionary.
    """
    if axes is None:
        if image is None:
            raise ValueError("Must provide either `image` or `axes`.")
        axes = ImageProperties.from_spatial_image(image).axes

    if transform is None:
        transform = {"type": "identity"}

    output = _normalize_transform(
        axes=axes,
        transform=transform,
        input_name=input_name,
        output_name=output_name,
        reference_path=reference_path,
    )

    #
    return output


def _transform_from_xarray(image: DataArray) -> dict:
    """
    Get the transformation from a spatial image.

    Args:
        image: The spatial image.
    """
    properties = ImageProperties.from_spatial_image(image)
    prop_dict = properties.as_dict
    #
    transformations = []
    #
    if prop_dict["spacing"] != [1.0] * properties.ndim:
        transform = {
            "type": "scale",
            "scale": [properties.spacing[i] for i in range(properties.ndim)],
        }
        transformations.append(transform)
    #
    if prop_dict["origin"] != [0.5] * properties.ndim:
        transform = {
            "type": "translation",
            "translation": [
                properties.origin[i] for i in range(properties.ndim)
            ],
        }
        transformations.append(transform)
    #
    if not transformations:
        return {"type": "identity"}
    if len(transformations) > 1:
        return {
            "type": "sequence",
            "transformations": transformations,
        }
    return transformations[0]
