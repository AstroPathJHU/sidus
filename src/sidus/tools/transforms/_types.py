"""
Docstring for sidus.shared.transform_types
"""

from abc import abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional, Union

import dask.array as da
import numpy as np
from scipy.io.matlab import matfile_version
from scipy.io import loadmat
from xarray import DataArray

from sidus.io._images import read_image


class TransformType(str, Enum):
    """Types of transforms supported."""

    AFFINE = "AffineTransform"
    DISPLACEMENT = "DisplacementFieldTransform"
    COMPOSITE = "CompositeTransform"


@dataclass(init=False)
class TransformBase:
    """
    Base class for transforms.

    Args:
        transform_path: Optional path to use for writing transforms.
    """

    _type: TransformType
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
    def type(self) -> TransformType:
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


TransformInputTypes = Union[
    str,
    Path,
    np.ndarray,
    da.Array,
    TransformBase,
    list,
    tuple[np.ndarray, np.ndarray, np.ndarray],
]


@dataclass(init=False)
class AffineTransform(TransformBase):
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
        self._type = TransformType.AFFINE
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


@dataclass(init=False)
class DisplacementFieldTransform(TransformBase):
    """
    Supports 2D vector fields.

    Accepted shapes (component axis first or last):
      2D: (2,H,W) or (H,W,2)

    Internally we store:
      - dask array

    Args:
        x: Displacement field as numpy/dask array or path to
            .nii/.nii.gz/.npy/.zarr file.
        transform_path: Optional path to use for writing transforms.
    """

    _displacement_field: DataArray

    def __init__(
        self,
        x: Union[str, Path, np.ndarray, da.Array],
        transform_path: Optional[Union[str, Path]] = None,
        **kwargs,
    ):
        super().__init__(transform_path=transform_path)
        self._type = TransformType.DISPLACEMENT
        self._displacement_field = self._parse_displacement_field(x, **kwargs)
        if isinstance(x, (str, Path)):
            self._transform_path = Path(x)

    @property
    def transform(self) -> DataArray:
        return self._displacement_field

    def _parse_displacement_field(
        self,
        x: Union[str, Path, np.ndarray, da.Array],
        **kwargs,
    ) -> DataArray:
        #
        x = read_image(x, **kwargs)
        #
        if len(x.shape) != 3:
            raise ValueError(
                f"Displacement field must be 2D with components; got {x.shape}"
            )
        #
        if x.shape[0] != 2:
            raise ValueError(
                f"Displacement field first axis must be 2 (x,y); got {x.shape}"
            )
        #
        return x


@dataclass(init=False)
class CompositeTransform(TransformBase):
    """
    A class for handling composite transforms (affine + displacement).

    Args:
        x: List of transforms to compose.
        transform_path: Optional path to use for writing transforms.
            Should be a directory the files will be written with
            "<transform_type><index>.<suffix>" naming.
    """

    def __init__(
        self,
        x: TransformInputTypes,
        transform_path: Optional[Union[str, Path]] = None,
        **_,
    ):
        super().__init__(transform_path=transform_path)
        self._type = TransformType.COMPOSITE
        self._transforms = self._parse_transforms(x)
        self.transform_path = transform_path

    @property
    def transform(self) -> list[TransformBase]:
        return self._transforms

    def _parse_transforms(self, x: TransformInputTypes) -> list[TransformBase]:
        """
        Parse a list of transforms into TransformBase instances.
        """
        if isinstance(x, TransformBase) and x.type == TransformType.COMPOSITE:
            x = x.transform
        #
        x = [x] if not isinstance(x, list) else x
        #
        return [transform(t) for t in x]

    def _update_transform_path(self, path: Optional[Union[str, Path]]):
        """Update the transform path."""
        if path is None:
            return
        #
        super()._update_transform_path(path)
        #
        for i, t in enumerate(self._transforms):
            t.transform_path = Path(str(self._transform_path) + f"_{i}")


TRANSFORM_REGISTRY = {
    TransformType.AFFINE: AffineTransform,
    TransformType.DISPLACEMENT: DisplacementFieldTransform,
    TransformType.COMPOSITE: CompositeTransform,
}


class TransformFactory:
    """
    Factory class for handling transforms.
    """

    _transform_types = TRANSFORM_REGISTRY

    @classmethod
    def create(
        cls,
        x: TransformInputTypes,
        transform_path: Optional[Union[str, Path]] = None,
        override: Optional[TransformType] = None,
        **kwargs,
    ) -> TransformBase:
        """
        Create a TransformBase instance from input.
        Args:
            x: Input transform (path, array, etc).
            transform_path: Optional path to use for writing transforms.

        Returns:
            An instance of a TransformBase subclass.
        """
        #
        instance = cls()
        #
        x = x[0] if isinstance(x, list) and len(x) == 1 else x
        #
        if isinstance(x, TransformBase):
            #
            if override is not None:
                #
                if x.type != override:
                    if override == TransformType.COMPOSITE:
                        return CompositeTransform(
                            x, transform_path=transform_path, **kwargs
                        )
                    raise ValueError(
                        f"Transform type override {override} does not match "
                        f"input transform type {x.type}"
                    )
            #
            if transform_path is not None:
                x.transform_path = transform_path
            #
            return x
        #
        inferred = instance._infer_transform_type(x, override=override)
        transform_class = instance.get_transform(inferred)
        #
        return transform_class(x, transform_path=transform_path, **kwargs)

    @staticmethod
    def _transform_type_from_shape(shape: tuple[int]) -> TransformType:
        """Infer transform type from array shape."""
        if shape == (3, 3):
            return TransformType.AFFINE
        return TransformType.DISPLACEMENT

    def get_transform(
        self, transform_type: TransformType
    ) -> type[TransformBase]:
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
    ) -> TransformType:
        """Infer transform type from file path."""
        p = Path(path)
        suf = "".join(p.suffixes).lower()
        if suf.endswith(".mat"):
            return TransformType.AFFINE
        if (
            suf.endswith((".nii", ".nii.gz"))
            or suf.endswith(".zarr")
            or p.is_dir()
        ):
            return TransformType.DISPLACEMENT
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
        override: Optional[TransformType] = None,
    ) -> TransformType:
        """Infer transform type from input."""
        if override is not None:
            return override

        if isinstance(x, str) and x.lower() == "identity":
            x = np.eye(3, dtype=np.float64)

        if isinstance(x, list):
            return TransformType.COMPOSITE

        if isinstance(x, (str, Path)):
            return self._transform_type_from_path(x)

        if isinstance(x, tuple):
            return TransformType.AFFINE

        if isinstance(x, (da.Array, np.ndarray)):
            return self._transform_type_from_shape(tuple(x.shape))

        if isinstance(x, DataArray):
            return TransformType.DISPLACEMENT

        raise TypeError(f"Unsupported transform input type: {type(x)!r}")


def transform(
    x: TransformInputTypes,
    transform_path: Optional[Union[str, Path]] = None,
    **kwargs,
) -> TransformBase:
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
        An instance of a TransformBase subclass.
    """
    return TransformFactory.create(x, transform_path=transform_path, **kwargs)
