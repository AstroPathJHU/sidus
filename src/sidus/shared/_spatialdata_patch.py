"""Patch SpatialData to add support for displacement field transforms."""

from pathlib import Path
from typing import Any, Self

import numpy as np
import spatialdata
from numpy.typing import NDArray
from spatialdata.models._utils import ValidAxis_t
from spatialdata.transformations import BaseTransformation
from spatialdata.transformations.ngff.ngff_coordinate_system import (
    NgffCoordinateSystem,
)
from spatialdata.transformations.ngff.ngff_transformations import (
    NgffAffine,
    NgffBaseTransformation,
)
from xarray import DataArray

from sidus.io.loaders._images import read_image

DISPLACEMENT_SHAPE = 3
DISPLACEMENT_NDIMS = 2


def _read_displacement_field(path: str | Path) -> DataArray:
    """Reads the displacement field from the given path and validates it."""
    x = read_image(path)
    #
    if len(x.shape) != DISPLACEMENT_SHAPE:
        msg = (
            f"Displacement field must be {DISPLACEMENT_SHAPE}D with; "
            f"got {x.shape}"
        )
        raise ValueError(msg)
    #
    if x.shape[0] != DISPLACEMENT_NDIMS:
        msg = (
            "Displacement field first axis must be "
            f"{DISPLACEMENT_NDIMS} (x,y); got {x.shape}"
        )
        raise ValueError(msg)
    #
    return x


class NgffDisplacements(NgffBaseTransformation):
    """Displacement field transform."""

    def __init__(
        self,
        path: str | Path | None = None,
        interpolation: str | None = None,
        input_coordinate_system: NgffCoordinateSystem | None = None,
        output_coordinate_system: NgffCoordinateSystem | None = None,
    ) -> None:
        """Init the NgffAffine object.

        Args:
            path: Path to the displacement field.
            interpolation: Interpolation method to be used after
                applying the transform.
            input_coordinate_system: Input coordinate system of the
                transformation.
            output_coordinate_system: Output coordinate system of the
                transformation.
        """
        super().__init__(input_coordinate_system, output_coordinate_system)
        #
        self.path = Path(path)
        self.interpolation = interpolation

    def _repr_transformation_description(self, indent: int = 0) -> str:
        s = ""
        s += f"{self._indent(indent)}path: {self.path!s}\n"
        s += f"{self._indent(indent)}interpolation: {self.interpolation}\n"
        return s

    @classmethod
    def _from_dict(cls, d: dict[str, Any]) -> Self:
        return cls(
            path=d["path"],
            interpolation=d.get("interpolation"),
        )

    def to_dict(self) -> dict[str, Any]:
        d = {
            "type": "displacements",
            "path": str(self.path),
            "interpolation": self.interpolation,
        }
        self._update_dict_with_input_output_cs(d)
        return d

    def inverse(self) -> NgffBaseTransformation:
        raise NotImplementedError

    def _get_and_validate_axes(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        input_axes, output_axes = self._get_axes_from_coordinate_systems()
        if input_axes != output_axes:
            msg = "Input and output coordinate systems are not compatible"
            raise ValueError(msg)
        return input_axes, output_axes

    def transform_points(
        self, points: NDArray[np.floating[Any]]
    ) -> NDArray[np.floating[Any]]:
        """Apply the displacement field transformation to the given points.

        Args:
            points: A numpy array of shape (n_points, n_dims) representing the
                coordinates of the points to be transformed.
        """
        raise NotImplementedError

    def to_affine(self) -> NgffAffine:
        raise NotImplementedError


class NgffBijection(NgffBaseTransformation):
    """Class for holding bijection transformations.

    Args:
        forward: The forward transformation.
        inverse: The inverse transformation.
        input_coordinate_system: Input coordinate system of the
            transformation.
        output_coordinate_system: Output coordinate system of the
            transformation.
    """

    def __init__(
        self,
        forward: dict[str, Any] | NgffBaseTransformation,
        inverse: dict[str, Any] | NgffBaseTransformation,
        input_coordinate_system: NgffCoordinateSystem | None = None,
        output_coordinate_system: NgffCoordinateSystem | None = None,
    ) -> None:
        #
        super().__init__(input_coordinate_system, output_coordinate_system)
        #
        if isinstance(forward, NgffBaseTransformation):
            self.forward = forward
        else:
            self.forward = NgffBaseTransformation.from_dict(forward)

        if isinstance(inverse, NgffBaseTransformation):
            self._inverse = inverse
        else:
            self._inverse = NgffBaseTransformation.from_dict(inverse)

    def _repr_transformation_description(self, indent: int = 0) -> str:
        # pylint: disable=protected-access
        s = ""
        s += f"{self._indent(indent)}forward: \n"
        s += f"{self.forward._repr_indent(indent=indent + 1)}\n"
        s += f"{self._indent(indent)}inverse: \n"
        s += f"{self._inverse._repr_indent(indent=indent + 1)}"
        return s

    @classmethod
    def _from_dict(cls, d: dict[str, Any]) -> Self:
        return cls(forward=d["forward"], inverse=d["inverse"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "bijection",
            "forward": self.forward.to_dict(),
            "inverse": self._inverse.to_dict(),
        }

    def _get_and_validate_axes(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        input_axes, output_axes = self._get_axes_from_coordinate_systems()
        if input_axes != output_axes:
            msg = (
                "Input and output coordinate systems are not compatible: "
                f"input_axes={input_axes}, output_axes={output_axes}"
            )
            raise ValueError(msg)
        return input_axes, output_axes

    def transform_points(
        self, points: NDArray[np.floating[Any]]
    ) -> NDArray[np.floating[Any]]:
        return self.forward.transform_points(points)

    def to_affine(self) -> NgffAffine:
        raise NotImplementedError

    def inverse(self) -> NgffBaseTransformation:
        return self._inverse


class Displacements(BaseTransformation):
    """Class for holding the displacement field transformations.

    Args:
        path: Path to the displacement field file.
        displacements: The displacement field values as a DataArray. Should
            have shape (2, n spatial axes).
        interpolation: Interpolation method to be used after applying the
            transform.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        displacements: NDArray[np.floating[Any]] | None = None,
        interpolation: str | None = None,
    ) -> None:
        #
        if path is None and displacements is None:
            msg = (
                "Must provide either a path or displacements to set the "
                "displacements."
            )
            raise ValueError(msg)
        self.path = path
        self._displacements = displacements
        #
        self.interpolation = interpolation
        self.axes = None

    @property
    def displacements(self) -> DataArray:
        """Displacement field values.

        The shape of the displacements should be (2, n spatial axes).
        """
        if self._displacements is None:
            self.displacements = None
        return self._displacements

    @displacements.setter
    def displacements(self, value: DataArray | str | Path) -> None:
        path = value or self.path
        if path is None:
            msg = (
                "Must provide either a path or displacements to set the "
                "displacements."
            )
            raise ValueError(msg)
        #
        if isinstance(path, (str, Path)):
            self.path = Path(path)
            self._displacements = _read_displacement_field(path)
        else:
            self._displacements = value
        #
        self.axes = tuple(self._displacements.dims)

    def to_affine_matrix(
        self,
        input_axes: tuple[ValidAxis_t, ...],
        output_axes: tuple[ValidAxis_t, ...],
    ) -> NDArray[np.floating[Any]]:
        raise NotImplementedError

    def inverse(self) -> BaseTransformation:
        raise NotImplementedError

    def _repr_transformation_description(self, indent: int = 0) -> str:
        s = f"{self._indent(indent)}path: {self.path}\n"
        s += f"{self._indent(indent)}interpolation: {self.interpolation}\n"
        return s

    def _get_displacement_params(
        self, output_axes: tuple[ValidAxis_t, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        #
        origin = [self._displacements[i].values[0] for i in output_axes]
        spacing = [
            (
                self._displacements[i].values[1]
                - self._displacements[i].values[0]
                if len(self._displacements[i].values) > 1
                else 1.0
            )
            for i in output_axes
        ]
        #
        return np.array(origin), np.array(spacing)

    def _transform_coordinates(self, data: DataArray) -> DataArray:
        #
        # self._xarray_coords_validate_axes(data)
        # output_axes = self._xarray_coords_get_coords(data)
        #
        # origin, spacing = self._get_displacement_params(output_axes)
        #
        # coords_d = (data - origin[:, None]) / spacing[:, None]
        #
        # du = np.empty_like(coords_d, dtype=np.float64)
        #
        # for d in range(self._displacements.shape[0]):
        #    map_coordinates(
        #        self._displacements[d], coords_d, output=du[d],
        #        **self._displacement_interp
        #    )
        #
        # return data + du
        raise NotImplementedError

    @classmethod
    def _from_ngff(cls, t: NgffBaseTransformation) -> BaseTransformation:
        assert isinstance(t, NgffDisplacements)
        assert t.input_coordinate_system is not None
        assert t.output_coordinate_system is not None
        input_axes = tuple(t.input_coordinate_system.axes_names)
        output_axes = tuple(t.output_coordinate_system.axes_names)
        assert input_axes == output_axes
        # check that the input_axes are a subset of axes
        return cls(path=t.path, interpolation=t.interpolation)

    def to_ngff(
        self,
        input_axes: tuple[ValidAxis_t, ...],
        output_axes: tuple[ValidAxis_t, ...],
        unit: str | None = None,
        output_coordinate_system_name: str | None = None,
    ) -> NgffBaseTransformation:
        if self.path is None:
            ngff_path_error = (
                "Cannot convert to NGFF without a path to the displacement "
                "field. "
            )
            raise ValueError(ngff_path_error)
        input_cs = self._get_default_coordinate_system(
            axes=input_axes, unit=unit
        )
        output_cs = self._get_default_coordinate_system(
            axes=output_axes,
            unit=unit,
            name=output_coordinate_system_name,
            default_to_global=True,
        )
        #
        return NgffDisplacements(
            path=self.path,
            interpolation=self.interpolation,
            input_coordinate_system=input_cs,
            output_coordinate_system=output_cs,
        )

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Displacements)
            and np.allclose(
                self.displacements.values, other.displacements.values
            )
            and self.axes == other.axes
        )


class Bijection(BaseTransformation):
    """Class for holding the bijection transformations."""

    def __init__(
        self,
        forward: BaseTransformation,
        inverse: BaseTransformation,
    ) -> None:
        #
        self.forward: BaseTransformation = forward
        self._inverse: BaseTransformation = inverse

    def _repr_transformation_description(self, indent: int = 0) -> str:
        # pylint: disable=protected-access
        s = ""
        s += f"{self._indent(indent)}forward: \n"
        s += f"{self.forward._repr_indent(indent=indent + 1)}\n"
        s += f"{self._indent(indent)}inverse: \n"
        s += f"{self._inverse._repr_indent(indent=indent + 1)}"
        return s

    @classmethod
    def _from_ngff(cls, t: NgffBaseTransformation) -> BaseTransformation:
        assert isinstance(t, NgffBijection)
        assert t.input_coordinate_system is not None
        assert t.output_coordinate_system is not None
        input_axes = tuple(t.input_coordinate_system.axes_names)
        output_axes = tuple(t.output_coordinate_system.axes_names)
        assert input_axes == output_axes
        # check that the input_axes are a subset of axes
        return cls(
            forward=BaseTransformation.from_ngff(t.forward),
            inverse=BaseTransformation.from_ngff(t.inverse()),
        )

    def to_ngff(
        self,
        input_axes: tuple[ValidAxis_t, ...],
        output_axes: tuple[ValidAxis_t, ...],
        unit: str | None = None,
        output_coordinate_system_name: str | None = None,
    ) -> NgffBaseTransformation:
        #
        input_cs = self._get_default_coordinate_system(
            axes=input_axes, unit=unit
        )
        output_cs = self._get_default_coordinate_system(
            axes=output_axes,
            unit=unit,
            name=output_coordinate_system_name,
            default_to_global=True,
        )
        #
        forward_ngff = self.forward.to_ngff(
            input_axes=input_axes,
            output_axes=output_axes,
        )
        #
        output_ngff = self._inverse.to_ngff(
            input_axes=input_axes,
            output_axes=output_axes,
        )
        #
        return NgffBijection(
            forward=forward_ngff,
            inverse=output_ngff,
            input_coordinate_system=input_cs,
            output_coordinate_system=output_cs,
        )

    def inverse(self) -> BaseTransformation:
        return self._inverse

    def to_affine_matrix(
        self,
        input_axes: tuple[ValidAxis_t, ...],
        output_axes: tuple[ValidAxis_t, ...],
    ) -> NDArray[np.floating[Any]]:
        raise NotImplementedError

    def _transform_coordinates(self, data: DataArray) -> DataArray:
        raise NotImplementedError

    def __eq__(self, other: object) -> bool:
        raise NotImplementedError


spatialdata.transformations.ngff.ngff_transformations.NGFF_TRANSFORMATIONS[
    "displacements"
] = NgffDisplacements
spatialdata.transformations.transformations.TRANSFORMATIONS_MAP[
    NgffDisplacements
] = Displacements
#
spatialdata.transformations.ngff.ngff_transformations.NGFF_TRANSFORMATIONS[
    "bijection"
] = NgffBijection
spatialdata.transformations.transformations.TRANSFORMATIONS_MAP[
    NgffBijection
] = Bijection
