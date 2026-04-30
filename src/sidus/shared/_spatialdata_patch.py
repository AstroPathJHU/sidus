"""Patch SpatialData to add support for displacement field transforms."""

from typing import Any, Self
from pathlib import Path

import spatialdata
from spatialdata.models._utils import ValidAxis_t
from spatialdata._types import ArrayLike
from spatialdata.transformations.ngff.ngff_coordinate_system import (
    NgffCoordinateSystem,
)
from spatialdata.transformations.ngff.ngff_transformations import (
    Transformation_t,
    NgffBaseTransformation,
    NgffAffine,
)
from spatialdata.transformations import BaseTransformation
from xarray import DataArray


from sidus.io.loaders._images import read_image


def _read_displacement_field(path: str | Path) -> DataArray:
    """reads the displacement field from the given path and validates it."""
    x = read_image(path)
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


class NgffDisplacements(NgffBaseTransformation):
    """Displacement field transform."""

    def __init__(
        self,
        path: str | Path | None = None,
        interpolation: str | None = None,
        input_coordinate_system: NgffCoordinateSystem | None = None,
        output_coordinate_system: NgffCoordinateSystem | None = None,
    ) -> None:
        """
        Init the NgffAffine object.
        Parameters
        ----------
        path
            Path to the displacement field.
        interpolation
            Interpolation method to be used after applying the transform.
        input_coordinate_system
            Input coordinate system of the transformation.
        output_coordinate_system
            Output coordinate system of the transformation.
        """
        super().__init__(input_coordinate_system, output_coordinate_system)
        #
        self.path = Path(path)
        self.interpolation = interpolation

    def _repr_transformation_description(self, indent: int = 0) -> str:
        s = ""
        s += f"{self._indent(indent)}path: {str(self.path)}\n"
        s += f"{self._indent(indent)}interpolation: {self.interpolation}\n"
        return s

    @classmethod
    def _from_dict(cls, d: Transformation_t) -> Self:
        return cls(
            path=d["path"],
            interpolation=d.get("interpolation"),
        )

    def to_dict(self) -> Transformation_t:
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
            raise ValueError(
                "Input and output coordinate systems are not compatible"
            )
        return input_axes, output_axes

    def transform_points(self, points: ArrayLike) -> ArrayLike:
        raise NotImplementedError(
            "Transforming using a displacement field not yet implemented"
        )

    def to_affine(self) -> NgffAffine:
        raise NotImplementedError


class Displacements(BaseTransformation):
    """Class for holding the displacement field transformations."""

    def __init__(
        self,
        path: str | Path | None = None,
        displacements: ArrayLike | None = None,
        interpolation: str | None = None,
    ) -> None:
        #
        if path is None and displacements is None:
            raise ValueError("Must provide either a path or displacements.")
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
            raise ValueError("Must provide either a path or displacements.")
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
    ) -> ArrayLike:
        raise NotImplementedError

    def inverse(self) -> BaseTransformation:
        raise NotImplementedError

    def _repr_transformation_description(self, indent: int = 0) -> str:
        s = f"{self._indent(indent)}path: {self.path}\n"
        s += f"{self._indent(indent)}interpolation: {self.interpolation}\n"
        return s

    def _transform_coordinates(self, data: DataArray) -> DataArray:
        return NotImplementedError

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
            raise ValueError("Must provide a path to convert to NGFF.")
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
        ngff_transformation = NgffDisplacements(
            path=self.path,
            interpolation=self.interpolation,
            input_coordinate_system=input_cs,
            output_coordinate_system=output_cs,
        )
        return ngff_transformation

    def __eq__(self, other: Any) -> bool:
        return (
            isinstance(other, Displacements)
            # and np.allclose(self.displacements, other.displacements)
            # and self.axes == other.axes
        )


spatialdata.transformations.ngff.ngff_transformations.NGFF_TRANSFORMATIONS[
    "displacements"
] = NgffDisplacements
spatialdata.transformations.transformations.TRANSFORMATIONS_MAP[
    NgffDisplacements
] = Displacements
