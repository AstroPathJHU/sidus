"""io operations for transforms."""

from typing import Optional, Union

from xarray import DataArray

from sidus.tools.sdata_utils._images import ImageProperties

DEFAULT_COORDINATE_SYSTEM = "intrinsic"


def _ngff_transform_from_xarray(image: DataArray) -> dict:
    """
    Get the NGFF transformation from spatial image.

    Args:
        image: The spatial image.
    """
    properties = ImageProperties.from_spatial_image(image)
    prop_dict = properties.as_dict
    #
    ngff_transformation = []
    #
    if prop_dict["spacing"] != [1.0] * properties.ndim:
        transform = {
            "type": "scale",
            "scale": [properties.spacing[i] for i in range(properties.ndim)],
        }
        ngff_transformation.append(transform)
    #
    if prop_dict["origin"] != [0.5] * properties.ndim:
        transform = {
            "type": "translation",
            "translation": [
                properties.origin[i] for i in range(properties.ndim)
            ],
        }
        ngff_transformation.append(transform)
    #
    if not ngff_transformation:
        return {"type": "identity"}
    #
    if len(ngff_transformation) > 1:
        return {
            "type": "sequence",
            "transformations": ngff_transformation,
        }
    #
    return ngff_transformation[0]


class NGFFTransformsParser:
    """
    Parser for NGFF transformations and resolving them to a standard format.
    """

    def __init__(
        self,
        transforms: list,
        coordinate_systems: Optional[Union[list, dict]] = None,
        intrinsic_coordinate_system: Optional[str] = DEFAULT_COORDINATE_SYSTEM,
    ):
        self._input_transforms = transforms
        #
        if coordinate_systems is not None and isinstance(
            coordinate_systems, list
        ):
            coordinate_systems = {cs["name"]: cs for cs in coordinate_systems}
        self.coordinate_systems = coordinate_systems
        #
        self.intrinsic_coordinate_system = intrinsic_coordinate_system
        if not self.intrinsic_axes:
            raise ValueError(
                f"Could not find intrinsic axes for coordinate system "
                f"{self.intrinsic_coordinate_system} in provided coordinate "
                "systems. Please ensure the intrinsic coordinate system is "
                "defined with spatial axes or provide a default definition."
            )

    @property
    def intrinsic_axes(self):
        """
        the axes of the intrinsic coordinate system, used as the default
        """
        return self.coordinate_systems.get(
            self.intrinsic_coordinate_system, {}
        ).get("axes", [])

    def _get_spatial_axes(
        self, axes: Optional[list[dict]] = None
    ) -> list[dict]:
        axes = axes or self.intrinsic_axes
        return [axis for axis in axes if axis["type"] == "space"]

    def _parse_transform_spatial_axes(self, transform, transform_type, axes):
        """
        Parse the spatial axes from a transformation definition.
        """
        #
        spatial_axes = self._get_spatial_axes(axes)
        #
        if transform_type in ("scale", "translation"):
            #
            if len(spatial_axes) == len(transform):
                return transform
            #
            if len(axes) == len(transform):
                return [
                    t
                    for axis, t in zip(axes, transform)
                    if axis["type"] == "space"
                ]
        #
        if transform_type in ("rotation", "affine"):
            #
            if len(spatial_axes) == len(transform[0]):
                return transform
            #
            if len(axes) == len(transform[0]):
                return [
                    [
                        t
                        for axis, t in zip(axes, transform_row)
                        if axis["type"] == "space"
                    ]
                    for transform_row in transform
                ]
            #
        raise ValueError(
            f"Could not resolve transformation: {transform} from axes {axes}. ",
            "Expected a parameter for each axis or each spatial axis.",
        )

    def _parse_ngff_transform(self, transform):
        #
        spatial_axes = self._get_spatial_axes()
        axes = self.intrinsic_axes
        #
        if "input" not in transform:
            transform["input"] = {
                "name": self.intrinsic_coordinate_system,
                "axes": spatial_axes,
            }
        elif isinstance(transform["input"], str):
            transform["input"] = {
                "name": transform["input"],
                "axes": spatial_axes,
            }
        #
        if "output" not in transform:
            transform["output"] = {"name": "physical", "axes": spatial_axes}
        elif isinstance(transform["output"], str):
            coordinate_system = self.coordinate_systems.get(
                transform["output"], {}
            )
            axes = coordinate_system.get("axes", axes)
            spatial = self._get_spatial_axes(axes)
            transform["output"] = {"name": transform["output"], "axes": spatial}
        #
        transform_type = transform["type"]
        #
        if transform_type in ("scale", "translation", "rotation", "affine"):
            transform[transform_type] = self._parse_transform_spatial_axes(
                transform[transform_type], transform_type, axes
            )
        elif transform_type == "sequence":
            #
            updated_transforms = []
            for t in transform["transformations"]:
                _type = t["type"]
                t[_type] = self._parse_transform_spatial_axes(
                    t[_type], _type, axes
                )
                updated_transforms.append(t)
            #
            transform["transformations"] = updated_transforms
            #
        return transform

    def _validate_output_coordinate_systems(self, transforms):
        #
        output_cs = [t["output"]["name"] for t in transforms]
        #
        if output_cs.count("physical") > 1:
            raise ValueError(
                "Multiple transformations have the 'physical' output "
                "coordinate system defined. This may be a result of "
                "multiple transformations missing output coordinate system "
                "definitions. Only one output coordinate transformation can "
                "have a missing definition, which is taken "
                "to specify the physical coordinate system."
            )
        #
        if len(set(output_cs)) != len(output_cs):
            raise ValueError(
                "output coordinate systems must be unique across "
                f"transformations, found duplicates in {output_cs}."
            )

    def parse_ngff_transforms(self) -> list[dict]:
        """
        Parse ngff transforms from the input image attributes if they exist.
        """
        #
        ngff_transforms = []
        #
        for t in self._input_transforms:
            ngff_transforms.append(self._parse_ngff_transform(t))
        #
        output_cs = [t["output"]["name"] for t in ngff_transforms]
        #
        if "global" not in output_cs:
            spatial_axes = self._get_spatial_axes()
            global_transform = {
                "input": {
                    "name": self.intrinsic_coordinate_system,
                    "axes": spatial_axes,
                },
                "output": {"name": "global", "axes": spatial_axes},
                "type": "identity",
            }
            ngff_transforms.append(global_transform)
        #
        self._validate_output_coordinate_systems(ngff_transforms)
        #
        return ngff_transforms


def _parse_ngff_transforms(
    transforms: list[dict],
    coordinate_systems: Optional[Union[list, dict]] = None,
) -> list[dict]:
    """
    Parse ngff transforms from the ome format and embeds the coordinate systems.

    The coordinate systems are used to resolve the spatial axes for each
    transform and ensure a consistent format for the transformations. The
    output is a list of transformations with the coordinate system information
    embedded and the spatial axes resolved for each transformation.

    Args:
        transforms: The list of transformations to parse.
        coordinate_systems: The list of coordinate systems from the image
            attributes.
    """
    parser = NGFFTransformsParser(transforms, coordinate_systems)
    return parser.parse_ngff_transforms()
