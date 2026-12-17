"""Test scaffolding shared across the sidus family of packages.

Configurable factories that build synthetic SpatialData elements, the static literal data
they draw on, and reusable assertion helpers. Dependent packages build their own test
inputs from these rather than keeping a parallel copy. Runtime code never imports this
subpackage, and ``import sidus`` does not load it; import it explicitly with
``from sidus.testing import ...``. On-disk sample-tree builders live in
`sidus.testing.io`.
"""

from sidus.testing._compartments import CompartmentConfig, create_compartment_sdata
from sidus.testing._data import (
    AstroPathTestData,
    AxesTestData,
    ConfigSettings,
    Data,
    InFormData,
    SpatialFrameTestData,
    SyntheticTestData,
    TransformsTestData,
    VisiumData,
    XeniumData,
)
from sidus.testing._factories import (
    AnnDataConfig,
    AnnotationPolygonConfig,
    AwkArrayConfig,
    CellPolygonConfig,
    ImageConfig,
    OMETransformConfig,
    PointsConfig,
    PolygonConfig,
    SpatialDataConfig,
    SpotPolygonConfig,
    TransformConfig,
    copy_and_update_anndata,
    create_anndata,
    create_awkward_array,
    create_axes,
    create_displacement_field,
    create_image,
    create_ome_transforms,
    create_points,
    create_polygons,
    create_sdata,
    create_transforms,
)
from sidus.testing._helpers import (
    assert_fills_match_outlines,
    computed_values,
    key_values,
    label_values,
    refuse_compute,
    refuse_densify,
    scaled_cs,
    translated_cs,
)

__all__ = (
    "AnnDataConfig",
    "AnnotationPolygonConfig",
    "AstroPathTestData",
    "AwkArrayConfig",
    "AxesTestData",
    "CellPolygonConfig",
    "CompartmentConfig",
    "ConfigSettings",
    "Data",
    "ImageConfig",
    "InFormData",
    "OMETransformConfig",
    "PointsConfig",
    "PolygonConfig",
    "SpatialDataConfig",
    "SpatialFrameTestData",
    "SpotPolygonConfig",
    "SyntheticTestData",
    "TransformConfig",
    "TransformsTestData",
    "VisiumData",
    "XeniumData",
    "assert_fills_match_outlines",
    "computed_values",
    "copy_and_update_anndata",
    "create_anndata",
    "create_awkward_array",
    "create_axes",
    "create_compartment_sdata",
    "create_displacement_field",
    "create_image",
    "create_ome_transforms",
    "create_points",
    "create_polygons",
    "create_sdata",
    "create_transforms",
    "key_values",
    "label_values",
    "refuse_compute",
    "refuse_densify",
    "scaled_cs",
    "translated_cs",
)
