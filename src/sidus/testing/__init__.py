"""Test scaffolding shared across the sidus family of packages.

Configurable factories that build synthetic SpatialData elements, the static literal data
they draw on, and reusable assertion helpers. Dependent packages build their own test
inputs from these rather than keeping a parallel copy. Runtime code never imports this
subpackage, and ``import sidus`` does not load it; import it explicitly with
``from sidus.testing import ...``. On-disk sample-tree builders live in
`sidus.testing.io`.

This subpackage recieves no tests itself. A test using the fixture or the configuration is
the test. It also should not raise errors, internal or otherwise. Errors indicate that a
factory or configuration was setup wrong, so the setup should be appropriately fixed.
Adding tests or error checking to this subpackage miscontrues it as a public surface to
be applied rather than an internal interface for building test artifacts.
"""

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
    LabelsConfig,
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
    create_labels,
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
    "ConfigSettings",
    "Data",
    "ImageConfig",
    "InFormData",
    "LabelsConfig",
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
    "create_displacement_field",
    "create_image",
    "create_labels",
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
