"""Defines the spatial features for the package.

Spatial features are defined as distinct spatial entities that have their own properties.

Each should be handled in different ways based on whatever setting they are in.
For example, plotting cells and annotations should have different settings. Cells
and single genes point or spot measurements require different normalization techniques.
"""

from dataclasses import dataclass
from typing import ClassVar

from sidus.shared._enums import BaseStrEnumWithAlias


class SpatialFeatureType(BaseStrEnumWithAlias):
    """Primitive spatial features."""

    GENES = "genes", "gene"
    NUCLEI = "nuclei", "nucleus"
    CELLS = "cells", "cell"
    BINS = "bins", "bin"
    SPOTS = "spots", "spot"
    ANNOTATIONS = "annotations", "annotation"


@dataclass
class SpatialFeature:
    """A primitive spatial feature that has specific properties for how its handled."""

    feature_type: ClassVar[SpatialFeatureType]
    instance_ids: ClassVar[tuple[str, ...]]
    shape_id: ClassVar[str]


@dataclass
class Gene(SpatialFeature):
    """Define properties for how genes are handled."""

    feature_type: ClassVar[SpatialFeatureType] = SpatialFeatureType.GENES
    instance_ids: ClassVar[tuple[str, ...]] = ("gene", "geneid", "gene_id")
    shape_id: ClassVar[str] = "genes"


@dataclass
class Nucleus(SpatialFeature):
    """Define properties for how cells are handled."""

    feature_type: ClassVar[SpatialFeatureType] = SpatialFeatureType.NUCLEI
    instance_ids: ClassVar[tuple[str, ...]] = ("nucleusid", "nucleus_id")
    shape_id: ClassVar[str] = "nucleus_boundaries"


@dataclass
class Cell(SpatialFeature):
    """Define properties for how cells are handled."""

    feature_type: ClassVar[SpatialFeatureType] = SpatialFeatureType.CELLS
    instance_ids: ClassVar[tuple[str, ...]] = ("cellid", "cell_id")
    shape_id: ClassVar[str] = "cells_boundaries"


@dataclass
class Bin(SpatialFeature):
    """Define properties for how spatial bins are handled."""

    feature_type: ClassVar[SpatialFeatureType] = SpatialFeatureType.BINS
    instance_ids: ClassVar[tuple[str, ...]] = ("bin", "binid")
    shape_id: ClassVar[str] = "bins"


@dataclass
class Spot(SpatialFeature):
    """Define properties for how spots are handled."""

    feature_type: ClassVar[SpatialFeatureType] = SpatialFeatureType.SPOTS
    instance_ids: ClassVar[tuple[str, ...]] = ("spotid", "spot_id")
    shape_id: ClassVar[str] = "spots"
    radius_key: ClassVar[str] = "radius"

    radius: float


@dataclass
class Annotation(SpatialFeature):
    """Define properties for how spots are handled."""

    feature_type: ClassVar[SpatialFeatureType] = SpatialFeatureType.ANNOTATIONS
    instance_ids: ClassVar[tuple[str, ...]] = ("lname", "layer_name")
    shape_id: ClassVar[str] = "annotations"
