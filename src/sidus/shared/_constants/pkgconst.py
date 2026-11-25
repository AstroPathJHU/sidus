"""Constants used throughout the package for data methods."""

from dataclasses import dataclass
from typing import Any, ClassVar

from spatialdata.transformations.transformations import Identity

from sidus.shared._constants.dataconst import DCONST


@dataclass(frozen=True)
class SIDUSCONST:
    """constants for the SpatialData sidus system alignment."""

    ATTRS_KEY: ClassVar[str] = "sidus_attrs"
    """
    Name of the attribute used to store sidus attributes in the SpatialData object.
    """
    DATATYPE_KEY: ClassVar[str] = "datatype_key"
    """
    Default key name for the datatype key annotation.
    """
    MODALITY_KEY: ClassVar[str] = "modality_key"
    """
    Key name for the modality key annotation.
    """
    MERGED_KEY: ClassVar[str] = "merged_key"
    """
    Key name for the merged key annotation.
    """
    SAMPLEID_KEY: ClassVar[str] = "sampleid_key"
    """
    Key name for the sample id annotation.
    """
    SIDUS_KEYS: ClassVar[list[str]] = [DATATYPE_KEY, MODALITY_KEY, MERGED_KEY, SAMPLEID_KEY]
    """
    Key names for the sidus annotations.
    """
    MERGED_KEY_ID: ClassVar[str] = "merged"
    """
    Default value for the merged key annotation.
    """
    SAMPLEID: ClassVar[str] = "sampleid"
    """
    Label used to identify a sample's data.
    """
    SAMPLE_LABEL: ClassVar[str] = SAMPLEID
    """
    Alias for the label used to identify a sample's data.
    """
    ANNOTATIONS: ClassVar[str] = "annotations"
    """
    Label used to identify a sample's annotations.
    """
    IMAGES: ClassVar[str] = "image"
    """
    Label used to identify a sample's image.
    """
    RGBS_LABEL: ClassVar[str] = "rgb"
    """
    Label used to identify a sample's rgb image.
    """
    LABELS: ClassVar[str] = "labels"
    """Used to identify labels in a sample."""
    CELLS_LABEL: ClassVar[str] = "cells"
    """
    Label used to identify a sample's cell data.
    """
    CELLS_BOUNDARIES: ClassVar[str] = f"{CELLS_LABEL}_boundaries"
    """
    Label used to identify a sample's cell geometry data.
    """
    CELLS_POSITIONS: ClassVar[str] = f"{CELLS_LABEL}_positions"
    """
    Label used to identify a sample's cell geom point data.
    """
    CELLS_POINTS: ClassVar[str] = f"{CELLS_LABEL}_points"
    """
    Label used to identify a sample's cell x,y point data.
    """
    CELLS_TABLE: ClassVar[str] = f"{CELLS_LABEL}_table"
    """
    Label used to identify a sample's cell x,y point data.
    """
    SPOTS_LABEL: ClassVar[str] = "spots"
    """
    Label used to identify a sample's spot data.
    """
    DEFAULT_SIDUS_KEYS: ClassVar[list[str | None]] = [None, None, MERGED_KEY_ID, SAMPLEID]
    """
    Default values for the sidus annotations.
    """
    SIDUS_DEFAULT_ATTRS_LIST: ClassVar[tuple[list[str], list[str | None]]] = (
        SIDUS_KEYS,
        DEFAULT_SIDUS_KEYS,
    )
    """
    A tuple of the sidus keys and their default values.
    """
    UNKNOWN_KEY: ClassVar[str] = "unknown"
    """Used when a sampleid is not provided in an element."""
    ELEMENT_ID: ClassVar[str] = "element_id"
    """An identifier for a specific element in the dataset."""


@dataclass(frozen=True)
class MODALITYCONST:
    """A list of accepted data modalities."""

    #
    MULTI_MODALITY_ID: ClassVar[str] = "multi"
    VISIUM_MODALITY_ID: ClassVar[str] = "visium"
    XENIUM_MODALITY_ID: ClassVar[str] = "xenium"
    VECTRA_MODALITY_ID: ClassVar[str] = "vectra"
    POLARIS_MODALITY_ID: ClassVar[str] = "polaris"
    #
    MULTI_DATATYPE: ClassVar[str] = "multi"
    RNA_DATATYPE: ClassVar[str] = "rna"
    MIF_DATATYPE: ClassVar[str] = "mIF"
    #
    RNA_MERGED_KEY: ClassVar[str] = (
        f"{SIDUSCONST.MERGED_KEY_ID}{DCONST.LABEL_SPACER}{RNA_DATATYPE}"
    )
    MIF_MERGED_KEY: ClassVar[str] = (
        f"{SIDUSCONST.MERGED_KEY_ID}{DCONST.LABEL_SPACER}{MIF_DATATYPE}"
    )


@dataclass(frozen=True)
class SpatialImageCONST:
    """Constants for spatial image package."""

    SCALE0: ClassVar[str] = "scale0"
    SCALE1: ClassVar[str] = "scale1"
    IMAGE_KEY: ClassVar[str] = "image"


@dataclass(frozen=True)
class OMEZarrCONST:
    """Constants for the keys and values OME-Zarr metadata uses to label things."""

    OME: ClassVar[str] = "ome"
    MULTISCALES: ClassVar[str] = "multiscales"
    COORDINATE_SYSTEMS: ClassVar[str] = "coordinateSystems"
    COORDINATE_TRANSFORMATIONS: ClassVar[str] = "coordinateTransformations"
    CHANNEL_NAMES: ClassVar[str] = "channel_names"
    #
    AXES: ClassVar[str] = "axes"
    NAME: ClassVar[str] = "name"
    TYPE: ClassVar[str] = "type"
    UNIT: ClassVar[str] = "unit"
    INPUT: ClassVar[str] = "input"
    OUTPUT: ClassVar[str] = "output"
    #
    SPACE: ClassVar[str] = "space"
    CHANNEL: ClassVar[str] = "channel"
    DISPLACEMENT: ClassVar[str] = "displacement"
    #
    SCALE: ClassVar[str] = "scale"
    """Transformation type, and the key its parameters are stored under."""
    TRANSLATION: ClassVar[str] = "translation"
    SEQUENCE: ClassVar[str] = "sequence"
    TRANSFORMATIONS: ClassVar[str] = "transformations"
    TRANSFORMATION: ClassVar[str] = "transformation"
    """Singular spelling of the sequence key, accepted on read."""


@dataclass(frozen=True)
class AnnDataCONST:
    """constants for working with AnnData elements."""

    # anndata join variables
    MERGE_TYPE: ClassVar[str] = "unique"
    UNS_MERGE_TYPE: ClassVar[str] = "unique"
    JOIN_TYPE: ClassVar[str] = DCONST.OUTER_JOIN
    FILL_VALUE: ClassVar[int] = 0
    #
    DATA_N_UNIQUE: ClassVar[str] = "data_nunique"
    OBS: ClassVar[str] = "obs"
    VAR: ClassVar[str] = "var"
    OBSM: ClassVar[str] = "obsm"
    LAYERS: ClassVar[str] = "layers"
    AXES: ClassVar[tuple[str, str]] = (OBS, VAR)
    DIM: ClassVar[str] = "dim"
    X: ClassVar[str] = "X"
    #
    AWKWARD_ARRAY_ID_SEP: ClassVar[str] = ":"


@dataclass(frozen=True)
class SpatialDataCONST:
    """constants for variables the SpatialData package uses to label things."""

    TABLE_ID: ClassVar[str] = "table"
    SPATIAL: ClassVar[str] = "spatial"
    #
    GLOBAL_CS: ClassVar[str] = "global"
    DEF_SHAPE_TRANSFORMATIONS: ClassVar[dict[str, Any]] = {
        GLOBAL_CS: Identity(),
    }
    IMAGES: ClassVar[str] = "images"
    LABELS: ClassVar[str] = "labels"
    SHAPES: ClassVar[str] = "shapes"
    POINTS: ClassVar[str] = "points"
    TABLES: ClassVar[str] = "tables"


@dataclass(frozen=True)
class GeoPandasCONST:
    """constants for variables the GeoPandas package uses to label things."""

    GEOMETRY: ClassVar[str] = "geometry"
    RADIUS: ClassVar[str] = "radius"
    LABEL: ClassVar[str] = "label"
