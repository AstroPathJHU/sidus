"""IO exceptions for image handling."""

from sidus.logging.sidus_logging import sidus_logger


class InvalidImageInputError(ValueError):
    """Raised when an invalid input is passed."""

    INVALID_IMAGE_INPUT = (
        "Unsupported image input: %s of type %s. Expected a path to a .zarr "
        "store, .zarr displacement store, .ndpi file, .nii/.nii.gz file, "
        "or an xarray DataArray, Dataset, or DataTree."
    )

    def __init__(self, path):
        sidus_logger.error(self.INVALID_IMAGE_INPUT, path, type(path))
        super().__init__(self.INVALID_IMAGE_INPUT % (path, type(path)))


class InvalidDataTreeConversionInputError(ValueError):
    """Raised when data cannot be converted to a DataTree."""

    INVALID_DATATREE_CONVERSION_INPUT = (
        "Expected a sequence or mapping containing only xarray.DataArray "
        "objects; got %s with element types %s."
    )

    def __init__(self, xarrays):
        element_types = [type(arr) for arr in xarrays]
        sidus_logger.error(
            self.INVALID_DATATREE_CONVERSION_INPUT,
            type(xarrays),
            element_types,
        )
        super().__init__(
            self.INVALID_DATATREE_CONVERSION_INPUT
            % (type(xarrays), element_types)
        )


class InvalidXArrayInputError(ValueError):
    """Raised when a DataArray/Dataset image payload is invalid."""

    INVALID_XARRAY_INPUT = (
        "Expected a DataArray or Dataset with 'image' variable, got %s. "
        "This is likely an internal error, please report this issue."
    )

    def __init__(self, image):
        sidus_logger.error(self.INVALID_XARRAY_INPUT, type(image))
        super().__init__(self.INVALID_XARRAY_INPUT % type(image))


class InvalidDataTreeStoreError(ValueError):
    """Raised when a DataTree-like zarr store does not contain scale groups."""

    INVALID_DATATREE_STORE = (
        "Expected a datatree store with groups named as 'scaleN', got %s."
    )

    def __init__(self, group_keys):
        sidus_logger.error(self.INVALID_DATATREE_STORE, group_keys)
        super().__init__(self.INVALID_DATATREE_STORE % group_keys)


class UnsupportedNiftiDimensionsError(ValueError):
    """Raised when a NIFTI image has unsupported dimensionality."""

    UNSUPPORTED_NIFTI_DIMENSIONS = (
        "Conversion only supported for 3D or 5D images, got %sD."
    )

    def __init__(self, ndim):
        sidus_logger.error(self.UNSUPPORTED_NIFTI_DIMENSIONS, ndim)
        super().__init__(self.UNSUPPORTED_NIFTI_DIMENSIONS % ndim)


class InvalidNdpiLevelPagesError(ValueError):
    """Raised when an NDPI level has an unexpected page count."""

    INVALID_NDPI_LEVEL_PAGES = (
        "Internal error reading NDPI image: expected exactly one page for "
        "level %s, found %s pages."
    )

    def __init__(self, pages, level):
        sidus_logger.error(self.INVALID_NDPI_LEVEL_PAGES, level, pages)
        super().__init__(self.INVALID_NDPI_LEVEL_PAGES % (level, pages))


class InvalidOMEZarrMetadataCountError(ValueError):
    """Raised when OME-Zarr metadata has an invalid entry count."""

    INVALID_OME_ZARR_METADATA_COUNT = (
        "Expected exactly one %s in OME-Zarr metadata, found %s."
    )

    def __init__(self, field_name, count):
        sidus_logger.error(
            self.INVALID_OME_ZARR_METADATA_COUNT,
            field_name,
            count,
        )
        super().__init__(
            self.INVALID_OME_ZARR_METADATA_COUNT % (field_name, count)
        )


class MissingAxesMetadataError(ValueError):
    """Raised when no axes definition can be resolved."""

    MISSING_AXES_METADATA = (
        "No axes defined in metadata or coordinate systems. This is likely "
        "an error in the zarr store."
    )

    def __init__(self):
        sidus_logger.error(self.MISSING_AXES_METADATA)
        super().__init__(self.MISSING_AXES_METADATA)


class MismatchedAxesDefinitionError(ValueError):
    """Raised when axes metadata and coordinate-system axes conflict."""

    MISMATCHED_AXES_DEFINITION = (
        "Axes defined in coordinate systems do not match axes defined in "
        "metadata. This is likely an error in the zarr store."
    )

    def __init__(self):
        sidus_logger.error(self.MISMATCHED_AXES_DEFINITION)
        super().__init__(self.MISMATCHED_AXES_DEFINITION)


class MissingCoordinateSystemAxesError(ValueError):
    """Raised when a coordinate system does not define axes."""

    MISSING_COORDINATE_SYSTEM_AXES = (
        "Could not find axes for coordinate system %s in provided coordinate "
        "systems. Please ensure the coordinate system is defined with axes "
        "or provide a default definition."
    )

    def __init__(self, name):
        sidus_logger.error(self.MISSING_COORDINATE_SYSTEM_AXES, name)
        super().__init__(self.MISSING_COORDINATE_SYSTEM_AXES % name)


class MissingTransformCoordinateSystemsError(ValueError):
    """Raised when transform input/output coordinate systems are missing."""

    MISSING_TRANSFORM_COORDINATE_SYSTEMS = (
        "Transform %s must define both 'input' and 'output' coordinate systems."
    )

    def __init__(self, transform):
        sidus_logger.error(self.MISSING_TRANSFORM_COORDINATE_SYSTEMS, transform)
        super().__init__(self.MISSING_TRANSFORM_COORDINATE_SYSTEMS % transform)


class TransformAxesCountMismatchError(ValueError):
    """Raised when transform input/output axes lengths differ."""

    TRANSFORM_AXES_COUNT_MISMATCH = (
        "Input and output coordinate systems for a transform must have the "
        "same number of axes. Found %s input axes and %s output axes for "
        "transform %s."
    )

    def __init__(self, input_len, output_len, transform):
        sidus_logger.error(
            self.TRANSFORM_AXES_COUNT_MISMATCH, input_len, output_len, transform
        )
        super().__init__(
            self.TRANSFORM_AXES_COUNT_MISMATCH
            % (input_len, output_len, transform)
        )


class MultiplePhysicalTransformError(ValueError):
    """Raised when more than one transform targets the physical output."""

    MULTIPLE_PHYSICAL_TRANSFORMS = (
        "Multiple transformations have the 'physical' output coordinate "
        "system defined. This may be a result of multiple transformations "
        "missing output coordinate system definitions. Only one output "
        "coordinate transformation can have a missing definition, which is "
        "taken to specify the physical coordinate system."
    )

    def __init__(self):
        sidus_logger.error(self.MULTIPLE_PHYSICAL_TRANSFORMS)
        super().__init__(self.MULTIPLE_PHYSICAL_TRANSFORMS)


class DuplicateOutputCoordinateSystemsError(ValueError):
    """Raised when transforms contain duplicate output coordinate systems."""

    DUPLICATE_OUTPUT_COORDINATE_SYSTEMS = (
        "Output coordinate systems must be unique across transformations, "
        "found duplicates in %s."
    )

    def __init__(self, output_coordinate_systems):
        sidus_logger.error(
            self.DUPLICATE_OUTPUT_COORDINATE_SYSTEMS,
            output_coordinate_systems,
        )
        super().__init__(
            self.DUPLICATE_OUTPUT_COORDINATE_SYSTEMS % output_coordinate_systems
        )


class UnsupportedAstroPathImageVersionError(ValueError):
    """Raised when AstroPath OME-Zarr image version is unsupported."""

    UNSUPPORTED_ASTROPATH_IMAGE_VERSION = (
        "Unsupported AstroPath ImageVersion. Expected '1.0', got %s (Note a "
        "value of 0.0 may indicate this is not an AstroPath OME ZARR image "
        "which is not yet implemented)."
    )

    def __init__(self, image_version):
        sidus_logger.error(
            self.UNSUPPORTED_ASTROPATH_IMAGE_VERSION,
            image_version,
        )
        super().__init__(
            self.UNSUPPORTED_ASTROPATH_IMAGE_VERSION % image_version
        )


class MissingDisplacementCoordinateSystemsError(ValueError):
    """Raised when displacement metadata has no coordinate systems."""

    MISSING_DISPLACEMENT_COORDINATE_SYSTEMS = (
        "No coordinateSystems found in attributes. This is required to define "
        "the coordinate system for a displacement field store."
    )

    def __init__(self):
        sidus_logger.error(self.MISSING_DISPLACEMENT_COORDINATE_SYSTEMS)
        super().__init__(self.MISSING_DISPLACEMENT_COORDINATE_SYSTEMS)


class MultipleDisplacementMetadataEntriesError(ValueError):
    """Raised when displacement metadata defines unsupported multiplicity."""

    MULTIPLE_DISPLACEMENT_METADATA_ENTRIES = (
        "Expected at most one %s entry in displacement metadata, found %s: %s. "
        "Multiple entries are not currently supported."
    )

    def __init__(self, field_name, entries):
        sidus_logger.error(
            self.MULTIPLE_DISPLACEMENT_METADATA_ENTRIES,
            field_name,
            len(entries),
            entries,
        )
        super().__init__(
            self.MULTIPLE_DISPLACEMENT_METADATA_ENTRIES
            % (field_name, len(entries), entries)
        )


class InvalidDisplacementAxisCountError(ValueError):
    """Raised when displacement metadata does not define exactly one axis."""

    INVALID_DISPLACEMENT_AXIS_COUNT = (
        "Expected exactly one displacement axis. Found %s."
    )

    def __init__(self, axis_count):
        sidus_logger.error(self.INVALID_DISPLACEMENT_AXIS_COUNT, axis_count)
        super().__init__(self.INVALID_DISPLACEMENT_AXIS_COUNT % axis_count)


class InvalidScaleTranslationLengthError(ValueError):
    """Raised when scale/translation lengths do not match spatial axes."""

    INVALID_SCALE_TRANSLATION_LENGTH = (
        "Scale and translation must have one value per spatial axis."
        " Found scale length %s and translation length %s for %s spatial axes."
    )

    def __init__(self, scale, translation, ndim):
        sidus_logger.error(
            self.INVALID_SCALE_TRANSLATION_LENGTH,
            len(scale),
            len(translation),
            ndim,
        )
        super().__init__(
            self.INVALID_SCALE_TRANSLATION_LENGTH
            % (len(scale), len(translation), ndim)
        )


class DisplacementDataAxesMismatchError(ValueError):
    """Raised when displacement data dimensions do not match metadata axes."""

    DISPLACEMENT_DATA_AXES_MISMATCH = (
        "Data has %s dimensions but metadata defines %s axes: %s."
    )

    def __init__(self, data_ndim, axes_ndim, axes):
        sidus_logger.error(
            self.DISPLACEMENT_DATA_AXES_MISMATCH,
            data_ndim,
            axes_ndim,
            axes,
        )
        super().__init__(
            self.DISPLACEMENT_DATA_AXES_MISMATCH % (data_ndim, axes_ndim, axes)
        )


class MissingZarrStoreError(ValueError):
    """Raised when a zarr store path does not exist."""

    MISSING_ZARR_STORE = "Provided store %s does not exist."

    def __init__(self, image_path):
        sidus_logger.error(self.MISSING_ZARR_STORE, image_path)
        super().__init__(self.MISSING_ZARR_STORE % image_path)


class UnrecognizedZarrTypeError(ValueError):
    """Raised when zarr store type cannot be inferred."""

    UNRECOGNIZED_ZARR_TYPE = (
        "Could not infer zarr type for the given location: %s. Expected an "
        "ome-zarr, dataarray, or datatree store. If the store appears to "
        "follow the documented specifications please report this issue on "
        "GitHub with a reproducible example."
    )

    def __init__(self, zarr_path):
        sidus_logger.error(self.UNRECOGNIZED_ZARR_TYPE, zarr_path)
        super().__init__(self.UNRECOGNIZED_ZARR_TYPE % zarr_path)


class InvalidImagePathTypeError(TypeError):
    """Raised when an image path argument has an invalid type."""

    INVALID_IMAGE_PATH_TYPE = "Expected a string or Path, got %s"

    def __init__(self, image_path):
        sidus_logger.error(self.INVALID_IMAGE_PATH_TYPE, type(image_path))
        super().__init__(self.INVALID_IMAGE_PATH_TYPE % type(image_path))


class InvalidImageReaderTypeError(ValueError):
    """Raised when image reader type is not registered."""

    INVALID_IMAGE_READER_TYPE = "Reader type %s is not valid."

    def __init__(self, reader_type):
        sidus_logger.error(self.INVALID_IMAGE_READER_TYPE, reader_type)
        super().__init__(self.INVALID_IMAGE_READER_TYPE % reader_type)
