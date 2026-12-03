"""Access to label images from :class:`~spatialdata.SpatialData` instances."""

from xarray import DataArray, DataTree

from sidus.shared._constants import DCONST
from sidus.shared._types import BBoxInputType
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._rasters import RasterHandler
from sidus.utils._spatial import BBox


class LabelsHandler(RasterHandler):
    """Access the label images of a selection, transformed into its coordinate system.

    A label image (segmentation mask) is an integer raster of instance ids in which ``0`` is
    unlabeled. A queried label image holds only the ids the source held; every pixel outside
    the source raster is ``0``. Resampled under a transform, an id above ``2**53`` may not be
    kept exactly.

    Examples:
        >>> import numpy as np
        >>> from sidus.testing import (
        ...     LabelsConfig,
        ...     SpatialDataConfig,
        ...     create_labels,
        ...     create_sdata,
        ... )
        >>> from sidus.tools.handlers import LabelsHandler
        >>> sdata = create_sdata(SpatialDataConfig())
        >>> config = LabelsConfig(shape=(32, 32), label_ids=(1, 9))
        >>> sdata.labels["test_labels"] = create_labels(config)
        >>> handler = LabelsHandler.from_inputs(sdata, "test", labels="labels")
        >>> np.unique(handler.query("test_labels").values).tolist()
        [0, 1, 9]
    """

    element_type = DataElementType.LABELS
    RASTER_INTERP = DCONST.LABELS_INTERP

    def query(
        self,
        element_id: str | None = None,
        *,
        scale: str | int | None = None,
        coordinate_system: str | None = None,
        bbox: BBox | BBoxInputType | None = None,
        **kwargs,
    ) -> DataArray | DataTree | dict[str, DataArray | DataTree]:
        """Select the label images, transformed into the target coordinate system.

        Args:
            element_id: The label image to select. When omitted, every label image the
                handler was resolved to is selected.
            scale: The scale at which to retrieve a multiscale label image.
            coordinate_system: Target coordinate system for transforms.
            bbox: The bounding box of the output label image in the target coordinate
                system. If None, the bbox set on the element or the handler is used, else
                the handler's bounds, which default to the label image's footprint in the
                handler's coordinate system.
            **kwargs: Transform and tiling keywords applied when the label image is
                resampled under a transform, as accepted by
                :class:`~.ApplyTransformsToImages`. An ``image_interp`` mapping of
                :func:`~scipy.ndimage.map_coordinates` keywords overrides the sampling
                defaults; its ``cval`` replaces the fill outside the source, ``0`` by
                default.

        Returns:
            The transformed label image for ``element_id``, or a dict of transformed label
            images keyed by element id when no element is named. A multiscale element with
            no scale given or set on the handler is returned as a :class:`~xarray.DataTree`
            with every scale transformed.

        Raises:
            ValueError: If ``element_id`` is not one of the handler's elements, or no
                bounding box is given or set.
        """
        return self._query_rasters(
            element_id,
            scale=scale,
            coordinate_system=coordinate_system,
            bbox=bbox,
            **kwargs,
        )
