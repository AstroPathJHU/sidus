"""Access to label images from :class:`~spatialdata.SpatialData` instances."""

from xarray import DataArray, DataTree

from sidus.shared._constants import DCONST
from sidus.shared._docs import _docstring
from sidus.shared._types import BBoxInputType
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._rasters import RasterHandler
from sidus.utils._spatial import BBox


class LabelsHandler(RasterHandler):
    """Access the label images of a selection, transformed into its coordinate system.

    A label image (segmentation mask) is an integer raster of instance ids in which ``0`` is
    unlabeled. When the label image is resampled under a transform, every pixel outside the
    source is the ``cval`` of ``image_interp``, ``0`` by default, and an id above ``2**53``
    may not be kept exactly.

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

    @_docstring.interpd
    def query(
        self,
        element_id: str | None = None,
        scale: str | int | None = None,
        coordinate_system: str | None = None,
        bbox: BBox | BBoxInputType | None = None,
        **kwargs,
    ) -> DataArray | DataTree | dict[str, DataArray | DataTree]:
        """Select the label images, transformed into the target coordinate system.

        Args:
            element_id: The label image to select. When omitted, every label image the
                handler was resolved to is selected.
            %{raster_scale}s
            %{raster_coordinate_system}s
            %{raster_bbox}s
            %{raster_kwargs}s

        Returns:
            %{raster_returns}s

        Raises:
            ValueError: If ``element_id`` is not one of the handler's elements.
        """
        return self._query_rasters(
            element_id,
            scale=scale,
            coordinate_system=coordinate_system,
            bbox=bbox,
            **kwargs,
        )
