"""Access to label images from SpatialData instances."""

from xarray import DataArray, DataTree

from sidus.shared._constants import DCONST
from sidus.shared._types import BBoxInputType
from sidus.tools.elements._types import DataElementType
from sidus.tools.handlers._rasters import RasterHandler
from sidus.utils._spatial import BBox


class LabelsHandler(RasterHandler):
    """Access the label images of a selection, transformed into its coordinate system.

    A label image (segmentation mask) is an integer raster of instance ids in which ``0`` is
    unlabeled. A queried label image is sampled nearest neighbour, so it holds only the ids it
    started with, each kept to the source raster's pixel edges, and every pixel outside the
    source raster is ``0``.
    """

    element_type = DataElementType.LABELS
    IMAGE_INTERP = DCONST.LABELS_INTERP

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

        A label image resampled under a transform is sampled nearest neighbour, and its
        pixels outside the source raster are ``0``, the unlabeled id.

        Args:
            element_id: The label image to select. When omitted, every label image the
                handler was resolved to is selected.
            scale: The scale at which to retrieve a multiscale label image.
            coordinate_system: Target coordinate system for transforms.
            bbox: The bounding box of the output label image in the target coordinate
                system. If None, it is inferred from forward-transforming the source
                raster's bounds.
            image_interp: Keywords for :func:`~scipy.ndimage.map_coordinates` when sampling
                the label image, merged over the nearest-neighbour default: ``order`` 0,
                ``mode`` ``"grid-constant"``, ``cval`` 0, and ``prefilter`` off. A key it
                names replaces the default's, so ``cval`` sets the fill outside the source.
            **kwargs: Further transform and tiling keywords forwarded to
                :class:`~sidus.tools.apply_transforms.ApplyTransformsToImages`.

        Returns:
            The transformed label image for ``element_id``, or a dict of transformed label
            images keyed by element id when no element is named. A multiscale element with
            no scale given or set on the handler is returned as a :class:`~xarray.DataTree`
            with every scale transformed.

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
