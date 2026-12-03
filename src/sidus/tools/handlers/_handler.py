"""Holds the ElementHandler class for resolved access."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Literal, Self

import dask.dataframe as dd
import numpy as np
import pandas as pd
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData, get_pyramid_levels
from xarray import DataArray, DataTree

from sidus.logging.exceptions import QueryFormRefusalError
from sidus.logging.warnings import _suppress_spatialdata_warnings
from sidus.shared._constants.pkgconst import AnnDataCONST
from sidus.shared._docs import _docstring
from sidus.shared._types import BBoxInputType, QueryResultType
from sidus.tools._query._expr import GroupBy
from sidus.tools.elements._elements import ElementObjectType, SpatialContext
from sidus.tools.elements._resolver import resolve_elements
from sidus.tools.elements._types import DataElementType, UpdateScope
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.tools.handlers._handler_base import concat_grouped
from sidus.tools.handlers._images import ImageHandler
from sidus.tools.handlers._labels import LabelsHandler
from sidus.tools.handlers._tables import TablesHandler
from sidus.utils._spatial import BBox
from sidus.utils._tables import _get_table_keys
from sidus.utils._utils import _as_list
from sidus.utils.sdata_utils import lookup_element


class ElementHandler:
    """Resolved data access object."""

    def __init__(
        self,
        sdata: SpatialData,
        elements: Sequence[ElementObjectType],
        context: SpatialContext,
    ) -> None:
        self.sdata: SpatialData = sdata
        """
        Resolved SpatialData object, which may be a subset of the input data.
        """
        self.elements: list[ElementObjectType] = list(elements)
        """List of resolved element specifications from input args."""
        self.context: SpatialContext = context
        """Resolved spatial context for elements selected."""

        self.images: ImageHandler = self._make_handler(DataElementType.IMAGES, ImageHandler)
        self.labels: LabelsHandler = self._make_handler(DataElementType.LABELS, LabelsHandler)
        self.shapes: ShapesHandler = self._make_handler(DataElementType.SHAPES, ShapesHandler)
        self.points: PointsHandler = self._make_handler(DataElementType.POINTS, PointsHandler)
        self.tables: TablesHandler = self._make_handler(DataElementType.TABLES, TablesHandler)

    @classmethod
    def from_inputs(cls, *args, **kwargs) -> Self:
        """Build a local-scope handler by normalizing and resolving inputs."""
        sdata, elements, context = resolve_elements(*args, **kwargs)
        return cls(sdata, elements, context)

    @property
    def samples(self) -> list[str | None]:
        """Return selected sample identifiers."""
        return list(dict.fromkeys(element.sampleid for element in self.elements))

    @property
    def element_ids(self) -> list[str]:
        """Return selected element identifiers."""
        return [element.element_id for element in self.elements]

    @property
    def element_types(self) -> list[DataElementType]:
        """Return selected element types."""
        return [element.element_type for element in self.elements]

    @property
    def coordinate_system(self) -> str | None:
        """Return the coordinate system for the selected elements."""
        return self.context.coordinate_system

    @coordinate_system.setter
    def coordinate_system(self, value: str | None) -> None:
        """Set the coordinate system for the selected elements."""
        if self.context.coordinate_system == value:
            return
        #
        self.context.coordinate_system = value
        #
        for element in self.elements:
            if element.element_type == DataElementType.TABLES:
                continue
            element.coordinate_system = value
            element.bounds = None
            element.bbox = None

    def elements_for(self, element_type: DataElementType) -> list[ElementObjectType]:
        """Return list of elements for a given element type."""
        return [element for element in self.elements if element.element_type == element_type]

    def _make_handler(self, element_type: DataElementType, handler_cls: type[Self]) -> Self:
        return handler_cls(self.sdata, self.elements_for(element_type), context=self.context)

    def handler_for_element_type(
        self, element_type: DataElementType, *, spatial: bool = False
    ) -> ImageHandler | LabelsHandler | ShapesHandler | PointsHandler | TablesHandler | None:
        """Return the typed handler for an element type.

        Args:
            element_type: The element type to look up.
            spatial: If ``True``, tables have no handler.

        Returns:
            The handler, or ``None`` when the type has none.
        """
        if element_type == DataElementType.IMAGES:
            return self.images
        if element_type == DataElementType.LABELS:
            return self.labels
        if element_type == DataElementType.SHAPES:
            return self.shapes
        if element_type == DataElementType.POINTS:
            return self.points
        if element_type == DataElementType.TABLES and not spatial:
            return self.tables
        return None

    def has_elements(
        self,
        element_type: DataElementType | None = None,
        *,
        handler: (
            ImageHandler | LabelsHandler | ShapesHandler | PointsHandler | TablesHandler | None
        ) = None,
    ) -> bool:
        """Return True if the handler has elements of a given type.

        Args:
            element_type: The element type to check. If ``None`` and no ``handler`` is
                given, every element type is checked.
            handler: The handler to check, used in place of the one for ``element_type``.
        """
        if handler is None and element_type is None:
            return any(self.has_elements(element_type=etype) for etype in DataElementType)
        if handler is None:
            handler = self.handler_for_element_type(element_type)
        return handler is not None and bool(handler.elements)

    def _get_element_bounds(self, element: ElementObjectType) -> BBox | None:
        """Return spatial extent for one selected spatial element."""
        handler = self.handler_for_element_type(element.element_type, spatial=True)
        if handler is None:
            return None
        return handler.get_bounds(element_id=element.element_id, scope=UpdateScope.ELEMENT)

    def set_global_bounds(self) -> None:
        """Compute and cache context bounds across selected spatial elements."""
        if not self.elements:
            msg = (
                "No elements found for provided inputs. Cannot determine "
                "bounds. Please verify input data and element selection "
                "parameters."
            )
            raise ValueError(msg)
        boxes: list[BBox] = []
        for element in self.elements:
            bbox = self._get_element_bounds(element)
            if bbox is not None:
                boxes.append(bbox)

        if not boxes:
            msg = (
                "Could not determine bounds across selected spatial "
                "elements. Please provide bbox or bounds for at least one "
                "spatial element."
            )
            raise ValueError(msg)
        self.context.bounds = BBox(
            ymin=min(box.ymin for box in boxes),
            ymax=max(box.ymax for box in boxes),
            xmin=min(box.xmin for box in boxes),
            xmax=max(box.xmax for box in boxes),
        )

    def initialize_extent(self) -> None:
        """Initialize the context bounds if not already set."""
        if self.context.bounds is None:
            self.set_global_bounds()

    def get_global_bounds(self, bbox: BBox | BBoxInputType | None = None) -> BBox | None:
        """Return explicit bbox, cached context bounds, or computed extent."""
        if bbox is not None:
            return BBox.from_input(bbox)
        #
        self.initialize_extent()
        return self.context.bounds

    def lookup_element(
        self,
        element_type: DataElementType | None = None,
        label: str | None = None,
        sampleid: str | int | None = None,
        *,
        expected: int | bool | None = None,
        exclusive_label: bool = True,
    ) -> list[str]:
        """Return elements matching a given label and/or sampleid."""
        if element_type is None:
            return lookup_element(
                self.element_ids,
                label=label,
                sampleid=sampleid,
                expected=expected,
                exclusive_label=exclusive_label,
            )
        #
        handler = self.handler_for_element_type(element_type)
        return handler.lookup_element(
            label=label,
            sampleid=sampleid,
            expected=expected,
            exclusive_label=exclusive_label,
        )

    def get_sample_context(
        self, sampleid: str | None, *, coordinate_system: str | bool | None = None
    ) -> Self:
        """Return a new handler with only elements from a given sample.

        Args:
            sampleid: Sample identifier to filter by, if None only one sample
                must be present in the handler's elements and will be returned.
            coordinate_system: Coordinate system to use for the sample handler.
        """
        if sampleid is None:
            if len(self.samples) > 1:
                msg = (
                    "Multiple samples found in handler elements. Please "
                    "specify a sampleid to disambiguate."
                )
                raise ValueError(msg)
            sampleid = self.samples[0]
        #
        sample_element_ids = self.lookup_element(sampleid=sampleid)
        sample_elements = [
            element for element in self.elements if element.element_id in sample_element_ids
        ]
        #
        context = SpatialContext.from_resolved_elements(
            self.sdata, sample_elements, coordinate_system=coordinate_system
        )
        #
        return ElementHandler(sdata=self.sdata, elements=sample_elements, context=context)

    def add_elements(self, elements: list[ElementObjectType]) -> None:
        """Add elements to the handler's resolved elements."""
        for element in elements:
            if element.element_id in self.element_ids:
                # replace existing element with new one
                self.elements = [
                    element if element.element_id == existing.element_id else existing
                    for existing in self.elements
                ]
            else:
                self.elements.append(element)
            element_handler = self.handler_for_element_type(element.element_type)
            element_handler.add_element(element)
        self.context.bounds = None

    def _query_element(
        self, element: ElementObjectType, axis: Literal["obs", "var"], *, as_table: bool
    ) -> QueryResultType:
        """Run one element's query through its typed handler."""
        handler = self.handler_for_element_type(element.element_type)
        if element.element_type == DataElementType.TABLES:
            return handler.query(
                element.element_id, element.sampleid, axis=axis, as_table=as_table
            )
        return handler.query(element.element_id)

    @staticmethod
    def _groupby(element: ElementObjectType) -> GroupBy | None:
        """Return the grouping of ``element``'s plan; images and labels carry no plan."""
        query = getattr(element, "query", None)
        return None if query is None else query.root.groupby

    def _selects_instances(self, element: ElementObjectType) -> bool:
        """Whether ``element``'s queried result may hold fewer instances than its source.

        A labels raster drops instances only when a bounding box crops it; a shapes or
        points frame also when its query has a clause. Images and tables annotate
        nothing. The box is the one configured at element or context scope.
        """
        if element.element_type in (DataElementType.IMAGES, DataElementType.TABLES):
            return False
        if self.handler_for_element_type(element.element_type).get_bbox(
            element.element_id, scope=UpdateScope.BOTH
        ):
            return True
        return element.element_type != DataElementType.LABELS and bool(element.query)

    @staticmethod
    def _instance_ids(
        result: GeoDataFrame | dd.DataFrame | DataArray | DataTree, instance_key: str
    ) -> pd.Index | pd.Series | np.ndarray:
        """Return the instance ids held in one element's queried result.

        A frame is read on its ``instance_key`` column, or on its index when it has no
        such column; of a points frame only that column is computed. A raster is read
        at the scale read, the finest scale of a multiscale result, which computes the
        raster.
        """
        if isinstance(result, DataTree):
            result = get_pyramid_levels(result, n=0)
        if isinstance(result, DataArray):
            return np.unique(result.values)
        #
        values = result[instance_key] if instance_key in result.columns else result.index
        return values.compute() if isinstance(values, dd.Series) else values

    def _select_remaining_instances(
        self,
        element: ElementObjectType,
        out: Mapping[str, GeoDataFrame | dd.DataFrame | DataArray | DataTree],
        instance_filtered: list[str],
        locs: dict[tuple[str, str], pd.Index | pd.Series | np.ndarray | None],
    ) -> AnnData | GeoDataFrame | dd.DataFrame | DataArray | DataTree:
        """Drop the rows of ``table`` which were subsetted in an annotating element."""
        if element.element_type != DataElementType.TABLES:
            return out[element.element_id]
        #
        table = out[element.element_id]
        regions, region_key, instance_key = _get_table_keys(table)
        table_regions = [region for region in regions if region in instance_filtered]
        #
        if not table_regions or instance_key not in table.obs:
            return table
        #
        keep = np.ones(table.n_obs, dtype=bool)
        for region in table_regions:
            #
            if locs.get((instance_key, region)) is None:
                locs[(instance_key, region)] = self._instance_ids(out[region], instance_key)
            ids = locs[(instance_key, region)]
            #
            in_region = (
                table.obs[region_key].to_numpy() == region
                if region_key in table.obs
                else np.ones(table.n_obs, dtype=bool)
            )
            #
            keep &= ~in_region | table.obs[instance_key].isin(ids).to_numpy()
        #
        return table if keep.all() else table[keep]

    @_docstring.interpd
    def query(
        self,
        element_id: str | None = None,
        *,
        axis: Literal["obs", "var"] = AnnDataCONST.OBS,
        as_sdata: bool = False,
    ) -> QueryResultType | dict[str, QueryResultType] | SpatialData:
        """Select the resolved elements' data by their queries.

        Each element is queried by its kind:
        %{query_element_kinds}s

        Args:
            element_id: The element to select. When omitted, every resolved element is
                selected.
            axis: The axis a table result aligns to (obs or var).
            as_sdata: Whether to return the results as one
                :class:`~spatialdata.SpatialData`.

        Returns:
            The result for ``element_id``, or for the one resolved element when none is
            named; a dict of results keyed by element id, in element order, when no
            element is named and several are resolved; or, with ``as_sdata``, a
            :class:`~spatialdata.SpatialData` holding each selected element's result
            under its element id. In that form shapes keep their instance index and
            transformations; points keep their attributes and their named index, and
            stay lazy with unknown divisions; and each table is the copy subset by its
            query, see the ``as_table`` form of :meth:`~.TablesHandler.query`. A table
            whose annotated shapes or points are also selected, and filtered by a
            clause or a bounding box, holds only the rows of the instances that remain
            in them; for points only the key column the table annotates them by is
            computed. A table whose annotated labels are also selected and cropped by a
            bounding box holds only the rows of the label ids in the crop, read at the
            finest scale returned. An element selected with no clauses and no bounding
            box keeps every instance, so its table keeps the rows of its own query and
            nothing is computed for it. A table selected without the element it
            annotates keeps its region, instance, and sampleid keys even though that
            element is not in the result. When no element is named and a selected
            element's query groups, the result is one :class:`~pandas.DataFrame` of the
            grouped relations led by an ``element_id`` categorical, see the Grouped plans
            section of :mod:`~sidus.tools.query_api`.

        Raises:
            QueryFormRefusalError: If ``as_sdata`` is set and a selected element's query
                groups, since a grouped query returns its groups without ``as_sdata``; or,
                when no element is named, a selected element's query groups and another
                element's does not.
            CompileError: If an element's storage cannot serve a grouping key or a
                reduced field; the Grouped plans section of :mod:`~sidus.tools.query_api`
                lists each refusal.
            ValueError: If ``element_id`` matches none, or several, of the resolved
                elements.
        """
        elements = (
            self.elements
            if element_id is None
            else [e for e in self.elements if e.element_id in _as_list(element_id)]
        )
        #
        groupbys = [groupby for e in elements if (groupby := self._groupby(e)) is not None]
        keys = [key.field for key in groupbys[0].keys] if groupbys else []
        if groupbys and as_sdata:
            raise QueryFormRefusalError(QueryFormRefusalError.GROUPED_PLAN, "as_sdata", keys)
        ungrouped = [e for e in elements if self._groupby(e) is None]
        if groupbys and element_id is None and ungrouped:
            base = (keys, ungrouped[0].element_type, ungrouped[0].element_id)
            raise QueryFormRefusalError(QueryFormRefusalError.UNGROUPED_ELEMENT, *base)
        #
        out = {e.element_id: self._query_element(e, axis, as_table=as_sdata) for e in elements}
        if groupbys and element_id is None:
            return concat_grouped(out, groupbys[0].order)
        if not as_sdata:
            return out[elements[0].element_id] if len(elements) == 1 else out
        #
        instance_filtered = [e.element_id for e in elements if self._selects_instances(e)]
        grouped = defaultdict(dict)
        locs = {}
        for element in elements:
            grouped[element.element_type][element.element_id] = (
                self._select_remaining_instances(element, out, instance_filtered, locs=locs)
            )
        with _suppress_spatialdata_warnings():
            return SpatialData(**grouped)


def get_element_handler(*args, **kwargs) -> ElementHandler:
    """Convenience function to build an ElementHandler from input args.

    Args:
        args: Passed to :func:`~.resolve_elements` for normalization and
            resolution of inputs.
        kwargs: Passed to :func:`~.resolve_elements` for normalization and
            resolution of inputs.
    """
    return ElementHandler.from_inputs(*args, **kwargs)
