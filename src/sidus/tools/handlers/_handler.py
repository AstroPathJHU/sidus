"""Holds the ElementHandler class for resolved access."""

import warnings
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal, Self

import awkward as ak
import dask.dataframe as dd
import numpy as np
import pandas as pd
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata.models import TableModel
from xarray import DataArray, DataTree

from sidus.logging.exceptions import QueryReturnFormError
from sidus.shared._constants.pkgconst import AnnDataCONST
from sidus.shared._docs import _docstring
from sidus.shared._types import BBoxInputType
from sidus.tools.elements._elements import ElementObjectType, SpatialContext
from sidus.tools.elements._resolver import resolve_elements
from sidus.tools.elements._types import DataElementType, UpdateScope
from sidus.tools.handlers._annotated import PointsHandler, ShapesHandler
from sidus.tools.handlers._images import ImageHandler
from sidus.tools.handlers._tables import TablesHandler
from sidus.utils._spatial import BBox
from sidus.utils.sdata_utils import lookup_element


class ElementHandler:
    """Resolved data access object."""

    # spatialdata warns for a table whose annotated element is absent; a queried table
    # returned without its element is an intended result of the SpatialData form.
    ORPHAN_TABLE_WARNING: ClassVar[str] = (
        r"The table is annotating .*, which is not present in the SpatialData object\."
    )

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
        self.labels: ImageHandler = self._make_handler(DataElementType.LABELS, ImageHandler)
        self.shapes: ShapesHandler = self._make_handler(DataElementType.SHAPES, ShapesHandler)
        self.points: PointsHandler = self._make_handler(DataElementType.POINTS, PointsHandler)
        self.tables: TablesHandler = self._make_handler(DataElementType.TABLES, TablesHandler)

    @classmethod
    def from_inputs(cls, *args, **kwargs) -> Self:
        """Build a local-scope handler by normalizing and resolving inputs."""
        sdata, elements, context = resolve_elements(*args, **kwargs)
        return cls(sdata, elements, context)

    @staticmethod
    def _restrict_to_surviving_instances(
        table: AnnData, frames: Mapping[str, GeoDataFrame | dd.DataFrame]
    ) -> AnnData:
        """Drop the rows of ``table`` whose instances did not survive in their frame.

        ``frames`` maps element ids to the queried frames assembled alongside ``table``.
        For each region ``table`` annotates that is among them, a row of that region is
        kept only when its instance key is in the frame's index, so the table matches
        the frame after its bounding box, sample, and region limits. Rows of regions
        absent from ``frames`` keep the table query's own subset. A points frame's index
        is computed for the match.
        """
        attrs = table.uns.get(TableModel.ATTRS_KEY) or {}
        region_key = attrs.get(TableModel.REGION_KEY_KEY)
        instance_key = attrs.get(TableModel.INSTANCE_KEY)
        regions = attrs.get(TableModel.REGION_KEY)
        regions = [regions] if isinstance(regions, str) else list(regions or [])
        present = [region for region in regions if region in frames]
        if not present or instance_key not in table.obs:
            return table
        #
        keep = np.ones(table.n_obs, dtype=bool)
        for region in present:
            frame = frames[region]
            index = frame.index.compute() if isinstance(frame, dd.DataFrame) else frame.index
            in_region = (
                table.obs[region_key].to_numpy() == region
                if region_key in table.obs
                else np.ones(table.n_obs, dtype=bool)
            )
            keep &= ~in_region | table.obs[instance_key].isin(index).to_numpy()
        return table if keep.all() else table[keep].copy()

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
    ) -> ImageHandler | ShapesHandler | PointsHandler | TablesHandler | None:
        """Return the typed handler for an element type."""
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
        handler: ImageHandler | ShapesHandler | PointsHandler | TablesHandler | None = None,
    ) -> bool:
        """Return True if the handler has elements of a given type."""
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
        self,
        element: ElementObjectType,
        axis: Literal["obs", "var"],
        *,
        as_mask: bool,
        as_table: bool,
    ) -> (
        DataArray
        | DataTree
        | GeoDataFrame
        | dd.DataFrame
        | np.ndarray
        | pd.Series
        | pd.DataFrame
        | ak.Array
        | AnnData
        | None
    ):
        """Run one element's query through the typed handler that owns its type.

        Tables pass ``axis``, ``as_mask``, and ``as_table`` through. When ``as_table``
        marks a :class:`~spatialdata.SpatialData` being assembled, a shapes frame gets
        its source element's instance index back, since the annotated frame moves a
        named index into a column and a table annotates shapes by their index; a points
        frame gets its source element's attrs re-attached, since dask expressions on the
        annotated frame drop them.
        """
        element_id = element.element_id
        handler = self.handler_for_element_type(element.element_type)
        if element.element_type == DataElementType.TABLES:
            return handler.query(element_id, axis=axis, as_mask=as_mask, as_table=as_table)
        #
        out = handler.query(element_id)
        if not as_table:
            return out
        source = self.sdata[element_id]
        if element.element_type == DataElementType.SHAPES:
            index_name = source.index.name
            if index_name is not None and out.index.name != index_name:
                out = out.set_index(index_name)
        elif element.element_type == DataElementType.POINTS:
            out.attrs.update(source.attrs)
        return out

    @_docstring.interpd
    def query(
        self,
        element_id: str | None = None,
        *,
        axis: Literal["obs", "var"] = AnnDataCONST.OBS,
        as_mask: bool = False,
        as_sdata: bool = False,
    ) -> (
        DataArray
        | DataTree
        | GeoDataFrame
        | dd.DataFrame
        | np.ndarray
        | pd.Series
        | pd.DataFrame
        | ak.Array
        | AnnData
        | dict[
            str,
            DataArray
            | DataTree
            | GeoDataFrame
            | dd.DataFrame
            | np.ndarray
            | pd.Series
            | pd.DataFrame
            | ak.Array
            | AnnData
            | None,
        ]
        | SpatialData
        | None
    ):
        """Select the resolved elements' data by their queries.

        Each element is queried by its kind:
        %{query_element_kinds}s
        Args:
            element_id: The element to select. When omitted, every resolved element is
                selected.
            axis: The axis a table result aligns to (obs or var).
            as_mask: Whether a table returns the boolean mask of the rows its filter
                keeps. Other kinds are unaffected.
            as_sdata: Whether to return the results as one
                :class:`~spatialdata.SpatialData`.

        Returns:
            The result for ``element_id``; a dict of results keyed by element id, in
            element order, when no element is named; or, with ``as_sdata``, a
            :class:`~spatialdata.SpatialData` holding each selected element's result
            under its element id. In that form shapes keep their instance index and
            transformations, points keep their attributes, and each table is the copy
            subset by its query, see the ``as_table`` form of
            :meth:`~.TablesHandler.query`. A table whose annotated shapes or points are
            also selected holds only the rows of the instances that remain in them. A
            table selected without the element it annotates keeps its region, instance,
            and sampleid keys even though that element is not in the result.

        Raises:
            QueryReturnFormError: If ``as_sdata`` and ``as_mask`` are both set.
            ValueError: If ``element_id`` matches none, or several, of the resolved
                elements.
        """
        if as_sdata and as_mask:
            raise QueryReturnFormError(QueryReturnFormError.AS_SDATA_WITH_MASK)
        #
        elements = self.elements
        if element_id is not None:
            [element_id] = self.lookup_element(label=element_id, expected=1)
            elements = [element for element in elements if element.element_id == element_id]
        #
        results = {
            element.element_id: self._query_element(
                element, axis, as_mask=as_mask, as_table=as_sdata
            )
            for element in elements
        }
        if as_sdata:
            frames = {
                element_id: result
                for element_id, result in results.items()
                if isinstance(result, GeoDataFrame | dd.DataFrame)
            }
            grouped: dict[str, dict[str, Any]] = {}
            for element in elements:
                result = results[element.element_id]
                if element.element_type == DataElementType.TABLES:
                    result = self._restrict_to_surviving_instances(result, frames)
                grouped.setdefault(element.element_type.value, {})[element.element_id] = result
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message=self.ORPHAN_TABLE_WARNING, category=UserWarning
                )
                return SpatialData(**grouped)
        if element_id is not None:
            return results[element_id]
        return results


def get_element_handler(*args, **kwargs) -> ElementHandler:
    """Convenience function to build an ElementHandler from input args.

    Args:
        args: Passed to :func:`~.resolve_elements` for normalization and
            resolution of inputs.
        kwargs: Passed to :func:`~.resolve_elements` for normalization and
            resolution of inputs.
    """
    return ElementHandler.from_inputs(*args, **kwargs)
