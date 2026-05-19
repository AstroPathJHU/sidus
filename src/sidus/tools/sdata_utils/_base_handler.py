"""
The location of the base handler class for accessing SpatialData elements.
"""

from dataclasses import asdict
from types import MappingProxyType
from typing import Any, Sequence, Mapping

from spatialdata import SpatialData, get_extent

from sidus.tools.sdata_utils._utils import BBox
from sidus.tools.sdata_utils._element_resolver import resolve_elements
from sidus.tools.sdata_utils._elements import (
    BaseElementSpec,
    DataElementType,
    SpatialContext,
    SpatialElementSpec,
)


class DataHandlerBase:
    """
    Shared access patterns for type-specific handlers.
    """

    element_type: DataElementType | None = None

    def __init__(
        self,
        sdata: SpatialData,
        elements: Sequence[BaseElementSpec],
        context: SpatialContext,
    ):
        self.sdata: SpatialData = sdata
        self.elements: list[BaseElementSpec] = list(elements)
        self.context: SpatialContext = context

    def __len__(self) -> int:
        return len(self.elements)

    def __iter__(self):
        return iter(self.elements)

    @classmethod
    def from_inputs(
        cls,
        *args,
        cls_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ):
        """
        Generate a handler instance by resolving input args with the resolver.

        This is a convenience method for creating type-specific handlers
        directly from input arguments, without needing to manually call the
        resolver first.
        """
        if cls.element_type is None:
            raise TypeError(
                "`from_inputs` can only be used on a typed handler class."
            )

        sdata, elements, context = resolve_elements(
            *args, element_type=cls.element_type, **kwargs
        )
        elements = [e for e in elements if e.element_type == cls.element_type]

        return cls(sdata, elements, context, **cls_kwargs)

    @staticmethod
    def _set_attr(element: BaseElementSpec, updates: dict[str, Any]) -> None:
        for key, value in updates.items():
            if hasattr(element, key):
                setattr(element, key, value)
            else:
                element.kwargs[key] = value

    @staticmethod
    def _normalize_filter_values(
        value: str | Sequence[str] | None,
    ) -> set[str] | set[None] | None:
        """
        Normalize scalar/list query inputs into a set for filtering.
        """
        if value is None:
            return None
        if isinstance(value, str):
            return {value}
        return set(value)

    @property
    def samples(self) -> list[str | None]:
        """
        Return selected sample identifiers.
        """
        return list(dict.fromkeys(e.sampleid for e in self.elements))

    def _query_element(
        self,
        element: BaseElementSpec,
        *,
        as_objects: bool = False,
        include_specs: bool = False,
    ) -> Any:
        """
        Return a queried element value in the requested output format.

        If ``include_objects=False``, returns the resolved spec for the
        element. If ``include_objects=True``, returns a dict containing the
        resolved spec and the element object itself under the "element" key.

        Args:
            element_id: The element key to query.
            sampleid: The sample ID the element belongs to.
            element_type: The element type to which the element belongs.
            spec: The resolved target spec for the element.
            as_objects: Whether to return element objects instead of just
                their specs.
            include_specs: Whether to include the resolved specs in the output.
        """
        if not as_objects:
            return element
        if include_specs:
            return {
                "element": self.sdata[element.element_id],
                **asdict(element),
            }
        return self.sdata[element.element_id]

    def query_elements(
        self,
        element_id: str | Sequence[str] | None = None,
        sampleid: str | Sequence[str] | None = None,
        element_type: str | Sequence[str] | None = None,
        *,
        as_objects: bool = False,
        include_specs: bool = False,
    ) -> list[BaseElementSpec] | list[dict[str, Any]]:
        """
        Return nested elements filtered by id, sample, and/or type.

        The output format is a nested mapping of sampleid -> element type
        -> element id -> resolved spec, optionally including element objects
        under the "element" key.

        Args:
            element_id: Element id(s) to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id(s) to filter by. If ``None``, no filtering is
                applied on sample ids.
            element_type: Element type(s) to filter by. If ``None``, no
                filtering is applied on element types.
            as_objects: Whether to return element objects instead of just
                their specs.
            include_specs: Whether to include the resolved specs in the output.

        Returns:
            A nested mapping of sampleid -> element type -> element id ->
            resolved spec, optionally including element objects
            under the "element" key.
        """
        id_filter = self._normalize_filter_values(element_id)
        sample_filter = self._normalize_filter_values(sampleid)
        type_filter = self._normalize_filter_values(
            element_type or self.element_type
        )

        out = []
        for element in self.elements:
            if id_filter is not None and element.element_id not in id_filter:
                continue
            if (
                sample_filter is not None
                and element.sampleid not in sample_filter
            ):
                continue
            if (
                type_filter is not None
                and element.element_type not in type_filter
            ):
                continue

            out.append(
                self._query_element(
                    element,
                    as_objects=as_objects,
                    include_specs=include_specs,
                )
            )
        return out

    def element_ids(
        self,
        element_id: str | Sequence[str] | None = None,
        sampleid: str | Sequence[str] | None = None,
        element_type: str | Sequence[str] | None = None,
        *,
        by_sample: bool = False,
    ) -> list[str] | dict[str | None, list[str]]:
        """
        Return element ids filtered by id, sample, and/or type.

        Args:
            element_id: Element id(s) to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id(s) to filter by. If ``None``, no filtering is
                applied on sample ids.
            element_type: Element type(s) to filter by. If ``None``, no
                filtering is applied on element types.
            by_sample: Whether to return a mapping of sampleid to element ids
                instead of a flat list.

        Returns:
            A list of element ids matching the specified filters.
        """
        queried = self.query_elements(element_id, sampleid, element_type)
        if not by_sample:
            return [eid.element_id for eid in queried]
        #
        samples = set(e.sampleid for e in queried)
        out = {}
        for sample in samples:
            out[sample] = [
                eid.element_id for eid in queried if eid.sampleid == sample
            ]
        return out

    def get_elements(
        self,
        element_id: str | Sequence[str] | None = None,
        sampleid: str | Sequence[str] | None = None,
        element_type: str | Sequence[str] | None = None,
        *,
        as_objects: bool = True,
        include_specs: bool = False,
    ) -> list[Any | BaseElementSpec] | list[dict[str, Any]]:
        """
        Return element objects filtered by id, sample, and/or type.

        Args:
            element_id: Element id(s) to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id(s) to filter by. If ``None``, no filtering is
                applied on sample ids.
            element_type: Element type(s) to filter by. If ``None``, no
                filtering is applied on element types.
            as_objects: Whether to return element objects instead of just
                their specs.
            include_specs: Whether to include the resolved specs in the output.

        Returns:
            A nested mapping of sampleid -> element type -> element id ->
            element object, optionally including resolved specs under the
            "spec" key.
        """
        queried = self.query_elements(
            element_id,
            sampleid,
            element_type,
            as_objects=as_objects,
            include_specs=include_specs,
        )
        return queried

    def get_element(
        self,
        element_id: str | None = None,
        sampleid: str | None = None,
        element_type: str | None = None,
        *,
        as_object: bool = True,
        include_specs: bool = False,
    ) -> dict[str, Any] | BaseElementSpec:
        """
        Get the image element to use

        Args:
            element_id: Element id to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id to filter by. If ``None``, no filtering is
                applied on sample ids.
            element_type: Element type to filter by. If ``None``, no
                filtering is applied on element types.
            include_specs: Whether to include the resolved spec in the output.

        Returns:
            The element object matching the specified filters.
        """
        matches = self.get_elements(
            element_id,
            sampleid,
            element_type,
            as_objects=as_object,
            include_specs=include_specs,
        )
        if len(matches) == 0:
            raise ValueError(
                "No elements found matching the requested filters."
            )
        if len(matches) > 1:
            eids = self.element_ids(element_id, sampleid, element_type)
            raise ValueError(
                "Multiple elements found. Please provide more specific "
                f"filters. Available elements: {eids}"
            )
        return matches[0]

    def set_attrs(
        self,
        element_id: str | None = None,
        sampleid: str | None = None,
        element_type: str | None = None,
        **updates: Any,
    ):
        """
        Update all matching elements in place.
        """
        elements = self.get_elements(
            element_id=element_id,
            sampleid=sampleid,
            element_type=element_type,
            as_objects=False,
        )

        for element in elements:
            self._set_attr(element, updates)

    def iter_elements(self):
        """
        Iterate over all elements, yielding their resolved specs and objects.
        """
        for spec in self.elements:
            yield spec, self.get_element(spec)

    def get_attr(
        self,
        attr_name: str,
        attr: Any | None = None,
        element_id: str | None = None,
    ) -> Any | None:
        """
        Get an attribute for the element.

        First checks the input, then the element spec,
        and finally the shared context.
        """
        if attr is not None:
            return attr
        #
        if element_id is None and len(self.elements) == 1:
            element_id = self.elements[0].element_id
        if isinstance(element_id, BaseElementSpec):
            element_id = element_id.element_id
        #
        if element_id is not None:
            #
            element: SpatialElementSpec = self.get_element(
                element_id=element_id, as_object=False
            )
            #
            if hasattr(element, attr_name):
                if getattr(element, attr_name) is not None:
                    return getattr(element, attr_name)
                default_setter = getattr(
                    self, f"_set_default_{attr_name}", None
                )
                if default_setter is not None:
                    default_setter(element_id)
                    return getattr(element, attr_name)
        #
        if hasattr(self.context, attr_name):
            return getattr(self.context, attr_name)
        #
        return None

    def get_bbox(
        self,
        element_id: str | None = None,
        bbox: (
            BBox
            | dict[str, float | tuple[float, float]]
            | tuple[float, float, float, float]
            | tuple[float, float, float, float, float, float]
            | None
        ) = None,
    ) -> BBox:
        """
        Get the bounding box for the element.

        First checks the input, then the element spec,
        and finally the shared context.
        """
        bbox = self.get_attr("bbox", bbox, element_id)
        return BBox.from_input(bbox)

    def get_coordinate_system(
        self,
        element_id: str | None = None,
        coordinate_system: str | None = None,
    ) -> str | None:
        """
        Get the coordinate system for the element.

        First checks the input, then the element spec, and finally the shared
        context.
        """
        return self.get_attr("coordinate_system", coordinate_system, element_id)

    def get_scale(
        self,
        element_id: str | None = None,
        scale: str | None = None,
    ) -> str | None:
        """
        Get the scale for the element.

        First checks the input, then the element spec, and finally the shared
        context.
        """
        return self.get_attr("scale", scale, element_id)

    def _set_default_bbox(self, element_id: str) -> None:
        """
        Get the default bounding box for an element.

        This is used as a fallback when no bbox is specified in the element spec
        or the shared context. By default, this returns the bounds of the
        element in the coordinate system.
        """
        element = self.sdata[element_id]
        shape = get_extent(
            element, self.get_coordinate_system(element_id=element_id)
        )
        self.set_attrs(element_id, bbox=shape)

    def set_spatial_extent(
        self,
        bbox: (
            BBox
            | dict[str, float | tuple[float, float]]
            | tuple[float, float, float, float]
            | tuple[float, float, float, float, float, float]
            | None
        ) = None,
    ) -> None:
        """
        Set the default spatial extent for all elements.

        This is used as a fallback when no bbox is specified in the element
        specs or the shared context. By default, this sets the context bbox
        to the bounds of all elements in the coordinate system.
        """
        if bbox is not None:
            self.context.bbox = BBox.from_input(bbox)
            return
        #
        all_bbs = []
        #
        for element in self.elements:
            #
            if element.element_type == "tables":
                continue
            #
            element_id = element.element_id
            bb = self.get_bbox(element_id=element_id)
            #
            if bb is not None:
                all_bbs.append(bb)
        #
        if len(all_bbs) == 0:
            return
        #
        all_bbs = list(zip(*all_bbs))
        #
        global_bb = (
            min(all_bbs[0]),
            max(all_bbs[1]),
            min(all_bbs[2]),
            max(all_bbs[3]),
        )
        #
        self.context.bbox = global_bb

    def get_spatial_extent(
        self,
        bbox: (
            BBox
            | dict[str, float | tuple[float, float]]
            | tuple[float, float, float, float]
            | tuple[float, float, float, float, float, float]
            | None
        ) = None,
        full: bool = False,
    ) -> BBox | None:
        """Get the spatial extent for the element."""
        if bbox is not None:
            bbox = BBox.from_input(bbox)
            self.context.bbox = bbox
            return bbox
        #
        if not full and self.context.bbox is not None:
            return self.context.bbox
        #
        if self.context.bounds is not None:
            return self.context.bounds
        #
        if self.context.coordinate_system is not None:
            self.set_spatial_extent()
            return self.context.bounds
        #
        return None
