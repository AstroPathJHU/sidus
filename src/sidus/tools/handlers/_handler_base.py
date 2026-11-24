"""The location of the base handler class for accessing SpatialData elements."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict
from types import MappingProxyType
from typing import Any, Self

import pandas as pd
from pandas.api.types import union_categoricals
from spatialdata import SpatialData, get_extent
from spatialdata.transformations import BaseTransformation, Identity, get_transformation

from sidus.shared._constants import SIDUSCONST
from sidus.shared._types import BBoxInputType, ElementType
from sidus.tools._query._types import GroupOrder
from sidus.tools.apply_transforms import transform_bbox
from sidus.tools.elements._elements import BaseElement, ElementObjectType, SpatialContext
from sidus.tools.elements._resolver import resolve_elements
from sidus.tools.elements._types import (
    ELEMENT_PROPERTY_REGISTRY,
    DataElementType,
    ElementProperty,
    UpdateScope,
)
from sidus.utils._spatial import BBox
from sidus.utils.sdata_utils import lookup_element


def concat_grouped(relations: Mapping[str, pd.DataFrame], order: GroupOrder) -> pd.DataFrame:
    """Concatenate grouped relations, outer, led by an element id categorical.

    The element ids order by id under ``sorted`` and as given under ``first_seen``; the
    columns follow the given order either way, and a column one relation lacks is missing
    in its rows. A column categorical in every relation holding it keeps a categorical
    dtype over the union of their categories.
    """
    element_ids = sorted(relations) if order == GroupOrder.SORTED else list(relations)
    relations = dict(relations)
    for label in dict.fromkeys(label for frame in relations.values() for label in frame):
        holding = [name for name, frame in relations.items() if label in frame]
        columns = [relations[name][label] for name in holding]
        if not all(isinstance(column.dtype, pd.CategoricalDtype) for column in columns):
            continue
        categories = union_categoricals(columns).categories
        for name, column in zip(holding, columns, strict=True):
            relations[name] = relations[name].assign(
                **{label: column.cat.set_categories(categories)}
            )
    out = pd.concat(
        relations.values(), keys=list(relations), names=[SIDUSCONST.ELEMENT_ID, None]
    ).reset_index(level=SIDUSCONST.ELEMENT_ID)
    out[SIDUSCONST.ELEMENT_ID] = pd.Categorical(
        out[SIDUSCONST.ELEMENT_ID], categories=element_ids
    )
    return out.sort_values(SIDUSCONST.ELEMENT_ID, kind="stable", ignore_index=True)


class DataHandlerBase:
    """Shared access patterns for type-specific handlers."""

    element_type: DataElementType | None = None

    def __init__(
        self, sdata: SpatialData, elements: list[ElementObjectType], context: SpatialContext
    ) -> None:
        self.sdata: SpatialData = sdata
        self.elements: list[ElementObjectType] = list(elements)
        self.context: SpatialContext = context

    def __len__(self) -> int:
        return len(self.elements)

    def __iter__(self) -> Iterator[ElementObjectType]:
        return iter(self.elements)

    @classmethod
    def from_inputs(
        cls, *args, cls_kwargs: Mapping[str, Any] = MappingProxyType({}), **kwargs
    ) -> Self:
        """Generate a handler instance from resolver-normalized inputs.

        This is a convenience method for creating type-specific handlers
        directly from input arguments, without needing to manually call the
        resolver first.
        """
        if cls.element_type is None:
            msg = "`from_inputs` can only be used on a typed handler class."
            raise TypeError(msg)
        sdata, elements, context = resolve_elements(
            *args, element_type=cls.element_type, **kwargs
        )
        if len(elements) == 0:
            msg = f"No elements found matching the requested filters. Filters: {kwargs}"
            raise ValueError(msg)
        return cls(sdata, elements, context, **cls_kwargs)

    @staticmethod
    def _set_attr(element: ElementObjectType, updates: dict[str, Any]) -> None:
        for key, value in updates.items():
            if hasattr(element, key):
                setattr(element, key, value)
            else:
                element.kwargs[key] = value

    @staticmethod
    def _normalize_filter_values(
        value: str | Sequence[str] | None,
    ) -> set[str] | set[None] | None:
        """Normalize scalar/list query inputs into a set for filtering."""
        if value is None:
            return None
        return {value} if isinstance(value, str) else set(value)

    @property
    def samples(self) -> list[str | None]:
        """Return selected sample identifiers.

        Returns:
            A list of unique sample identifiers for the elements in this handler.
            Does not filter out ``None`` values to stay aligned with the elements.
        """
        return list(dict.fromkeys(e.sampleid for e in self.elements))

    @property
    def sampleid(self) -> str | None:
        """The :term:`sampleid` for the current instance.

        If there is only one sample key for the dtype group, that is returned.
        Otherwise None is returned and the sampleid should be specified for
        methods that require it.

        Returns:
            The sampleid for the current instance, or ``None`` if there are multiple
            sample keys.
        """
        sample = [s for s in self.samples if s is not None]
        return sample[0] if len(sample) == 1 else None

    def _validate_element_query(
        self,
        element: ElementObjectType,
        *,
        as_objects: bool = False,
        include_configs: bool = False,
    ) -> Any:
        """Return a queried element value in the requested output format.

        If ``include_objects=False``, returns the resolved config for the
        element. If ``include_objects=True``, returns a dict containing the
        resolved config and the element object itself under the "element" key.

        Args:
            element: The element that has been selected.
            as_objects: Whether to return element objects instead of just
                their configs.
            include_configs: Whether to include the resolved configs in the
                output.
        """
        if not as_objects:
            return element
        if not include_configs:
            return self.sdata[element.element_id]
        return {"element": self.sdata[element.element_id], **asdict(element)}

    def query_elements(
        self,
        element_id: str | Sequence[str] | None = None,
        sampleid: str | Sequence[str] | None = None,
        *,
        as_objects: bool = False,
        include_configs: bool = False,
    ) -> (
        list[ElementObjectType | ElementType]
        | list[dict[str, ElementObjectType | ElementType]]
    ):
        """Return nested elements filtered by id, sample, and/or type.

        The output format is a nested mapping of sampleid -> element type
        -> element id -> resolved config, optionally including element objects
        under the "element" key.

        Args:
            element_id: Element id(s) to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id(s) to filter by. If ``None``, no filtering is
                applied on sample ids.
            as_objects: Whether to return element objects instead of just
                their configs.
            include_configs: Whether to include the resolved configs in the
                output.

        Returns:
            A nested mapping of sampleid -> element type -> element id ->
            resolved config, optionally including element objects
            under the "element" key.
        """
        id_filter = self._normalize_filter_values(element_id)
        sample_filter = self._normalize_filter_values(sampleid)
        #
        elements_to_query = [
            e
            for e in self.elements
            if e is not None
            and (id_filter is None or e.element_id in id_filter)
            and (sample_filter is None or e.sampleid in sample_filter)
        ]
        #
        return [
            self._validate_element_query(
                element,
                as_objects=as_objects,
                include_configs=include_configs,
            )
            for element in elements_to_query
        ]

    def element_ids(
        self,
        element_id: str | Sequence[str] | None = None,
        sampleid: str | Sequence[str] | None = None,
        *,
        by_sample: bool = False,
    ) -> list[str] | dict[str | None, list[str]]:
        """Return element ids filtered by id, sample, and/or type.

        Args:
            element_id: Element id(s) to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id(s) to filter by. If ``None``, no filtering is
                applied on sample ids.
            by_sample: Whether to return a mapping of sampleid to element ids
                instead of a flat list.

        Returns:
            A list of element ids matching the specified filters.
            Note that the element ids cannot be ``None``.
        """
        queried = self.query_elements(element_id, sampleid)
        if not by_sample:
            return [eid.element_id for eid in queried]
        #
        samples = {e.sampleid for e in queried}

        return {
            sample: [eid.element_id for eid in queried if eid.sampleid == sample]
            for sample in samples
        }

    def get_elements(
        self,
        element_id: str | Sequence[str] | None = None,
        sampleid: str | Sequence[str] | None = None,
        *,
        as_objects: bool = True,
        include_configs: bool = False,
    ) -> (
        list[ElementObjectType | ElementType]
        | list[dict[str, ElementObjectType | ElementType]]
    ):
        """Return element objects filtered by id, sample, and/or type.

        Args:
            element_id: Element id(s) to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id(s) to filter by. If ``None``, no filtering is
                applied on sample ids.
            as_objects: Whether to return element objects instead of just
                their configs.
            include_configs: Whether to include the resolved configs in the
                output.

        Returns:
            A nested mapping of sampleid -> element type -> element id ->
            element object, optionally including resolved configs under the
            "config" key.
        """
        return self.query_elements(
            element_id, sampleid, as_objects=as_objects, include_configs=include_configs
        )

    def get_element(
        self,
        element_id: str | None = None,
        sampleid: str | None = None,
        *,
        as_object: bool = True,
        include_configs: bool = False,
    ) -> dict[str, ElementObjectType | ElementType] | ElementObjectType | ElementType:
        """Get the image element to use.

        Args:
            element_id: Element id to filter by. If ``None``, no filtering
                is applied on element ids.
            sampleid: Sample id to filter by. If ``None``, no filtering is
                applied on sample ids.
            as_object: Whether to return an element object from ``sdata``
                (``True``) or resolved element config (``False``).
            include_configs: Whether to include the resolved config in the
                output.

        Returns:
            The element object matching the specified filters.
        """
        matches = self.get_elements(
            element_id, sampleid, as_objects=as_object, include_configs=include_configs
        )
        if len(matches) == 0:
            msg = (
                "No elements found matching the requested filters. "
                f"Filters: element_id={element_id}, sampleid={sampleid}"
            )
            raise ValueError(msg)
        if len(matches) > 1:
            eids = self.element_ids(element_id, sampleid)
            msg = (
                "Multiple elements found matching the requested filters. "
                f"Filters: element_id={element_id}, sampleid={sampleid}. "
                f"Available elements: {eids}"
            )
            raise ValueError(msg)
        return matches[0]

    def iter_elements(self) -> Iterator[tuple[ElementObjectType]]:
        """Iterate over all elements with config and resolved object pairs."""
        for config in self.elements:
            yield config, self.get_element(config)

    def lookup_element(
        self,
        label: str | None = None,
        sampleid: str | int | None = None,
        *,
        expected: int | bool | None = None,
        exclusive_label: bool = True,
    ) -> list[str]:
        """Return elements matching a given label and/or sampleid."""
        return lookup_element(
            self.element_ids(),
            label=label,
            sampleid=sampleid,
            expected=expected,
            exclusive_label=exclusive_label,
        )

    def add_element(self, new_element: ElementObjectType) -> None:
        """Add a new element to the handler.

        Args:
            new_element: A new element object to add to the handler.
        """
        if new_element.element_id in [element.element_id for element in self.elements]:
            self.elements = [
                new_element if new_element.element_id == existing.element_id else existing
                for existing in self.elements
            ]
        else:
            self.elements.append(new_element)

    def _compute_property_default(
        self, prop: ElementProperty | None, element_id: str | None = None
    ) -> Any | None:
        """Compute and optionally cache property defaults from handler hooks."""
        if prop is None:
            return None
        #
        default_setter_name = f"_set_default_{prop.name}"
        #
        if not hasattr(self, default_setter_name) or (
            prop.update_scope == UpdateScope.ELEMENT and element_id is None
        ):
            return None
        #
        default_setter = getattr(self, default_setter_name)
        #
        default_setter(element_id)
        #
        if prop.in_scope(test_scope=UpdateScope.ELEMENT) and element_id is not None:
            element = self.get_element(element_id=element_id, as_object=False)
            return getattr(element, prop.name)
        #
        return getattr(self.context, prop.name)

    def get_attr(
        self,
        attr_name: str,
        attr: Any | None = None,
        element_id: str | None = None,
        scope: UpdateScope | str | None = None,
    ) -> Any | None:
        """Get an attribute for the element.

        Find the attribute value for the element, if an input value is passed
        that is returned (lets arguments call this without first checking the input
        on their own). Next, check for the input value in the element's own attributes
        and finally falls back to search in the shared context. If the attribute is
        not found in any of these locations, it will call the handler's default setter
        for the attribute, if one is defined, and store then return the computed default
        value.
        """
        prop = ELEMENT_PROPERTY_REGISTRY.get(attr_name)
        #
        if attr is not None and not (isinstance(attr, BBox) and not attr):
            if prop is not None:
                return prop.parser(attr)
            return attr
        #
        if element_id is None and len(self.elements) == 1:
            element_id = self.elements[0].element_id
        #
        if isinstance(element_id, BaseElement):
            element_id = element_id.element_id
        #
        if element_id is not None and (
            prop is None or prop.in_scope(scope, UpdateScope.ELEMENT)
        ):
            element = self.get_element(element_id=element_id, as_object=False)
            element_value = getattr(element, attr_name)
            if element_value is not None and not (
                isinstance(element_value, BBox) and not element_value
            ):
                return element_value
        #
        if prop is not None and prop.in_scope(scope, UpdateScope.CONTEXT):
            context_value = getattr(self.context, attr_name, None)
            if context_value is not None and not (
                isinstance(context_value, BBox) and not context_value
            ):
                return context_value
        #
        return self._compute_property_default(prop, element_id)

    def get_bbox(
        self,
        element_id: str | None = None,
        bbox: BBox | BBoxInputType | None = None,
        scope: UpdateScope | str | None = None,
    ) -> BBox:
        """Get the bounding box for the element.

        First checks the input, then the element,
        and finally the shared context.
        """
        return self.get_attr("bbox", bbox, element_id, scope)

    def get_coordinate_system(
        self,
        element_id: str | None = None,
        coordinate_system: str | None = None,
        scope: UpdateScope | str | None = None,
    ) -> str | None:
        """Get the coordinate system for the element.

        First checks the input, then the element, and finally the shared
        context.
        """
        return self.get_attr("coordinate_system", coordinate_system, element_id, scope)

    def get_transformation(
        self,
        element_id: str | None = None,
        coordinate_system: str | None = None,
        scope: UpdateScope | str | None = None,
        *,
        element_object: Any | None = None,
    ) -> BaseTransformation:
        """Get the transformations for an element.

        If the element coordinate system is not found, an identity
        transformation is returned.

        Args:
            element_id: The element id for the image. This can be a
                string, a list of strings, or a :class:`~xarray.DataArray`
                containing the image data with an index that matches the
                element id.
            coordinate_system: Target coordinate system for lookup.
            scope: The scope to use for coordinate system lookup
                (element or context - for global). If not provided,
                will use the global context.
            element_object: A pre-resolved element. If not provided, the
                element will be resolved from the element id.

        Returns:
            The transformations for the image element.
        """
        if element_object is None:
            element_object = self.get_element(element_id)
        #
        coordinate_system = self.get_coordinate_system(element_id, coordinate_system, scope)
        #
        if coordinate_system is None:
            return Identity()
        #
        return get_transformation(element_object, coordinate_system)

    def get_scale(
        self,
        element_id: str | None = None,
        scale: str | None = None,
        scope: UpdateScope | str | None = None,
    ) -> str | None:
        """Get the scale for the element.

        First checks the input, then the element, and finally the shared
        context.
        """
        return self.get_attr("scale", scale, element_id, scope)

    def set_attrs(
        self,
        element_id: str | None = None,
        sampleid: str | None = None,
        *,
        scope: UpdateScope | str | None = None,
        **updates: Any,
    ) -> None:
        """Update all matching elements in place."""
        updates = dict(updates)
        #
        update_keys = list(updates.keys())
        for key in update_keys:
            #
            prop = ELEMENT_PROPERTY_REGISTRY.get(key)
            if prop is None:
                continue
            #
            value = prop.parser(updates[key])
            #
            if prop.in_scope(scope, UpdateScope.ELEMENT):
                updates[key] = value
            if prop.in_scope(scope, UpdateScope.CONTEXT):
                setattr(self.context, key, value)
                updates.pop(key)
        #
        if not updates:
            return
        #
        queried_elements = self.get_elements(
            element_id=element_id, sampleid=sampleid, as_objects=False
        )
        #
        for element in queried_elements:
            self._set_attr(element, updates)

    def _set_spatial_extent(self) -> None:
        """Set the default spatial extent for all elements.

        This is used as a fallback when no bbox is specified in the element
        or the shared context. By default, this sets the context bbox
        to the bounds of all elements in the coordinate system.
        """
        #
        all_bbs: list[BBox] = []
        for element in self.elements:
            bb = self.get_bbox(element_id=element.element_id)
            if bb is None or (isinstance(bb, BBox) and not bb):
                bb = self.get_attr(
                    "bounds", element_id=element.element_id, scope=UpdateScope.ELEMENT
                )
            if bb is None or (isinstance(bb, BBox) and not bb):
                msg = (
                    f"Could not determine spatial extent for element "
                    f"{element.element_id}. Please specify a bbox or bounds "
                    "in the element config or the shared context."
                )
                raise ValueError(msg)

            all_bbs.append(bb)
        #
        if len(all_bbs) == 0:
            return
        #
        global_bb = BBox(
            ymin=min(bb.ymin for bb in all_bbs),
            ymax=max(bb.ymax for bb in all_bbs),
            xmin=min(bb.xmin for bb in all_bbs),
            xmax=max(bb.xmax for bb in all_bbs),
        )
        #
        self.context.bounds = global_bb

    def _set_default_bounds(self, element_id: str | None) -> None:
        """Get the default bounding box for an element.

        This is used as a fallback when no bbox is configured in the element
        or the shared context. By default, this returns the bounds of the
        element in the coordinate system.
        """
        if self.element_type == DataElementType.TABLES:
            msg = "Spatial extent cannot be computed for table elements."
            raise NotImplementedError(msg)
        #
        if element_id is None:
            self._set_spatial_extent()
            return
        #
        shape = get_extent(
            self.sdata[element_id], self.get_coordinate_system(element_id=element_id)
        )
        self.set_attrs(element_id, bounds=shape, scope=UpdateScope.ELEMENT)

    def get_bounds(
        self,
        element_id: str | None = None,
        bbox: BBox | BBoxInputType | None = None,
        scope: UpdateScope | str | None = None,
    ) -> BBox | None:
        """Get the output bounding box for the element.

        If a bbox is provided, it will be used directly. Otherwise, it will
        be inferred from element bounds.
        """
        prop = ELEMENT_PROPERTY_REGISTRY["bounds"]
        scope = prop.parse_scope(scope)
        #
        bbox = self.get_bbox(element_id, bbox, scope)
        #
        if (bbox is None or (isinstance(bbox, BBox) and not bbox)) and prop.in_scope(
            scope, UpdateScope.CONTEXT
        ):
            bbox = self.get_attr("bounds", element_id=element_id, scope=UpdateScope.CONTEXT)
        #
        if bbox is None or (isinstance(bbox, BBox) and not bbox):
            bbox = self.get_attr("bounds", element_id=element_id, scope=scope)
        #
        if bbox is None or (isinstance(bbox, BBox) and not bbox):
            msg = (
                "Bounding box could not be computed on the image. "
                "Please provide a bbox or set bounds in the element "
                "or context attributes."
            )
            raise ValueError(msg)
        #
        return bbox

    def get_transformed_bbox(
        self,
        element_id: str | None = None,
        coordinate_system: str | None = None,
        bbox: BBox | BBoxInputType | None = None,
        scope: UpdateScope | str | None = None,
        *,
        element_object: Any | None = None,
        inverse: bool = True,
    ) -> BBox:
        """Get the transformed bounding box for the element."""
        bbox = self.get_bounds(element_id, bbox=bbox, scope=scope)
        #
        transforms = self.get_transformation(
            element_id, coordinate_system, scope, element_object=element_object
        )
        return transform_bbox(bbox, transforms, inverse=inverse)
