"""Helper classes for selecting elements from SpatialData instances."""

from collections.abc import Mapping
from typing import ClassVar

from spatialdata import SpatialData

from sidus.shared.utils._tables import get_sidus_keys
from sidus.shared.utils.sdata_utils import lookup_element
from sidus.tools.elements._elements import (
    BaseElement,
    DataElementType,
    ElementRequest,
    SpatialContext,
)
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
)
from sidus.tools.elements._request_set import ElementRequestSet


class _ElementSelector:
    """Lookup concrete element keys from resolved selection configs.

    The selector applies the active element-type filter before matching keys.
    Images and labels use Sidus default labels when an explicit element ID is
    omitted. Element types without a default label return all keys only when
    strict matching is disabled.
    """

    _DEFAULT_SAMPLE_LABELS: ClassVar[dict[DataElementType, str | None]] = {
        DataElementType.IMAGES: "image",
        DataElementType.LABELS: "labels",
        DataElementType.SHAPES: None,
        DataElementType.POINTS: None,
        DataElementType.TABLES: None,
    }

    def __init__(
        self,
        sdata: SpatialData,
        element_type: (
            DataElementType | str | list[DataElementType | str] | None
        ),
        *,
        strict: bool = False,
    ) -> None:
        self.sdata = sdata
        self.element_type = DataElementType.normalize_to_list(element_type)
        self.strict = strict

    def valid_element_keys(
        self, element_type: DataElementType | str
    ) -> list[str]:
        """Return available element keys for one ``SpatialData`` type.

        Args:
            element_type: Element collection to inspect.

        Returns:
            Concrete keys in the requested collection, or an empty list when
            the collection is empty and the type was not explicitly requested.

        Raises:
            ValueError: If the requested element type is active but no elements
                of that type exist in the data.
        """
        element_type = DataElementType(element_type)
        possible_elements = getattr(self.sdata, element_type)
        #
        if possible_elements:
            return list(possible_elements)
        #
        if self.element_type is not None and element_type in self.element_type:
            msg = f"No {element_type} elements found in the data."
            raise ValueError(msg)
        #
        return []

    def safe_lookup_element(
        self,
        element_type: DataElementType | str | None,
        element_id: str | None,
        sampleid: str | None,
    ) -> list[str]:
        """Lookup matching element keys using fallback label rules.

        Args:
            element_type: Element collection to search. ``None`` searches all
                active element collections.
            element_id: Optional explicit key, suffix, or label selector.
            sampleid: Optional sample scope used as a key prefix constraint.

        Returns:
            Matching concrete element keys. For shapes, points, and tables with
            no explicit selector, all keys are returned only when ``strict`` is
            ``False``.
        """
        if element_type is None:
            out = []
            for et in DataElementType:
                out.extend(self.safe_lookup_element(et, element_id, sampleid))
            return out
        #
        if (
            self.element_type is not None
            and element_type not in self.element_type
        ):
            return []
        #
        keys = self.valid_element_keys(element_type)
        fallback_label = self._DEFAULT_SAMPLE_LABELS[element_type]
        #
        if element_id is not None:
            return lookup_element(
                keys, element_id, sampleid=sampleid, exclusive_label=True
            )
        #
        if sampleid is not None:
            return lookup_element(keys, fallback_label, sampleid=sampleid)
        #
        if fallback_label is not None:
            return lookup_element(keys, fallback_label)
        #
        if not self.strict:
            return list(keys)
        #
        return []


class _ElementParser:
    """Parse concrete element keys from resolved selections to typed configs."""

    def __init__(
        self,
        sdata: SpatialData,
        request_set: ElementRequestSet,
        *,
        context: SpatialContext | None = None,
    ) -> None:
        self.sdata = sdata
        self.context = context or SpatialContext()
        self.request_set = request_set

    def merge_configs(
        self,
        sampleid: str | None,
        element_type: DataElementType,
        element: ElementRequest | None,
        sample: ElementRequest | None,
    ) -> QueryConfigNormalizer:
        """Merge configs with later scope precedence.

        Precedence is resolver base config, global element request config,
        sample-base config, then sample request config. Spatial context is
        applied only to non-table elements because table elements do not carry
        spatial selection state.
        """
        element_kwargs = element.kwargs if element else QueryConfigNormalizer()
        sample_configs = self.request_set.sample_base.get(
            sampleid, QueryConfigNormalizer()
        )
        sample_kwargs = sample.kwargs if sample else QueryConfigNormalizer()
        #
        context_kwargs = {
            "coordinate_system": self.context.coordinate_system,
            "bbox": self.context.bbox,
        }
        config = self.request_set.base_config.copy(
            context_kwargs,
            is_table_element=element_type == DataElementType.TABLES,
        )
        #
        return config.merge(element_kwargs, sample_configs, sample_kwargs)

    def _is_invalid_table(
        self,
        request: ElementRequest,
        element_type: DataElementType,
        element_data: object,
        config: QueryConfigNormalizer,
        *,
        has_query_fields: bool,
    ) -> bool:
        """Return whether a resolved table should be dropped.

        Direct table inputs are intentionally exempt from this filtering so
        user-provided in-memory tables are preserved even when lookup-derived
        table filters would otherwise exclude them.
        """
        if request.direct or element_type != DataElementType.TABLES:
            return False
        #
        if has_query_fields and not (config.column or config.groups):
            return True
        #
        dtype = config.base_config.get("dtype", None)
        return dtype is not None and get_sidus_keys(element_data)[0] != dtype

    def parse_resolved_requests(
        self,
        element_id: str,
        sampleid: str | None,
        request: ElementRequest,
        element: ElementRequest | None = None,
        sample: ElementRequest | None = None,
    ) -> BaseElement | None:
        """Parse resolved element requests to typed element configs.

        This is used to convert resolved element requests to typed configs that
        can be used for downstream processing and error messages. Table
        requests return ``None`` when query targets or dtype filters exclude the
        resolved table.
        """
        element_data = self.sdata[element_id]
        element_type = DataElementType.from_data(element_data)
        #
        config = self.merge_configs(sampleid, element_type, element, sample)
        #
        has_query_fields = config.column or config.groups
        flatten_kwargs = (
            {
                "element_id": element_id,
                "table": element_data,
            }
            if element_type == DataElementType.TABLES
            else {}
        )
        config.flatten(**flatten_kwargs)
        #
        if self._is_invalid_table(
            request,
            element_type,
            element_data,
            config,
            has_query_fields=has_query_fields,
        ):
            return None
        #
        config = config.to_dict()
        #
        return BaseElement.from_request(
            element_id, element_type, request, **config
        )


def _validate_table_name_consistency(
    target_kwargs: Mapping[str, QueryConfig],
) -> str | None:
    """Validate that all requested targets point to a single table name.

    Args:
        target_kwargs: Mapping of requested column/group names to normalized
            query configs.

    Returns:
        Resolved table name if provided by any target config, else ``None``.

    Raises:
        ValueError: If requested targets reference multiple table names.
    """
    table_names = sorted(
        {
            t.table_name
            for t in target_kwargs.values()
            if t.table_name is not None
        }
    )
    #
    if len(table_names) > 1:
        raise ValueError(
            f"All requested columns must resolve against the same table, "
            f"got multiple table names: {table_names} "
            f"for columns {list(target_kwargs.keys())}."
        )
    #
    return next(iter(table_names), None)
