"""Helper classes for selecting elements from SpatialData instances."""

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
    """Lookup concrete element keys from resolved selection configs."""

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
        element_type: DataElementType | list[DataElementType] | None,
        *,
        strict: bool = False,
    ):
        self.sdata = sdata
        self.element_type = DataElementType.normalize_to_list(element_type)
        self.strict = strict

    def valid_element_keys(self, element_type: DataElementType) -> list[str]:
        """Return available element keys for one ``SpatialData`` type."""
        possible_elements = getattr(self.sdata, element_type)
        #
        if possible_elements:
            return possible_elements
        #
        if self.element_type is not None and element_type in self.element_type:
            msg = f"No {element_type} elements found in the data."
            raise ValueError(msg)
        #
        return []

    def safe_lookup_element(
        self,
        element_type: DataElementType | None,
        element_id: str | None,
        sampleid: str | None,
    ) -> list[str]:
        """Lookup matching element keys using fallback label rules."""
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
    ):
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
        """Merge sample/element configs with later scope precedence."""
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
        element_data,
        config: QueryConfigNormalizer,
        *,
        has_query_fields: bool,
    ) -> bool:
        """Validate that a resolved table element is consistent with request."""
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
        can be used for downstream processing and error messages.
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
    target_kwargs: dict[str, QueryConfig],
) -> str | None:
    """Validate that all requested targets point to a single table name.

    Returns:
        Resolved table name if provided by any target config, else ``None``.

    Raises:
        ValueError: If requested targets reference multiple table names.
    """
    table_names = {
        t.table_name for t in target_kwargs.values() if t.table_name is not None
    }
    #
    if len(table_names) > 1:
        raise ValueError(
            f"All requested columns must resolve against the same table, "
            f"got multiple table names: {table_names} "
            f"for columns {list(target_kwargs.keys())}."
        )
    #
    return next(iter(table_names), None)
