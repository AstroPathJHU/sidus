"""Helper classes for selecting elements from SpatialData instances."""

from collections import defaultdict
from typing import Any, ClassVar

from spatialdata import SpatialData

from sidus.shared.utils._tables import get_sidus_keys
from sidus.shared.utils._utils import _merge_dicts
from sidus.shared.utils.sdata_utils import lookup_element
from sidus.tools.elements._elements import (
    ALL_ELEMENT_TYPES,
    ELEMENT_CONFIG_CLASSES,
    ELEMENT_CONFIG_FIELDS,
    BaseElement,
    DataElementType,
    ElementRequest,
    SpatialContext,
)
from sidus.tools.elements._input_parsers import _data_to_element_type
from sidus.tools.elements._target_config import (
    TargetConfig,
    TargetConfigNormalizer,
)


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
        element_type: DataElementType | None,
        *,
        strict: bool = False,
    ):
        self.sdata = sdata
        self.element_type = element_type
        self.strict = strict

    def valid_element_keys(self, element_type: DataElementType) -> list[str]:
        """Return available element keys for one ``SpatialData`` type."""
        possible_elements = getattr(self.sdata, element_type)
        if possible_elements:
            return possible_elements
        if self.element_type == element_type:
            if isinstance(element_type, DataElementType):
                element_type = element_type.value
            raise ValueError(f"No {element_type} elements found in the data.")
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
            for et in ALL_ELEMENT_TYPES:
                out.extend(self.safe_lookup_element(et, element_id, sampleid))
            return out
        #
        if self.element_type is not None and element_type != self.element_type:
            return []
        #
        keys = self.valid_element_keys(element_type)
        fallback_label = self._DEFAULT_SAMPLE_LABELS[element_type]

        if element_id is not None:
            return lookup_element(
                keys, element_id, sampleid=sampleid, exclusive_label=True
            )
        if sampleid is not None:
            return lookup_element(keys, fallback_label, sampleid=sampleid)
        if fallback_label is not None:
            return lookup_element(keys, fallback_label)
        if not self.strict:
            return list(keys)
        return []


class _ElementParser:
    """Parse concrete element keys from resolved selections to typed configs."""

    def __init__(
        self,
        sdata: SpatialData,
        context: SpatialContext | None = None,
        base_config: dict[str, Any] | None = None,
        samples_config: dict[str, Any] | None = None,
    ):
        self.sdata = sdata
        self.context = context or SpatialContext()
        #
        self._target_normalizer = TargetConfigNormalizer()
        base_config = dict(base_config or {})
        #
        column = base_config.pop("column", None)
        groups = base_config.pop("groups", None)
        #
        self._in_annotation = self._target_normalizer.annotation(
            column=column, groups=groups
        )
        #
        self._element_kwargs = defaultdict(dict)
        for element_type, fields in ELEMENT_CONFIG_FIELDS.items():
            for field in fields:
                self._element_kwargs[element_type][field] = base_config.pop(
                    field, None
                )
        #
        self._in_base_config = base_config
        self._samples_config = dict(samples_config or {})

    def _base_config(self, element_type: DataElementType) -> dict[str, Any]:
        """Return the base config for an element type."""
        if element_type == DataElementType.TABLES:
            return {
                **self._in_base_config,
                **self._in_annotation,
                **self._element_kwargs[element_type],
            }
        #
        return {
            **self._in_base_config,
            **self._element_kwargs[element_type],
            "coordinate_system": self.context.coordinate_system,
            "bbox": self.context.bbox,
        }

    def _annotation(self, element_type: DataElementType) -> dict[str, Any]:
        """Return the annotation config for an element type."""
        if element_type == DataElementType.TABLES:
            return self._in_annotation
        return {}

    def merge_configs(
        self,
        sampleid: str | None,
        element_type: DataElementType,
        element_request: ElementRequest | None,
        sample_request: ElementRequest | None,
    ) -> dict[str, Any]:
        """Merge sample/element configs with later scope precedence."""
        element_kwargs = element_request.kwargs if element_request else None
        sample_configs = self._samples_config.get(sampleid, {})
        sample_kwargs = sample_request.kwargs if sample_request else None

        configs = [
            self._base_config(element_type),
            element_kwargs,
            sample_configs,
            sample_kwargs,
        ]
        return _merge_dicts(*configs)

    def parse_resolved_requests(
        self,
        element_id: str,
        sampleid: str | None,
        request: ElementRequest,
        element_request: ElementRequest | None = None,
        sample_request: ElementRequest | None = None,
    ) -> BaseElement | None:
        """Parse resolved element requests to typed element configs.

        This is used to convert resolved element requests to typed configs that
        can be used for downstream processing and error messages.
        """
        element = self.sdata[element_id]
        element_type = _data_to_element_type(element)
        #
        config = self.merge_configs(
            sampleid, element_type, element_request, sample_request
        )
        #
        if not request.direct and element_type == DataElementType.TABLES:
            #
            if config.get("column", {}) or config.get("groups", {}):
                config = self._target_normalizer.get_table_target_fields(
                    element_id, element, config
                )
                if not (config.get("column", {}) or config.get("groups", {})):
                    return None
            dtype = config.get("dtype", None)
            if dtype is not None and get_sidus_keys(element)[0] != dtype:
                return None
        #
        return self.to_typed_element(
            element_id, element_type, request, **config
        )

    def to_typed_element(
        self,
        element_id: str,
        element_type: DataElementType,
        request: ElementRequest,
        **kwargs,
    ) -> BaseElement:
        """Convert resolved element requests to typed element."""
        element_cls: BaseElement = ELEMENT_CONFIG_CLASSES.get(element_type)
        if element_cls is None:
            if isinstance(element_type, DataElementType):
                element_type = element_type.value
            raise ValueError(f"Unsupported element type: {element_type!r}.")

        return element_cls.from_request(
            element_id, element_type, request, **kwargs
        )


def _validate_table_name_consistency(
    target_kwargs: dict[str, TargetConfig],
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

    if len(table_names) > 1:
        raise ValueError(
            f"All requested columns must resolve against the same table, "
            f"got multiple table names: {table_names} "
            f"for columns {list(target_kwargs.keys())}."
        )
    return next(iter(table_names), None)
