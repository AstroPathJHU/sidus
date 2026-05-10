"""
Helpers for interacting with :class:`~spatialdata.SpatialData`.
"""

from collections import defaultdict
from typing import Union, Optional, Any, Mapping, TypeAlias

from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata import SpatialData
from spatialdata.models import (
    get_model,
    get_table_keys,
    TableModel,
    Image2DModel,
    ShapesModel,
    PointsModel,
    Labels2DModel,
    SpatialElement,
)
from xarray import DataArray, DataTree

from sidus.logging.exceptions import ElementLookupError
from sidus.logging.warnings import _suppress_spatialdata_warnings
from sidus.shared._docs import _docstring
from sidus.tools._utils import _as_list
from sidus.tools.sdata_utils._utils import (
    lookup_element,
    _validate_transform_attrs,
    _validate_coordinate_system_consistency,
    _get_table_value_keys,
)

ElementTypes: TypeAlias = Union[SpatialData, SpatialElement, AnnData]


@_docstring.interpd
class ElementHandler:
    """
    Handle selection of SpatialData elements by type, sampleid, and/or name.

    Args:
        data: A :class:`~spatialdata.SpatialData`, SpatialElement, or
            :class:`~anndata.AnnData` instance containing elements.
        %(element_sampleid)s
        %(element_images_id)s
        %(element_labels_id)s
        %(element_shapes_id)s
        %(element_points_id)s
        %(element_table_name)s
        %(element_column)s
        %(element_var_column)s
        %(element_coordinate_system)s
        element_type: The type of element to select (EX: "images", "shapes",
            "tables"). If None, it will select all elements of the specified
            sampleid.
        fallback_all: If True, when sampleid and element id are ommitted all
            elements of the specified type are used.
    """

    _MODEL_TO_ELEMENT_TYPE = {
        Image2DModel: "images",
        Labels2DModel: "labels",
        ShapesModel: "shapes",
        PointsModel: "points",
        TableModel: "tables",
    }

    _DEFAULT_SAMPLE_LABELS = {
        "images": "image",
        "labels": "labels",
        "shapes": None,
        "points": None,
        "tables": None,
    }

    def __init__(
        self,
        data: Optional[ElementTypes] = None,
        sampleid: Optional[Union[str, int]] = None,
        images_element_id: Optional[
            Union[str, list[str], DataArray, DataTree]
        ] = None,
        labels_element_id: Optional[
            Union[str, list[str], DataArray, DataTree]
        ] = None,
        shapes_element_id: Optional[Union[str, list[str], GeoDataFrame]] = None,
        points_element_id: Optional[Union[str, list[str], Any]] = None,
        table_name: Optional[Union[str, list[str], AnnData]] = None,
        column: Optional[Union[str, list[str]]] = None,
        var_column: Optional[Union[str, list[str]]] = None,
        coordinate_system: Optional[Union[str, bool]] = None,
        element_type: Optional[str] = None,
        fallback_all: bool = False,
    ):
        self.element_type = element_type
        self.sampleid = str(sampleid) if sampleid is not None else None
        self.input_coordinate_system = coordinate_system
        self._fallback_all = fallback_all
        #
        self.sdata, element_ids = self._parse_input_data(
            data,
            images_element_id,
            labels_element_id,
            shapes_element_id,
            points_element_id,
            table_name,
        )
        # these should be shallow copies (no mem dup)
        self.selected_elements = {}
        for element in list(self._MODEL_TO_ELEMENT_TYPE.values()):
            self.selected_elements[element] = self.parse_elements(
                element,
                element_ids[element],
                column=column,
                var_column=var_column,
            )
        # we may create invalid table selections
        # with _suppress_spatialdata_warnings():
        #    self.edata = SpatialData(**elements)
        #
        self.validate_coordinate_system_consistency()

    @property
    def elements(self):
        """
        Get of (element_key, element) tuples for selected elements.
        """
        if self.element_type is None:
            return [
                x for sub in list(self.selected_elements.values()) for x in sub
            ]
        return self.selected_elements[self.element_type]

    def _parse_input_data(
        self,
        data,
        images_element_id,
        labels_element_id,
        shapes_element_id,
        points_element_id,
        table_name,
    ):
        """
        Parse the input data to get the elements of the specified type.

        This is used to handle the case where the input data is not a
        SpatialData instance, but the elements are provided directly.
        """
        #
        element_ids = {}
        #
        for element, v in zip(
            list(self._MODEL_TO_ELEMENT_TYPE.values()),
            [
                images_element_id,
                labels_element_id,
                shapes_element_id,
                points_element_id,
                table_name,
            ],
        ):
            element_ids[element] = v
        #
        if (
            isinstance(data, SpatialData)
            and self.input_coordinate_system is not None
            and self.input_coordinate_system is not False
        ):
            with _suppress_spatialdata_warnings():
                data = data.filter_by_coordinate_system(
                    self.input_coordinate_system, filter_tables=False
                )
        #
        if data is None:
            data = SpatialData()
        if isinstance(data, SpatialData):
            return data, element_ids
        #
        _validate_transform_attrs(data, self.input_coordinate_system)
        model = get_model(data)
        #
        for model_type, element_type in self._MODEL_TO_ELEMENT_TYPE.items():
            if model == model_type:
                element_ids[element_type] = [data]
                return SpatialData(), element_ids
        #
        supported_elements = ", ".join(
            list(self._MODEL_TO_ELEMENT_TYPE.values())
        )
        raise TypeError(
            "sdata must be an instance of spatialdata.SpatialData"
            " or a compatible SpatialData element. Supported element types "
            f"are: {supported_elements}. Got {type(data)}."
        )

    def _valid_element_keys(self, element_type, requested_ids):
        """
        Validate that the lookup is valid for the given element.
        """
        possible_elements = list(getattr(self.sdata, element_type).keys())
        #
        if not possible_elements:
            if requested_ids is not None:
                return requested_ids
            return []
        return possible_elements

    def _safe_lookup_element(self, keys, element_id, fallback_label=None):
        """
        Safely lookup an element id in the given keys.
        """
        if element_id is not None:
            return lookup_element(
                keys,
                element_id,
                sampleid=self.sampleid,
                exclusive_label=True,
                expected=1,
            )
        if self.sampleid is not None:
            return lookup_element(keys, fallback_label, sampleid=self.sampleid)
        if fallback_label is not None:
            return lookup_element(keys, fallback_label)
        if self._fallback_all:
            return list(keys)
        return []

    def _is_direct_element(self, element_type: str, value: Any) -> bool:
        """
        Check if a value is already a direct SpatialData element object.
        """
        if value is None or isinstance(value, str):
            return False
        if element_type == "tables":
            return isinstance(value, AnnData)
        if element_type == "shapes":
            return isinstance(value, GeoDataFrame)
        if element_type in {"images", "labels"}:
            return isinstance(value, (DataArray, DataTree))
        if element_type == "points":
            _validate_transform_attrs(value, self.input_coordinate_system)
            return get_model(value) == PointsModel
        raise ValueError(f"Unsupported element type: {element_type}")

    def parse_elements(
        self,
        element_type: str,
        requested_ids: list,
        column: Optional[Union[str, list[str]]] = None,
        var_column: Optional[Union[str, list[str]]] = None,
    ) -> dict:
        """
        Generic parser for one element group.
        """
        elements = []

        if self.element_type not in [element_type, None]:
            return elements

        valid_keys = self._valid_element_keys(element_type, requested_ids)
        #
        if self.element_type == element_type and len(valid_keys) == 0:
            raise ElementLookupError(
                element_type,
                requested_ids,
                self.sampleid,
                self.input_coordinate_system,
                column,
                var_column,
            )
        #
        requested_ids = _as_list(requested_ids, allow_none=True)
        #
        for i, item in enumerate(requested_ids):
            if self._is_direct_element(element_type, item):
                if element_type != "tables":
                    _validate_transform_attrs(
                        item, self.input_coordinate_system
                    )
                self.sdata[f"{element_type}_{i}"] = item
                elements.append(f"{element_type}_{i}")
                continue
            matched_keys = self._safe_lookup_element(
                valid_keys, item, self._DEFAULT_SAMPLE_LABELS[element_type]
            )
            #
            for key in matched_keys:
                obj = self.sdata[key]

                if element_type == "tables" and (
                    column is not None or var_column is not None
                ):
                    if not _get_table_value_keys(
                        obj, column, var_column, required=False
                    ):
                        continue

                elements.append(key)

        if self.element_type == element_type and len(elements) == 0:
            raise ElementLookupError(
                element_type,
                requested_ids,
                self.sampleid,
                self.input_coordinate_system,
                column,
                var_column,
            )

        return elements

    def validate_coordinate_system_consistency(
        self, coordinate_system: Optional[Union[str, bool]] = None
    ):
        """
        Validate that the coordinate system is consistent across the selected
        elements.
        """
        coordinate_system = (
            coordinate_system
            if coordinate_system is not None
            else self.input_coordinate_system
        )
        #
        elements = [
            e for e in self.elements if get_model(self.sdata[e]) != TableModel
        ]
        #
        if coordinate_system is False or len(elements) == 0:
            cs = None
        else:
            cs = _validate_coordinate_system_consistency(
                self.sdata,
                elements=elements,
                coordinate_system=coordinate_system,
            )
        self.coordinate_system = cs[0] if isinstance(cs, list) else cs


@_docstring.interpd
class AnnotatedElementHandler(ElementHandler):
    """
    Handle element selection for elements annotated by a table to align both.

    Args:
        data: A SpatialData, SpatialElement, or AnnData instance containing
            elements.
        %(element_sampleid)s
        %(element_shapes_id)s
        %(element_points_id)s
        %(element_coordinate_system)s
        %(annotated_element_column)s
        %(element_groups)s
        element_type: The type of element to select (either "shapes" or
            "points").
        %(set_table_annotation_target)s
    """

    def __init__(
        self,
        data: Union[SpatialData, GeoDataFrame, Any],
        sampleid: Optional[Union[str, int]] = None,
        shapes_element_id: Optional[Union[str, list[str], GeoDataFrame]] = None,
        points_element_id: Optional[Union[str, list[str], Any]] = None,
        coordinate_system: Optional[Union[str, bool]] = None,
        column: Union[str, list, Mapping[str, Any], None] = None,
        groups: Union[Mapping[str, Any], list[Mapping[str, Any]], None] = None,
        element_type: str = "shapes",
        set_table_annotation_target: bool = False,
    ):
        self._set_table_annotation_target = set_table_annotation_target

        super().__init__(
            data=data,
            element_type=element_type,
            sampleid=sampleid,
            shapes_element_id=shapes_element_id,
            points_element_id=points_element_id,
            coordinate_system=coordinate_system,
        )
        #
        self.element_filters = defaultdict(dict)
        for element_key in self.elements:
            element = self.sdata[element_key]
            self.element_filters[element_key] = {
                "column": {element.index.names[0]: {}},
                "groups": {},
            }

        self._parse_filter_input(column, groups)

    def _normalize_single_spec_mapping(
        self,
        value: Mapping[str, Any],
        name: str,
    ) -> dict[str, dict[str, Any]]:
        """
        Normalize one mapping into {column_name: kwargs_dict}.
        """
        out = {}
        for k, v in value.items():
            if isinstance(v, (str, list, tuple, int)):
                v = {"vals": v}
            elif v is None:
                v = {}
            elif not isinstance(v, Mapping):
                raise ValueError(
                    f"`{name}` mapping values must be mappings, strings, "
                    "int, lists, tuples, or None; got "
                    f"{type(v).__name__} for key {k!r}."
                )
            else:
                v = dict(v)

            out[k] = v
        return out

    def _normalize_target_specs(
        self,
        value: Union[str, list, Mapping[str, Any], None],
        name: str,
    ) -> list[dict[str, dict[str, Any]]]:
        """
        Normalize input into a list of {column_name: kwargs_dict}.
        """
        if value is None:
            return []

        if isinstance(value, str):
            return [{value: {}}]

        if isinstance(value, Mapping):
            return [self._normalize_single_spec_mapping(value, name)]

        if isinstance(value, (list, tuple)):
            normalized = []
            for item in value:
                if isinstance(item, str):
                    normalized.append({item: {}})
                elif isinstance(item, Mapping):
                    normalized.append(
                        self._normalize_single_spec_mapping(item, name)
                    )
                else:
                    raise ValueError(
                        f"`{name}` entries must be strings or mappings, "
                        f"got {type(item).__name__}."
                    )
            return normalized

        raise ValueError(
            f"`{name}` input must be a string, mapping, list, tuple, or None; "
            f"got {type(value).__name__}."
        )

    def _validate_table_name_consistency(
        self,
        target_columns: list[str],
        target_kwargs: dict[str, dict[str, Any]],
    ) -> tuple[Optional[str], list[Optional[str]]]:
        """
        Validate table-name consistency across requested columns.
        """
        table_names = {
            kwargs.get("table_name")
            for kwargs in target_kwargs.values()
            if kwargs.get("table_name") is not None
        }

        if len(table_names) > 1:
            raise ValueError(
                f"All requested columns must resolve against the same table, "
                f"got multiple table names: {sorted(table_names)} "
                f"for columns {target_columns}."
            )
        return next(iter(table_names), None)

    def _validate_table_search_args(
        self,
        target_columns: list[str],
        target_kwargs: dict[str, dict[str, Any]],
    ) -> tuple[Optional[str], list[Optional[str]]]:
        """
        Validate table-related args across requested columns.
        """
        table_name = self._validate_table_name_consistency(
            target_columns, target_kwargs
        )
        var_column = [
            target_kwargs[col].get("var_column") for col in target_columns
        ]
        return table_name, var_column

    def _get_candidate_annotation_targets(
        self, tables_elements: dict[str, AnnData]
    ) -> tuple[list, list]:
        """
        Get candidate annotation targets from tables based on region-key and
        instance-key matches.
        """
        region_keys = []
        instance_keys = []

        for c_table_name in tables_elements:
            table = self.sdata[c_table_name]
            regions, region_key, instance_key = get_table_keys(table)

            instance_matches = []
            for e_key in self.elements:
                element = self.sdata[e_key]
                if (
                    instance_key in element.columns
                    or instance_key in element.index.names
                ):
                    instance_matches.append(e_key)

            if len(instance_matches) == 0:
                continue

            element_matches = [
                e_key for e_key in instance_matches if e_key in regions
            ]

            if len(element_matches) == 1:
                region_keys.append(
                    (c_table_name, element_matches[0], region_key, instance_key)
                )
                continue

            if len(element_matches) > 1:
                raise ValueError(
                    f"Table {c_table_name!r} maps to multiple selected "
                    f"elements via regions: {element_matches}."
                )

            if len(instance_matches) == 1:
                instance_keys.append(
                    (
                        c_table_name,
                        instance_matches[0],
                        region_key,
                        instance_key,
                    )
                )
        return region_keys, instance_keys

    def _set_annotation_target(
        self,
        table_name: str,
        element_key: str,
        region_key: Optional[str],
        instance_key: Optional[str],
    ):
        if self._set_table_annotation_target:
            table = self.sdata[table_name]
            regions, _, _ = get_table_keys(table)
            if element_key not in regions:
                self.sdata.set_table_annotates_spatialelement(
                    table_name,
                    element_key,
                    region_key=region_key,
                    instance_key=instance_key,
                )

    def _get_annotation_target_from_tables(
        self,
        target_columns: list[str],
        target_kwargs: dict[str, dict[str, Any]],
    ) -> tuple[str, str]:
        """
        Resolve the table and shape target for table-derived filter columns.

        Resolution priority:
            1. Prefer explicit region key matches in tables
            2. Fall back to instance-key matches only if no explicit region key
               matches are found for any candidate tables.
        """
        table_name, var_column = self._validate_table_search_args(
            target_columns, target_kwargs
        )

        tables_elements = ElementHandler(
            data=self.sdata,
            element_type="tables",
            sampleid=self.sampleid,
            table_name=table_name,
            column=target_columns,
            var_column=var_column,
            fallback_all=True,
        ).selected_elements["tables"]

        region_keys, instance_keys = self._get_candidate_annotation_targets(
            tables_elements
        )

        candidates = region_keys if len(region_keys) > 0 else instance_keys

        if len(candidates) == 0:
            raise ValueError(
                f"Could not resolve a unique table/shape target for sampleid "
                f"{self.sampleid}, table_name={table_name}, "
                f"columns={target_columns}, var_column={var_column}. "
                f"No valid region-key or instance-key matches were found."
            )

        if len(candidates) > 1:
            match_type = (
                "region-key" if len(region_keys) > 0 else "instance-key"
            )
            raise ValueError(
                f"Multiple {match_type} matches found for sampleid "
                f"{self.sampleid}, table_name={table_name}, "
                f"columns={target_columns}, var_column={var_column}. "
                f"Matches: {[(c[0], c[1]) for c in candidates]}."
            )
        #
        out_table_name, element_key, region_key, instance_key = candidates[0]
        self._set_annotation_target(
            out_table_name, element_key, region_key, instance_key
        )
        return out_table_name, element_key

    def _resolve_direct_element_matches(self, keys: list[str]) -> list[str]:
        """
        Find all selected elements that directly contain the requested keys.
        """
        matched = []
        key_set = set(keys)
        for element_key in self.elements:
            element = self.sdata[element_key]
            element_columns = set(element.columns)
            element_idx_names = {
                x for x in element.index.names if x is not None
            }
            if key_set.issubset(element_columns | element_idx_names):
                matched.append(element_key)
        return matched

    def _assign_filter_target(
        self,
        val_name: str,
        spec: dict[str, dict[str, Any]],
    ):
        """
        Assign one normalized filter spec to one or more targets.
        """
        keys = list(spec.keys())
        direct_matches = self._resolve_direct_element_matches(keys)
        if direct_matches:
            for element_key in direct_matches:
                self.element_filters[element_key][val_name] = spec
            return

        table_name, annotation_target = self._get_annotation_target_from_tables(
            keys, spec
        )
        spec = {k: {**v, "table_name": table_name} for k, v in spec.items()}
        self.element_filters[annotation_target][val_name] = spec

    def _parse_filter_input(self, column, groups):
        """
        Normalize and assign filter specifications.
        """
        column_specs = self._normalize_target_specs(column, "column")
        group_specs = self._normalize_target_specs(groups, "groups")

        for spec in column_specs:
            self._assign_filter_target("column", spec)

        for spec in group_specs:
            self._assign_filter_target("groups", spec)
