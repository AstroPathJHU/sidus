"""tests for tools.elements._resolver."""

import numpy as np
import pytest
from anndata import AnnData
from spatialdata import SpatialData
from spatialdata.transformations import Identity, set_transformation

from sidus import io
from sidus.tools.elements._elements import (
    BaseElement,
    DataElementType,
    ImagesElement,
    PointsElement,
    ShapesElement,
    SpatialContext,
    TablesElement,
    element_request,
)
from sidus.tools.elements._input_parsers import build_element_requests
from sidus.tools.elements._query_config import (
    QueryConfigSet,
)
from sidus.tools.elements._resolver import (
    ElementResolver,
    _elements_from_requests,
    resolve_elements,
)
from tests._helpers_tests import (
    _test_polygons,
    create_astropath_sample,
    parametrize_with_names,
)

# pylint: disable=protected-access
# pylint: disable=no-value-for-parameter


class TestElementResolverDirectElementInput:
    """Tests for `ElementResolver`."""

    @staticmethod
    def _get_direct_element_data(element_type, mock_image):
        """Return a direct element for resolver input tests."""
        if element_type == "images":
            return mock_image
        if element_type == "shapes":
            return _test_polygons()
        if element_type == "tables":
            return AnnData(np.zeros((3, 1)))
        msg = f"Unknown element type: {element_type}"
        raise ValueError(msg)

    @pytest.mark.parametrize(
        ("requested", "element", "config_cls"),
        [
            pytest.param(None, "images", ImagesElement),
            pytest.param("images", "images", ImagesElement),
            pytest.param(None, "shapes", ShapesElement),
            pytest.param("shapes", "shapes", ShapesElement),
            pytest.param(None, "tables", TablesElement),
            pytest.param("tables", "tables", TablesElement),
        ],
    )
    def test_direct_non_points_elements(
        self, mock_image, requested, element, config_cls
    ):
        """Direct image, shapes, and table inputs resolve by type."""
        data = self._get_direct_element_data(element, mock_image)
        expected = f"input_0_{element}"
        es = ElementResolver.from_inputs(data=data, element_type=requested)
        elements = getattr(es.sdata, element)
        assert list(elements.keys()) == [expected]
        assert elements[expected] is data
        elements, _ = es.resolve()
        assert len(elements) == 1
        assert elements[0] == config_cls(
            name=f"0_{element}", element_id=expected, sampleid="input"
        )

    @parametrize_with_names("element_type", (None, "points"))
    def test_direct_points(self, tmp_path, element_type):
        """`data` can be a points element backed by dask.dataframe."""
        sample_path = create_astropath_sample(
            tmp_path, "1", cells=True, dbload=True, mergeconfig=True
        )
        sdata = io.load_astropath(
            1, sample_path, cells_table=True, cells_boundaries=False
        )

        points = sdata["sampleid_1_cells_positions"]
        es = ElementResolver.from_inputs(data=points, element_type=element_type)
        assert list(es.sdata.points.keys()) == ["input_0_points"]
        assert es.sdata.points["input_0_points"] is points
        elements, _ = es.resolve()
        assert elements[0] == PointsElement(
            name="0_points",
            element_id="input_0_points",
            sampleid="input",
        )


class TestElementResolverTables:
    """Tests for `ElementResolver`."""

    @parametrize_with_names("element_type", ["tables", None])
    @parametrize_with_names("sampleid", [None, "test", "nonexistent"])
    @parametrize_with_names("table_name", [None, "test_rna"])
    @parametrize_with_names("column", [None, "total_counts"])
    def test_tables_resolve(
        self, mock_sdata_image, element_type, sampleid, table_name, column
    ):
        """Table selections resolve for typed and untyped element requests."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=element_type,
            sampleid=sampleid,
            tables=table_name,
            column=column,
            strict=False,
        )
        elements, _ = es.resolve()
        elements = [t for t in elements if t.element_type == "tables"]

        if table_name is None:
            if sampleid is None:
                assert len(elements) == 2
            elif sampleid == "nonexistent":
                assert len(elements) == 0
            return
        assert len(elements) == 1
        expected = TablesElement(
            name=None,
            element_id="test_rna",
            sampleid=sampleid,
            column=("total_counts" if column == "total_counts" else {}),
        )
        assert elements[0] == expected

    @parametrize_with_names("sampleid", [None, "test", "nonexistent"])
    @parametrize_with_names("element_type", ["tables", None])
    def test_invalid_input_table_name_raises_error(
        self, mock_sdata_image, sampleid, element_type
    ):
        """Unknown table names raise for typed and untyped requests."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=element_type,
            sampleid=sampleid,
            tables="nonexistent",
            column="total_counts",
        )
        with pytest.raises(
            ValueError,
            match=r"Could not find any matching elements for.*",
        ):
            _ = es.resolve()

    def test_invalid_input_column_raises_error(self, mock_sdata_image):
        """Unknown table columns raise when a table was selected."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="tables",
            sampleid="test",
            tables="test_rna",
            column="nonexistent_column",
        )
        with pytest.raises(
            ValueError,
            match=r"Could not find any matching elements for.*",
        ):
            _ = es.resolve()


class TestElementResolverImages:
    """Tests for `ElementResolver`."""

    @pytest.mark.parametrize(
        ("sampleid", "images_element_id", "expected_ids", "should_raise"),
        [
            pytest.param(
                None, None, {"test_hires_image", "test_lowres_image"}, False
            ),
            pytest.param(
                "test", None, {"test_hires_image", "test_lowres_image"}, False
            ),
            pytest.param("nonexistent", None, set(), True),
            pytest.param(None, "test_hires_image", {"test_hires_image"}, False),
            pytest.param(
                "test", "test_hires_image", {"test_hires_image"}, False
            ),
            pytest.param(
                "nonexistent", "test_hires_image", {"test_hires_image"}, False
            ),
            pytest.param(None, "hires_image", {"test_hires_image"}, False),
            pytest.param("test", "hires_image", {"test_hires_image"}, False),
            pytest.param("nonexistent", "hires_image", set(), True),
            pytest.param(None, "nonexistent", set(), True),
            pytest.param("test", "nonexistent", set(), True),
            pytest.param("nonexistent", "nonexistent", set(), True),
        ],
    )
    def test_images(
        self,
        mock_sdata_image,
        sampleid,
        images_element_id,
        expected_ids,
        should_raise,
    ):
        """Image selections resolve explicit ids, suffixes, and samples."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="images",
            sampleid=sampleid,
            images=images_element_id,
        )

        if should_raise:
            with pytest.raises(
                ValueError,
                match=r"Could not find any matching elements for.*",
            ):
                _ = es.resolve()
            return

        elements, _ = es.resolve()
        elements = [e for e in elements if e.element_type == "images"]
        assert {e.element_id for e in elements} == expected_ids

    def test_sampleid_mapping_multiple_samples(self, mock_sdata_image):
        """Sampleid may be a mapping of sample keys -> sample configs."""
        mock_sdata_image["test2_image"] = mock_sdata_image[
            "test_hires_image"
        ].copy()
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="images",
            sampleid={
                "test": {"elements": "hires_image"},
                "test2": None,
            },
        )
        elements, _ = es.resolve()

        assert {e.sampleid for e in elements} == {"test", "test2"}
        assert {e.element_id for e in elements} == {
            "test2_image",
            "test_hires_image",
        }

    def test_sampleid_mapping_nested_element_ids(self, mock_sdata_image):
        """Sample configs may include nested element id selections."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="images",
            sampleid={"test": {"elements": "hires_image"}},
        )
        elements, _ = es.resolve()
        assert len(elements) == 1
        assert {elements[0].sampleid} == {"test"}
        assert {elements[0].element_id} == {"test_hires_image"}

    def test_element_id_mapping_selects_expected(self, mock_sdata_image):
        """Element-id args may be mappings of id -> element config."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="images",
            sampleid="test",
            images={"hires_image": None},
        )
        elements, _ = es.resolve()
        assert len(elements) == 1
        assert {elements[0].element_id} == {"test_hires_image"}


class TestElementResolverShapes:
    """Tests for `ElementResolver`."""

    def test_shapes(self, mock_sdata_image):
        """Providing a list of shape ids returns a mapping of those keys."""
        mock_sdata_image["other_shapes"] = mock_sdata_image[
            "test_shapes"
        ].copy()
        keys_to_request = ["test_shapes", "other_shapes"]
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            shapes=keys_to_request,
            element_type="shapes",
        )
        elements, _ = es.resolve()
        assert {e.element_id for e in elements} == set(keys_to_request)
        for k in elements:
            assert es.sdata[k.element_id] is mock_sdata_image[k.element_id]
        # cannot resolve if all elements do not have the coordinate system
        set_transformation(
            mock_sdata_image["other_shapes"],
            transformation=Identity(),
            to_coordinate_system="test",
        )
        #
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            shapes=keys_to_request,
            element_type="shapes",
            coordinate_system="test",
        )
        #
        with pytest.raises(
            ValueError,
            match=r"Could not find any matching elements for.*",
        ):
            _ = es.resolve()


class TestElementResolverElementConfigMerging:
    """Tests for merging of element configs from different sources."""

    def test_element_id_mapping_preserves_element_config(
        self, mock_sdata_image
    ):
        """Per-element configs from mappings are merged into final configs."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="shapes",
            sampleid="test",
            shapes={"shapes": {"foo": "bar"}},
        )
        elements, _ = es.resolve()
        assert len(elements) == 1
        assert {elements[0].element_id} == {"test_shapes"}
        assert elements[0].kwargs["foo"] == "bar"

    @pytest.mark.parametrize(
        "sampleid_config",
        [
            pytest.param(
                {"test": {"elements": "test_shapes", "column": "total_counts"}},
            ),
            pytest.param(
                {
                    "test": {
                        "elements": ["test_shapes"],
                        "column": "total_counts",
                    }
                }
            ),
            pytest.param(
                {
                    "test": {
                        "elements": {"test_shapes": {"column": "total_counts"}},
                    }
                }
            ),
        ],
    )
    def test_sampleid_mapping_nested_samples_column(
        self, mock_sdata_image, sampleid_config
    ):
        """Nested sample element configs propagate column selections."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="shapes",
            sampleid=sampleid_config,
        )
        elements, _ = es.resolve()

        assert {e.sampleid for e in elements} == {"test"}
        assert {e.element_id for e in elements} == {"test_shapes"}
        assert elements[0].column == QueryConfigSet.parse(
            {"total_counts": {"table_name": "test_rna"}}
        )

    def test_global_element_selector_replicates_across_samples(
        self, mock_sdata_image
    ):
        """Global element selectors are resolved for each sample."""
        mock_sdata_image["test2_shapes"] = mock_sdata_image[
            "test_shapes"
        ].copy()

        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="shapes",
            sampleid=["test", "test2"],
            shapes_element_id="shapes",
        )
        elements, _ = es.resolve()

        assert {(e.sampleid, e.element_id) for e in elements} == {
            ("test", "test_shapes"),
            ("test2", "test2_shapes"),
        }

    def test_sample_default_merges_with_named_global_request(self, mock_sdata):
        """A sample default request should not duplicate named requests."""
        es = ElementResolver.from_inputs(
            data=mock_sdata,
            element_type="shapes",
            sampleid="test",
            shapes={"shapes": {"bar": "element", "foo": "element"}},
        )
        elements, _ = es.resolve()

        assert len(elements) == 1
        assert elements[0].element_id == "test_shapes"
        assert elements[0].kwargs["foo"] == "element"
        assert elements[0].kwargs["bar"] == "element"

    def test_sample_kwargs_override_element_kwargs(self, mock_sdata):
        """Sample-level kwargs have precedence over element kwargs."""
        es = ElementResolver.from_inputs(
            data=mock_sdata,
            element_type="shapes",
            sampleid={"test": {"foo": "sample", "baz": "sample"}},
            shapes={
                "shapes": {
                    "foo": "element",
                    "bar": "element",
                    "baz": "element",
                }
            },
        )
        elements, _ = es.resolve()

        assert len(elements) == 1
        assert elements[0].kwargs["foo"] == "sample"
        assert elements[0].kwargs["bar"] == "element"
        assert elements[0].kwargs["baz"] == "sample"

    def test_sample_element_kwargs_have_highest_precedence(self, mock_sdata):
        """Sample-element kwargs override sample and element kwargs."""
        es = ElementResolver.from_inputs(
            data=mock_sdata,
            element_type="shapes",
            sampleid={
                "test": {
                    "foo": "sample",
                    "elements": {
                        "shapes": {"foo": "sample_element"},
                    },
                },
            },
            shapes={"shapes": {"foo": "element"}},
        )
        elements, _ = es.resolve()

        assert len(elements) == 1
        assert elements[0].kwargs["foo"] == "sample_element"

    def test_sample_element_without_global_element_resolves(self, mock_sdata):
        """Sample-element requests do not require global element requests."""
        es = ElementResolver.from_inputs(
            data=mock_sdata,
            element_type="shapes",
            sampleid={
                "test": {
                    "elements": {"shapes": {"bar": "sample_element"}},
                },
            },
        )
        elements, _ = es.resolve()

        assert len(elements) == 1
        assert elements[0].element_id == "test_shapes"
        assert elements[0].kwargs["bar"] == "sample_element"

    def test_sample_element_id_overrides_global_element_id(self, mock_sdata):
        """Sample-element element_id overrides global element_id by name."""
        mock_sdata["test_nuclei"] = mock_sdata["test_shapes"].copy()

        es = ElementResolver.from_inputs(
            data=mock_sdata,
            element_type="shapes",
            sampleid={
                "test": {
                    "elements": {
                        "cells": {"element_id": "nuclei", "bar": "sample"}
                    },
                },
            },
            shapes={"cells": {"element_id": "shapes", "bar": "element"}},
        )
        elements, _ = es.resolve()

        assert len(elements) == 1
        assert elements[0].name == "cells"
        assert elements[0].element_id == "test_nuclei"
        assert elements[0].kwargs["bar"] == "sample"

    def test_same_element_different_names_preserves_aliases(self, mock_sdata):
        """Different logical names for one element remain separate configs."""
        es = ElementResolver.from_inputs(
            data=mock_sdata,
            element_type="shapes",
            sampleid="test",
            shapes={
                "alias_a": {"element_id": "shapes", "bar": "a"},
                "alias_b": {"element_id": "shapes", "baz": "b"},
            },
        )
        elements, _ = es.resolve()
        resolved = [
            [e.name, e.element_id, e.kwargs.get("bar") or e.kwargs.get("baz")]
            for e in elements
        ]
        expected = [
            ["alias_a", "test_shapes", "a"],
            ["alias_b", "test_shapes", "b"],
        ]
        assert resolved == expected

    def test_same_name_and_element_does_not_duplicate(self, mock_sdata):
        """Same named sample/element request resolves to one final config."""
        es = ElementResolver.from_inputs(
            data=mock_sdata,
            element_type="shapes",
            sampleid={"test": {"elements": "shapes"}},
            shapes={"shapes": {"element_id": "shapes"}},
        )
        elements, _ = es.resolve()

        assert len(elements) == 1
        assert elements[0].element_id == "test_shapes"


class TestElementResolverSelectionViews:
    """Tests for resolved sample and element selections."""

    @pytest.mark.parametrize(
        (
            "sampleid",
            "images_element_id",
            "expected_sampleids",
            "expected_element_ids",
        ),
        [
            pytest.param(
                None, "test_hires_image", {None}, {"test_hires_image"}
            ),
            pytest.param(None, "hires_image", {None}, {"test_hires_image"}),
            pytest.param("test", "hires_image", {"test"}, {"test_hires_image"}),
            pytest.param(
                {"test": None, "nonexistent": None},
                None,
                {"test"},
                {"test_hires_image", "test_lowres_image"},
            ),
        ],
    )
    def test_image_selection_preserves_sample_ids(
        self,
        mock_sdata_image,
        sampleid,
        images_element_id,
        expected_sampleids,
        expected_element_ids,
    ):
        """Image selections preserve resolved sample IDs.

        Params conditions check:
            - sampleid=None with element_id selects
            - sampleid=None with element_id alias selects
            - sampleid="test" with element_id selects
            - sampleid mapping with element_id selects under specified
              sample keys
            - sampleid="nonexistent" with element_id selects no elements
        """
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="images",
            sampleid=sampleid,
            images=images_element_id,
            strict=False,
        )
        elements, _ = es.resolve()
        assert {e.sampleid for e in elements} == expected_sampleids
        assert {e.element_id for e in elements} == expected_element_ids

    def test_resolve_should_include_all_types_when_untyped(
        self, mock_sdata_image
    ):
        """Untyped resolution includes keys across all element types."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=None,
            sampleid="test",
        )
        elements, _ = es.resolve()
        eids = {e.element_id for e in elements}
        assert "test_hires_image" in eids
        assert "test_lowres_image" in eids
        assert "test_shapes" in eids
        assert "test_rna" in eids

    def test_untyped_scalar_element_ids_keep_types_separate(
        self, mock_sdata_image
    ):
        """Explicit scalar selectors for different types all resolve."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=None,
            shapes="test_shapes",
            images="test_hires_image",
        )
        elements, _ = es.resolve()

        assert {(e.element_type, e.element_id) for e in elements} == {
            ("images", "test_hires_image"),
            ("shapes", "test_shapes"),
        }

    def test_untyped_same_alias_keeps_element_type_overrides(
        self, mock_sdata_image
    ):
        """Same aliases for different element types remain independent."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=None,
            sampleid="test",
            images={
                "same_alias": {"element_id": "hires_image", "foo": "image"}
            },
            shapes={"same_alias": {"element_id": "shapes", "foo": "shape"}},
        )
        elements, _ = es.resolve()

        assert {
            (e.name, e.element_type, e.element_id, e.kwargs["foo"])
            for e in elements
            if e.element_type in ("images", "shapes")
        } == {
            ("same_alias", "images", "test_hires_image", "image"),
            ("same_alias", "shapes", "test_shapes", "shape"),
        }

    def test_resolve_should_filter_to_active_type(self, mock_sdata_image):
        """Resolution returns only active `element_type` keys."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type="shapes",
            sampleid="test",
        )
        elements, _ = es.resolve()

        assert [e.element_id for e in elements] == ["test_shapes"]

    def test_resolve_should_accept_multiple_active_types(
        self, mock_sdata_image
    ):
        """Resolution accepts list-style `element_type` filters."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=["images", "shapes"],
            sampleid="test",
        )

        elements, _ = es.resolve()

        assert {e.element_type for e in elements} == {
            DataElementType.IMAGES,
            DataElementType.SHAPES,
        }
        assert {e.element_id for e in elements} == {
            "test_hires_image",
            "test_lowres_image",
            "test_shapes",
        }

    def test_resolve_should_return_all_types_for_all_samples(
        self, mock_sdata_image
    ):
        """Mapped sample selections resolve all matching element types."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=None,
            sampleid={"test": None, "nonexistent": None},
            strict=False,
        )
        elements, _ = es.resolve()
        assert {e.sampleid for e in elements} == {"test"}
        assert {e.element_id for e in elements} == {
            "test_hires_image",
            "test_lowres_image",
            "test_shapes",
            "test_rna",
        }

    def test_resolve_should_return_none_sample_id_without_sample_input(
        self, mock_sdata_image
    ):
        """Selections without sample input preserve ``None`` as sample ID."""
        es = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=None,
            sampleid=None,
            images="test_hires_image",
        )
        elements, _ = es.resolve()
        assert [e.sampleid for e in elements] == [None]
        assert {e.name for e in elements} == {None}
        assert {e.element_id for e in elements} == {"test_hires_image"}


class TestElementResolverIncrementalRequests:
    """Tests for incremental resolver request APIs."""

    def test_init_should_preserve_empty_spatialdata_object(self):
        """An explicitly provided empty SpatialData object is preserved."""
        sdata = SpatialData()

        resolver = ElementResolver(data=sdata)

        assert resolver.sdata is sdata

    def test_should_resolve_requests_added_after_init(self, mock_sdata_image):
        """Incremental request additions should resolve across element types."""
        resolver = ElementResolver.from_inputs(
            data=mock_sdata_image, element_type=None
        )
        resolver.add_request(
            element_request(
                element_type=DataElementType.IMAGES,
                element="hires_image",
                sampleid="test",
            )
        )
        resolver.add_request(
            element_request(
                element_type=DataElementType.SHAPES,
                element="shapes",
                sampleid="test",
            )
        )

        out, _ = resolver.resolve()

        assert {
            (e.element_type, e.element_id)
            for e in out
            if e.element_type
            in (DataElementType.IMAGES, DataElementType.SHAPES)
        } == {
            (DataElementType.IMAGES, "test_hires_image"),
            (DataElementType.SHAPES, "test_shapes"),
        }

    def test_resolve_should_be_idempotent(self, mock_sdata_image):
        """Repeated ``resolve`` calls should not duplicate resolved elements."""
        resolver = ElementResolver.from_inputs(
            data=mock_sdata_image,
            element_type=DataElementType.IMAGES,
            sampleid="test",
            images="hires_image",
        )

        first, _ = resolver.resolve()
        second, _ = resolver.resolve()

        assert len(first) == len(second) == 1
        assert [e.element_id for e in first] == [e.element_id for e in second]


class TestResolverRequestWorkflow:
    """Tests for request-first resolver workflow functions."""

    def test_resolve_elements_should_return_resolved_tuple(
        self, mock_sdata_image
    ):
        """Public wrapper should return sdata, elements, and context."""
        out_sdata, elements, context = resolve_elements(
            data=mock_sdata_image,
            sampleid="test",
            element_type="images",
            images="hires_image",
        )

        assert out_sdata is mock_sdata_image
        assert isinstance(context, SpatialContext)
        assert [element.element_id for element in elements] == [
            "test_hires_image"
        ]

    def test_should_resolve_prebuilt_request_set_to_resolved_tuple(
        self, mock_sdata_image
    ):
        """Request-set resolution should return resolver tuple output."""
        sdata, request_set, context_request = build_element_requests(
            data=mock_sdata_image,
            sampleid="test",
            images="hires_image",
            shapes="shapes",
            element_type=None,
        )
        out_sdata, elements, context = _elements_from_requests(
            data=mock_sdata_image,
            element_type=None,
            context=context_request,
            request_set=request_set,
        )

        assert out_sdata is sdata
        assert isinstance(context, SpatialContext)
        assert all(isinstance(e, BaseElement) for e in elements)
        assert {e.element_id for e in elements} >= {
            "test_hires_image",
            "test_shapes",
        }

    def test_elements_from_requests_should_not_mutate_request_lists(
        self, mock_sdata_image
    ):
        """Resolving should not mutate request counts on input request_set."""
        sdata, request_set, context_request = build_element_requests(
            data=mock_sdata_image,
            sampleid="test",
            images="hires_image",
            element_type="images",
        )
        in_sample = len(request_set.sample)
        in_element = len(request_set.element)

        _ = _elements_from_requests(
            data=sdata,
            element_type="images",
            context=context_request,
            request_set=request_set,
        )
        _ = _elements_from_requests(
            data=sdata,
            element_type="images",
            context=context_request,
            request_set=request_set,
        )

        assert len(request_set.sample) == in_sample
        assert len(request_set.element) == in_element

    def test_elements_from_requests_should_return_same_sdata_object(
        self, mock_sdata_image
    ):
        """Resolution should return the shared normalized SpatialData object."""
        normalized_sdata, request_set, context_request = build_element_requests(
            data=mock_sdata_image,
            sampleid="test",
            images="hires_image",
            element_type="images",
        )
        out_sdata, _, _ = _elements_from_requests(
            data=normalized_sdata,
            element_type="images",
            context=context_request,
            request_set=request_set,
        )
        assert out_sdata is normalized_sdata
