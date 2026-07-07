"""tests for tools.elements._resolver."""

import dask.dataframe as dd
import numpy as np
import pandas as pd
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
)
from sidus.tools.elements._query_config import (
    QueryConfig,
    QueryConfigNormalizer,
)
from sidus.tools.elements._request_set import ElementRequestSet
from sidus.tools.elements._resolver import (
    AnnotatedResolver,
    ElementResolver,
    build_element_requests,
    resolve_annotated_elements,
    resolve_element_requests,
    resolve_elements,
)
from tests._helpers_tests import (
    _dummy_sdata,
    _test_polygons,
    create_astropath_sample,
    parametrize_with_names,
)

# pylint: disable=protected-access
# pylint: disable=no-value-for-parameter


def _img_data(image_cyx):
    """Return a direct image element for resolver input tests."""
    return image_cyx


def _shp_data(_image_cyx):
    """Return a direct shapes element for resolver input tests."""
    return _test_polygons()


def _tbl_data(_image_cyx):
    """Return a direct table element for resolver input tests."""
    table = AnnData(np.zeros((3, 1)))
    table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])
    table.obs["response"] = [1, 2, 3]
    return table


class TestElementResolverDirectElementInput:
    """Tests for `ElementResolver`."""

    @pytest.mark.parametrize(
        ("data", "requested", "element", "config_cls"),
        [
            pytest.param(_img_data, None, "images", ImagesElement),
            pytest.param(_img_data, "images", "images", ImagesElement),
            pytest.param(_shp_data, None, "shapes", ShapesElement),
            pytest.param(_shp_data, "shapes", "shapes", ShapesElement),
            pytest.param(_tbl_data, None, "tables", TablesElement),
            pytest.param(_tbl_data, "tables", "tables", TablesElement),
        ],
    )
    def test_direct_non_points_elements(
        self, image_cyx, data, requested, element, config_cls
    ):
        """Direct image, shapes, and table inputs resolve by type."""
        data = data(image_cyx)
        expected = f"input_0_{element}"
        es = ElementResolver.from_inputs(data=data, element_type=requested)
        elements = getattr(es.sdata, element)
        assert list(elements.keys()) == [expected]
        assert elements[expected] is data
        _ = es.resolve()
        assert len(es.elements) == 1
        assert es.elements[0] == config_cls(
            name=None, element_id=expected, sampleid="input"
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
        assert isinstance(points, dd.DataFrame)

        es = ElementResolver.from_inputs(data=points, element_type=element_type)
        assert list(es.sdata.points.keys()) == ["input_0_points"]
        assert es.sdata.points["input_0_points"] is points
        _ = es.resolve()
        assert es.elements[0] == PointsElement(
            name=None, element_id="input_0_points", sampleid="input"
        )


class TestElementResolverTables:
    """Tests for `ElementResolver`."""

    @parametrize_with_names("element_type", ["tables", None])
    @parametrize_with_names("sampleid", [None, "test", "nonexistent"])
    @parametrize_with_names("table_name", [None, "test_rna"])
    @parametrize_with_names("column", [None, "total_counts"])
    def test_tables_resolve(
        self, image_cyx, element_type, sampleid, table_name, column
    ):
        """Table selections resolve for typed and untyped element requests."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type=element_type,
            sampleid=sampleid,
            tables=table_name,
            column=column,
        )
        _ = es.resolve()
        elements = [t for t in es.elements if t.element_type == "tables"]

        if table_name is None and sampleid in (None, "nonexistent"):
            assert len(elements) == 0
            return
        assert len(elements) == 1
        assert elements[0] == TablesElement(
            name=None,
            element_id="test_rna",
            sampleid=sampleid,
            column=(
                {"total_counts": QueryConfig(field="total_counts")}
                if column == "total_counts"
                else {}
            ),
        )

    @parametrize_with_names("sampleid", [None, "test", "nonexistent"])
    @parametrize_with_names("element_type", ["tables", None])
    def test_invalid_input_table_name_raises_error(
        self, image_cyx, sampleid, element_type
    ):
        """Unknown table names raise for typed and untyped requests."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type=element_type,
            sampleid=sampleid,
            tables="nonexistent",
            column="total_counts",
        )
        with pytest.raises(
            ValueError,
            match=r"Could not find any matching elements for requested.*",
        ):
            _ = es.resolve()

    def test_invalid_input_column_raises_error(self, image_cyx):
        """Unknown table columns raise when a table was selected."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="tables",
            sampleid="test",
            tables="test_rna",
            column="nonexistent_column",
        )
        with pytest.raises(
            ValueError,
            match=r"Could not find any matching elements for requested.*",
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
            pytest.param("nonexistent", None, set(), False),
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
        self, image_cyx, sampleid, images_element_id, expected_ids, should_raise
    ):
        """Image selections resolve explicit ids, suffixes, and samples."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="images",
            sampleid=sampleid,
            images=images_element_id,
        )

        if should_raise:
            with pytest.raises(
                ValueError,
                match=r"Could not find any matching elements for requested.*",
            ):
                _ = es.resolve()
            return

        _ = es.resolve()
        elements = [e for e in es.elements if e.element_type == "images"]
        assert {e.element_id for e in elements} == expected_ids

    def test_sampleid_mapping_multiple_samples(self, image_cyx):
        """Sampleid may be a mapping of sample keys -> sample configs."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test2_image"] = sdata["test_hires_image"].copy()
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="images",
            sampleid={
                "test": {"elements": "hires_image"},
                "test2": None,
            },
        )
        _ = es.resolve()

        assert {e.sampleid for e in es.elements} == {"test", "test2"}
        assert {e.element_id for e in es.elements} == {
            "test2_image",
            "test_hires_image",
        }

    def test_sampleid_mapping_nested_element_ids(self, image_cyx):
        """Sample configs may include nested element id selections."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="images",
            sampleid={"test": {"elements": "hires_image"}},
        )
        _ = es.resolve()
        assert len(es.elements) == 1
        assert {es.elements[0].sampleid} == {"test"}
        assert {es.elements[0].element_id} == {"test_hires_image"}

    def test_element_id_mapping_selects_expected(self, image_cyx):
        """Element-id args may be mappings of id -> element config."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="images",
            sampleid="test",
            images={"hires_image": None},
        )
        _ = es.resolve()
        assert len(es.elements) == 1
        assert {es.elements[0].element_id} == {"test_hires_image"}


class TestElementResolverShapes:
    """Tests for `ElementResolver`."""

    def test_shapes(self, image_cyx):
        """Providing a list of shape ids returns a mapping of those keys."""
        sdata = _dummy_sdata(image_cyx)
        sdata["other_shapes"] = sdata["test_shapes"].copy()
        keys_to_request = ["test_shapes", "other_shapes"]
        es = ElementResolver.from_inputs(
            data=sdata,
            shapes=keys_to_request,
            element_type="shapes",
        )
        _ = es.resolve()
        assert {e.element_id for e in es.elements} == set(keys_to_request)
        for k in es.elements:
            assert es.sdata[k.element_id] is sdata[k.element_id]
        # cannot resolve if all elements do not have the coordinate system
        set_transformation(
            sdata["other_shapes"],
            transformation=Identity(),
            to_coordinate_system="test",
        )
        #
        es = ElementResolver.from_inputs(
            data=sdata,
            shapes=keys_to_request,
            element_type="shapes",
            coordinate_system="test",
        )
        #
        with pytest.raises(
            ValueError,
            match=r"Could not find any matching elements for requested.*",
        ):
            _ = es.resolve()


class TestElementResolverElementConfigMerging:
    """Tests for merging of element configs from different sources."""

    def test_element_id_mapping_preserves_element_config(self, image_cyx):
        """Per-element configs from mappings are merged into final configs."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid="test",
            shapes={"shapes": {"foo": "bar"}},
        )
        _ = es.resolve()
        assert len(es.elements) == 1
        assert {es.elements[0].element_id} == {"test_shapes"}
        assert es.elements[0].kwargs["foo"] == "bar"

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
        self, image_cyx, sampleid_config
    ):
        """Nested sample element configs propagate column selections."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid=sampleid_config,
        )
        _ = es.resolve()

        assert {es.elements[0].sampleid} == {"test"}
        assert {es.elements[0].element_id} == {"test_shapes"}
        idx_name = QueryConfig(field="total_counts")
        assert es.elements[0].column == {"total_counts": idx_name}

    def test_global_element_selector_replicates_across_samples(self, image_cyx):
        """Global element selectors are resolved within each sample scope."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test2_shapes"] = sdata["test_shapes"].copy()

        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid=["test", "test2"],
            shapes_element_id="shapes",
        )
        _ = es.resolve()

        assert {(e.sampleid, e.element_id) for e in es.elements} == {
            ("test", "test_shapes"),
            ("test2", "test2_shapes"),
        }

    def test_sample_default_merges_with_named_global_request(self, image_cyx):
        """A sample default request should not duplicate named requests."""
        sdata = _dummy_sdata(image_cyx)

        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid={"test": None},
            shapes={"shapes": {"foo": "element"}},
        )
        _ = es.resolve()

        assert len(es.elements) == 1
        assert es.elements[0].element_id == "test_shapes"
        assert es.elements[0].kwargs["foo"] == "element"

    def test_sample_kwargs_override_element_kwargs(self, image_cyx):
        """Sample-level kwargs have precedence over element kwargs."""
        sdata = _dummy_sdata(image_cyx)

        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid={"test": {"elements": None, "foo": "sample"}},
            shapes={"shapes": {"foo": "element", "bar": "element"}},
        )
        _ = es.resolve()

        assert len(es.elements) == 1
        assert es.elements[0].kwargs["foo"] == "sample"
        assert es.elements[0].kwargs["bar"] == "element"

    def test_sample_element_kwargs_have_highest_precedence(self, image_cyx):
        """Sample-element kwargs override sample and element kwargs."""
        sdata = _dummy_sdata(image_cyx)

        es = ElementResolver.from_inputs(
            data=sdata,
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
        _ = es.resolve()

        assert len(es.elements) == 1
        assert es.elements[0].kwargs["foo"] == "sample_element"

    def test_sample_element_without_global_element_resolves(self, image_cyx):
        """Sample-element requests do not require global element requests."""
        sdata = _dummy_sdata(image_cyx)

        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid={
                "test": {
                    "elements": {"shapes": {"foo": "sample_element"}},
                },
            },
        )
        _ = es.resolve()

        assert len(es.elements) == 1
        assert es.elements[0].element_id == "test_shapes"
        assert es.elements[0].kwargs["foo"] == "sample_element"

    def test_sample_element_id_overrides_global_element_id(self, image_cyx):
        """Sample-element element_id overrides global element_id by name."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test_nuclei"] = sdata["test_shapes"].copy()

        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid={
                "test": {
                    "elements": {
                        "cells": {"element_id": "nuclei", "foo": "sample"}
                    },
                },
            },
            shapes={"cells": {"element_id": "shapes", "foo": "element"}},
        )
        _ = es.resolve()

        assert len(es.elements) == 1
        assert es.elements[0].name == "cells"
        assert es.elements[0].element_id == "test_nuclei"
        assert es.elements[0].kwargs["foo"] == "sample"

    def test_same_element_different_names_preserves_aliases(self, image_cyx):
        """Different logical names for one element remain separate configs."""
        sdata = _dummy_sdata(image_cyx)

        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid="test",
            shapes={
                "alias_a": {"element_id": "shapes", "foo": "a"},
                "alias_b": {"element_id": "shapes", "foo": "b"},
            },
        )
        _ = es.resolve()

        assert {
            (e.name, e.element_id, e.kwargs["foo"]) for e in es.elements
        } == {
            ("alias_a", "test_shapes", "a"),
            ("alias_b", "test_shapes", "b"),
        }

    def test_same_name_and_element_does_not_duplicate(self, image_cyx):
        """Same named sample/global request resolves to one final config."""
        sdata = _dummy_sdata(image_cyx)

        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid={"test": {"elements": "shapes"}},
            shapes={"shapes": {"element_id": "shapes"}},
        )
        _ = es.resolve()

        assert len(es.elements) == 1
        assert es.elements[0].element_id == "test_shapes"


class TestElementResolverSelectionViews:
    """Tests for sample and element query helpers."""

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
    def test_image_selection_sample_scopes(
        self,
        image_cyx,
        sampleid,
        images_element_id,
        expected_sampleids,
        expected_element_ids,
    ):
        """Image selections preserve resolved sample scopes.

        Params conditions check:
            - sampleid=None with element_id selects
            - sampleid=None with element_id alias selects
            - sampleid="test" with element_id selects
            - sampleid mapping with element_id selects under specified
              sample keys
            - sampleid="nonexistent" with element_id selects no elements
        """
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="images",
            sampleid=sampleid,
            images=images_element_id,
        )
        _ = es.resolve()
        assert {e.sampleid for e in es.elements} == expected_sampleids
        assert {e.element_id for e in es.elements} == expected_element_ids

    def test_element_ids_should_include_all_types_when_untyped(self, image_cyx):
        """`element_ids()` includes keys across all element types."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata, element_type=None, sampleid="test"
        )
        _ = es.resolve()
        eids = {e.element_id for e in es.elements}
        assert "test_hires_image" in eids
        assert "test_lowres_image" in eids
        assert "test_shapes" in eids
        assert "test_rna" in eids

    def test_untyped_scalar_element_ids_keep_types_separate(self, image_cyx):
        """Explicit scalar selectors for different types all resolve."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type=None,
            shapes="test_shapes",
            images="test_hires_image",
        )
        _ = es.resolve()

        assert {(e.element_type, e.element_id) for e in es.elements} == {
            ("images", "test_hires_image"),
            ("shapes", "test_shapes"),
        }

    def test_untyped_same_alias_keeps_element_type_overrides(self, image_cyx):
        """Same aliases for different element types remain independent."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type=None,
            sampleid="test",
            images={
                "same_alias": {"element_id": "hires_image", "foo": "image"}
            },
            shapes={"same_alias": {"element_id": "shapes", "foo": "shape"}},
        )
        _ = es.resolve()

        assert {
            (e.name, e.element_type, e.element_id, e.kwargs["foo"])
            for e in es.elements
            if e.element_type in ("images", "shapes")
        } == {
            ("same_alias", "images", "test_hires_image", "image"),
            ("same_alias", "shapes", "test_shapes", "shape"),
        }

    def test_element_ids_should_filter_to_active_type(self, image_cyx):
        """`element_ids()` returns only active `element_type` keys."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid="test",
        )
        _ = es.resolve()

        assert [e.element_id for e in es.elements] == ["test_shapes"]

    def test_elements_by_sample_should_return_all_types_for_all_samples(
        self, image_cyx
    ):
        """`elements_by_sample()` groups all element keys by sample."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type=None,
            sampleid={"test": None, "nonexistent": None},
        )
        _ = es.resolve()
        assert {e.sampleid for e in es.elements} == {"test"}
        assert {e.element_id for e in es.elements} == {
            "test_hires_image",
            "test_lowres_image",
            "test_shapes",
            "test_rna",
        }

    def test_elements_by_sample_should_return_none_sample_scope(
        self, image_cyx
    ):
        """`elements_by_sample()` groups keys under the ``None`` sample."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver.from_inputs(
            data=sdata,
            element_type=None,
            sampleid=None,
            images="test_hires_image",
        )
        _ = es.resolve()
        assert [e.sampleid for e in es.elements] == [None]
        assert {e.name for e in es.elements} == {None}
        assert {e.element_id for e in es.elements} == {"test_hires_image"}


class TestElementResolverIncrementalRequests:
    """Tests for incremental resolver request APIs."""

    def test_init_should_preserve_empty_spatialdata_object(self):
        """An explicitly provided empty SpatialData object is preserved."""
        sdata = SpatialData()

        resolver = ElementResolver(data=sdata)

        assert resolver.sdata is sdata

    def test_should_resolve_requests_added_after_init(self, image_cyx):
        """Incremental request additions should resolve across element types."""
        sdata = _dummy_sdata(image_cyx)
        resolver = ElementResolver.from_inputs(data=sdata, element_type=None)
        resolver.add_request(
            element_type=DataElementType.IMAGES,
            element_id="hires_image",
            sampleid="test",
        )
        resolver.add_request(
            element_type=DataElementType.SHAPES,
            element_id="shapes",
            sampleid="test",
        )

        out = resolver.resolve()

        assert {
            (e.element_type, e.element_id)
            for e in out
            if e.element_type
            in (DataElementType.IMAGES, DataElementType.SHAPES)
        } == {
            (DataElementType.IMAGES, "test_hires_image"),
            (DataElementType.SHAPES, "test_shapes"),
        }

    def test_add_request_should_not_parse_nested_mapping_inputs(
        self, image_cyx
    ):
        """Incremental API should reject nested sample-mapping grammar."""
        sdata = _dummy_sdata(image_cyx)
        resolver = ElementResolver.from_inputs(
            data=sdata, element_type=DataElementType.IMAGES
        )

        with pytest.raises(TypeError, match=r"does not accept nested sample"):
            resolver.add_request(
                element_type=DataElementType.IMAGES,
                element_id="hires_image",
                sampleid={"test": {"elements": "hires_image"}},
            )

    def test_resolve_should_be_idempotent(self, image_cyx):
        """Repeated ``resolve`` calls should not duplicate resolved elements."""
        sdata = _dummy_sdata(image_cyx)
        resolver = ElementResolver.from_inputs(
            data=sdata,
            element_type=DataElementType.IMAGES,
            sampleid="test",
            images="hires_image",
        )

        first = resolver.resolve()
        second = resolver.resolve()

        assert len(first) == len(second) == 1
        assert [e.element_id for e in first] == [e.element_id for e in second]


class TestResolverRequestWorkflow:
    """Tests for request-first resolver workflow functions."""

    def test_resolve_elements_should_return_resolved_tuple(self, image_cyx):
        """Public wrapper should return sdata, elements, and context."""
        sdata = _dummy_sdata(image_cyx)

        out_sdata, elements, context = resolve_elements(
            data=sdata,
            sampleid="test",
            element_type="images",
            images="hires_image",
        )

        assert out_sdata is sdata
        assert isinstance(context, SpatialContext)
        assert [element.element_id for element in elements] == [
            "test_hires_image"
        ]

    def test_should_build_request_set_without_resolving_when_inputs_are_valid(
        self, image_cyx
    ):
        """Request building returns unresolved request artifacts only."""
        sdata = _dummy_sdata(image_cyx)
        out_sdata, request_set, context = build_element_requests(
            data=sdata,
            sampleid="test",
            images="hires_image",
            element_type="images",
        )

        assert out_sdata is sdata
        assert isinstance(request_set, ElementRequestSet)
        assert isinstance(context, SpatialContext)
        assert len(request_set.element) > 0

    def test_should_resolve_prebuilt_request_set_to_resolved_tuple(
        self, image_cyx
    ):
        """Request-set resolution should return resolver tuple output."""
        sdata = _dummy_sdata(image_cyx)
        sdata, request_set, context_request = build_element_requests(
            data=sdata,
            sampleid="test",
            images="hires_image",
            shapes="shapes",
            element_type=None,
        )
        out_sdata, elements, context = resolve_element_requests(
            data=sdata,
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

    def test_resolve_element_requests_should_not_mutate_request_lists(
        self, image_cyx
    ):
        """Resolving should not mutate request counts on input request_set."""
        sdata = _dummy_sdata(image_cyx)
        sdata, request_set, context_request = build_element_requests(
            data=sdata,
            sampleid="test",
            images="hires_image",
            element_type="images",
        )
        in_sample = len(request_set.sample)
        in_element = len(request_set.element)

        _ = resolve_element_requests(
            data=sdata,
            element_type="images",
            context=context_request,
            request_set=request_set,
        )
        _ = resolve_element_requests(
            data=sdata,
            element_type="images",
            context=context_request,
            request_set=request_set,
        )

        assert len(request_set.sample) == in_sample
        assert len(request_set.element) == in_element

    def test_resolve_element_requests_should_return_same_sdata_object(
        self, image_cyx
    ):
        """Resolution should return the shared normalized SpatialData object."""
        sdata = _dummy_sdata(image_cyx)
        normalized_sdata, request_set, context_request = build_element_requests(
            data=sdata,
            sampleid="test",
            images="hires_image",
            element_type="images",
        )
        out_sdata, _, _ = resolve_element_requests(
            data=normalized_sdata,
            element_type="images",
            context=context_request,
            request_set=request_set,
        )
        assert out_sdata is normalized_sdata

    def test_resolve_annotated_elements_should_return_elements_and_context(
        self, image_cyx
    ):
        """Annotation resolver helper returns elements and context together."""
        sdata = _dummy_sdata(image_cyx)
        resolver = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid="test",
        )

        elements, context = resolve_annotated_elements(resolver)

        assert isinstance(context, SpatialContext)
        assert [element.element_id for element in elements] == ["test_shapes"]

    def test_resolve_annotated_elements_should_skip_non_spatial_annotations(
        self, image_cyx
    ):
        """Annotation helper returns context for non-annotated element types."""
        sdata = _dummy_sdata(image_cyx)
        resolver = ElementResolver.from_inputs(
            data=sdata,
            element_type="images",
            sampleid="test",
            images="hires_image",
        )

        elements, context = resolve_annotated_elements(resolver)

        assert isinstance(context, SpatialContext)
        assert [element.element_id for element in elements] == [
            "test_hires_image"
        ]

    def test_base_element_alias_should_prefer_name_over_element_id(self):
        """BaseElement.alias should prioritize logical name if present."""
        named = BaseElement(name="logical_layer", element_id="sample_shapes")
        unnamed = BaseElement(name=None, element_id="sample_shapes")

        assert named.alias == "logical_layer"
        assert unnamed.alias == "sample_shapes"


class TestAnnotatedResolver:
    """Tests for annotated resolver filter-target assignment behavior."""

    def test_should_group_elements_by_sample_for_active_types(self, image_cyx):
        """elements_by_sample should include only configured element types."""
        sdata = _dummy_sdata(image_cyx)
        elements = ElementResolver.from_inputs(
            data=sdata,
            element_type=None,
            sampleid="test",
        ).resolve()

        resolver = AnnotatedResolver(
            data=sdata,
            elements=elements,
            element_type="shapes",
        )
        grouped = resolver.elements_by_sample

        assert set(grouped) == {"test"}
        assert {e.element_type for e in grouped["test"]} == {"shapes"}

    def test_should_assign_direct_column_targets_when_keys_exist(
        self, image_cyx
    ):
        """Direct shape columns should be used without table indirection."""
        sdata = _dummy_sdata(image_cyx)
        elements = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid="test",
        ).resolve()
        queries = QueryConfigNormalizer.from_fields({"column": "phenotype"})
        out = AnnotatedResolver(
            data=sdata,
            elements=elements,
            element_type="shapes",
        ).resolve(queries)

        assert len(out) == 1
        assert "phenotype" in out[0].column
        assert out[0].column["phenotype"].table_name is None

    def test_should_assign_base_direct_column_to_all_matching_aliases(
        self, image_cyx
    ):
        """Base direct filters should apply to unresolved duplicate aliases."""
        sdata = _dummy_sdata(image_cyx)
        elements = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid="test",
            shapes={
                "alias_a": {"element_id": "shapes"},
                "alias_b": {"element_id": "shapes"},
            },
        ).resolve()
        queries = QueryConfigNormalizer.from_fields({"column": "phenotype"})

        out = AnnotatedResolver(
            data=sdata,
            elements=elements,
            element_type="shapes",
        ).resolve(queries)

        assert {(element.name, tuple(element.column)) for element in out} == {
            ("alias_a", ("phenotype",)),
            ("alias_b", ("phenotype",)),
        }

    def test_should_keep_prelabeled_direct_column_on_matching_alias_only(
        self, image_cyx
    ):
        """Pre-labeled direct filters should not spread across aliases."""
        sdata = _dummy_sdata(image_cyx)
        elements = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid="test",
            shapes={
                "alias_a": {"element_id": "shapes", "column": "phenotype"},
                "alias_b": {"element_id": "shapes"},
            },
        ).resolve()
        queries = QueryConfigNormalizer.from_fields({})

        out = AnnotatedResolver(
            data=sdata,
            elements=elements,
            element_type="shapes",
        ).resolve(queries)

        by_name = {element.name: element for element in out}
        assert tuple(by_name["alias_a"].column) == ("phenotype",)
        assert not by_name["alias_b"].column

    def test_should_assign_table_targets_when_column_is_only_in_table(
        self, image_cyx
    ):
        """Table-derived keys should populate table_name on target configs."""
        sdata = _dummy_sdata(image_cyx)
        elements = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid="test",
        ).resolve()
        queries = QueryConfigNormalizer.from_fields({"column": "total_counts"})
        out = AnnotatedResolver(
            data=sdata,
            elements=elements,
            element_type="shapes",
        ).resolve(queries)

        assert len(out) == 1
        assert "total_counts" in out[0].column
        assert out[0].column["total_counts"].table_name == "test_rna"

    def test_should_raise_when_table_regions_match_multiple_selected_elements(
        self, image_cyx
    ):
        """Ambiguous table-to-element region mappings should raise."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test_other_shapes"] = sdata["test_shapes"].copy()
        sdata["test_rna"].uns["spatialdata_attrs"]["region"] = [
            "test_shapes",
            "test_other_shapes",
        ]
        sdata["test_rna"].obs["regions"] = pd.Categorical(
            ["test_shapes", "test_other_shapes", "test_shapes"]
        )

        elements = ElementResolver.from_inputs(
            data=sdata,
            element_type="shapes",
            sampleid="test",
        ).resolve()
        queries = QueryConfigNormalizer.from_fields({"column": "total_counts"})

        with pytest.raises(
            ValueError,
            match=r"maps to multiple selected elements via regions",
        ):
            _ = AnnotatedResolver(
                data=sdata,
                elements=elements,
                element_type="shapes",
            ).resolve(queries)
