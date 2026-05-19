"""tests for sdata_utlils"""

import numpy as np
import dask.dataframe as dd
from anndata import AnnData
import pandas as pd
import pytest
from spatialdata.transformations import set_transformation, Identity

from sidus import io
from sidus.tools.sdata_utils._element_resolver import ElementResolver
from sidus.tools.sdata_utils._elements import (
    PointsSpec,
    SpatialContext,
    TargetSpec,
    ImagesSpec,
    ShapesSpec,
    TablesSpec,
)

from ..._helpers_tests import (
    create_astropath_sample,
    parametrize_with_names,
    _test_polygons,
    _dummy_sdata,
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
        ("data", "requested", "resolved", "element", "expected", "spec_cls"),
        [
            pytest.param(
                _img_data, None, "images", "images", "images_0", ImagesSpec
            ),
            pytest.param(
                _img_data, "images", "images", "images", "images_0", ImagesSpec
            ),
            pytest.param(
                _shp_data, None, "shapes", "shapes", "shapes_0", ShapesSpec
            ),
            pytest.param(
                _shp_data, "shapes", "shapes", "shapes", "shapes_0", ShapesSpec
            ),
            pytest.param(
                _tbl_data, None, "tables", "tables", "tables_0", TablesSpec
            ),
            pytest.param(
                _tbl_data, "tables", "tables", "tables", "tables_0", TablesSpec
            ),
        ],
    )
    def test_direct_non_points_elements(
        self, image_cyx, data, requested, resolved, element, expected, spec_cls
    ):
        """Direct image, shapes, and table inputs resolve by type."""
        data = data(image_cyx)

        es = ElementResolver(data=data, element_type=requested)
        elements = getattr(es.sdata, element)
        assert list(elements.keys()) == [expected]
        assert elements[expected] is data
        _ = es.resolve()
        assert es.elements[0] == spec_cls(
            name=None,
            element_id=expected,
            element_type=resolved,
            sampleid=expected,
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

        es = ElementResolver(data=points, element_type=element_type)
        assert list(es.sdata.points.keys()) == ["points_0"]
        assert es.sdata.points["points_0"] is points
        _ = es.resolve()
        assert es.elements[0] == PointsSpec(
            name=None,
            element_id="points_0",
            element_type="points",
            sampleid="points_0",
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
        es = ElementResolver(
            data=sdata,
            element_type=element_type,
            sampleid=sampleid,
            table_name=table_name,
            column=column,
        )
        _ = es.resolve()
        elements = [t for t in es.elements if t.element_type == "tables"]

        if table_name is None and sampleid in (None, "nonexistent"):
            assert len(elements) == 0
            return
        assert len(elements) == 1
        assert elements[0] == TablesSpec(
            name=None,
            element_id="test_rna",
            element_type="tables",
            sampleid=sampleid,
            column=(
                {"total_counts": TargetSpec(key="total_counts")}
                if column == "total_counts"
                else None
            ),
        )

    @parametrize_with_names("sampleid", [None, "test", "nonexistent"])
    @parametrize_with_names("element_type", ["tables", None])
    def test_invalid_input_table_name_raises_error(
        self, image_cyx, sampleid, element_type
    ):
        """Unknown table names raise for typed and untyped requests."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver(
            data=sdata,
            element_type=element_type,
            sampleid=sampleid,
            table_name="nonexistent",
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
        es = ElementResolver(
            data=sdata,
            element_type="tables",
            sampleid="test",
            table_name="test_rna",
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
        es = ElementResolver(
            data=sdata,
            element_type="images",
            sampleid=sampleid,
            images_element_id=images_element_id,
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
        """sampleid may be a mapping of sample keys -> sample specs."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test2_image"] = sdata["test_hires_image"].copy()
        es = ElementResolver(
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
        """sample specs may include nested element id selections."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver(
            data=sdata,
            element_type="images",
            sampleid={"test": {"elements": "hires_image"}},
        )
        _ = es.resolve()
        assert len(es.elements) == 1
        assert {es.elements[0].sampleid} == {"test"}
        assert {es.elements[0].element_id} == {"test_hires_image"}

    def test_element_id_mapping_selects_expected(self, image_cyx):
        """Element-id args may be mappings of id -> element spec."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver(
            data=sdata,
            element_type="images",
            sampleid="test",
            images_element_id={"hires_image": None},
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
        es = ElementResolver(
            data=sdata,
            shapes_element_id=keys_to_request,
            element_type="shapes",
        )
        _ = es.resolve()
        assert {e.element_id for e in es.elements} == set(keys_to_request)
        for k in es.elements:
            assert es.sdata[k.element_id] is sdata[k.element_id]

        set_transformation(
            sdata["other_shapes"],
            transformation=Identity(),
            to_coordinate_system="test",
        )
        #
        context = SpatialContext(bbox=None, coordinate_system="test")
        es = ElementResolver(
            data=sdata,
            shapes_element_id=keys_to_request,
            element_type="shapes",
            context=context,
        )
        #
        with pytest.raises(
            ValueError,
            match=r"Could not find any matching elements for requested.*",
        ):
            _ = es.resolve()


class TestElementResolverElementSpecMerging:
    """Tests for merging of element specs from different sources."""

    def test_element_id_mapping_preserves_element_spec(self, image_cyx):
        """Per-element specs from mappings are merged into final specs."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver(
            data=sdata,
            element_type="shapes",
            sampleid="test",
            shapes_element_id={"shapes": {"foo": "bar"}},
        )
        _ = es.resolve()
        assert len(es.elements) == 1
        assert {es.elements[0].element_id} == {"test_shapes"}
        assert es.elements[0].kwargs["foo"] == "bar"

    @pytest.mark.parametrize(
        "sampleid_spec",
        [
            pytest.param(
                {"test": {"elements": "test_shapes", "column": "total_counts"}},
                id="string_element_with_sample_column",
            ),
            pytest.param(
                {
                    "test": {
                        "elements": ["test_shapes"],
                        "column": "total_counts",
                    }
                },
                id="list_element_with_sample_column",
            ),
            pytest.param(
                {
                    "test": {
                        "elements": {"test_shapes": {"column": "total_counts"}},
                    }
                },
                id="mapping_element_with_element_column",
            ),
        ],
    )
    def test_sampleid_mapping_nested_samples_column(
        self, image_cyx, sampleid_spec
    ):
        """Nested sample element specs propagate column selections."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver(
            data=sdata,
            element_type="shapes",
            sampleid=sampleid_spec,
        )
        _ = es.resolve()

        assert {es.elements[0].sampleid} == {"test"}
        assert {es.elements[0].element_id} == {"test_shapes"}
        idx_name = TargetSpec.from_value(key="total_counts", value=None)
        assert es.elements[0].column == {"column_0": {"total_counts": idx_name}}

    def test_global_element_selector_replicates_across_samples(self, image_cyx):
        """Global element selectors are resolved within each sample scope."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test2_shapes"] = sdata["test_shapes"].copy()

        es = ElementResolver(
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

        es = ElementResolver(
            data=sdata,
            element_type="shapes",
            sampleid={"test": None},
            shapes_element_id={"shapes": {"foo": "element"}},
        )
        _ = es.resolve()

        assert len(es.elements) == 1
        assert es.elements[0].element_id == "test_shapes"
        assert es.elements[0].kwargs["foo"] == "element"

    def test_sample_kwargs_override_element_kwargs(self, image_cyx):
        """Sample-level kwargs have precedence over element kwargs."""
        sdata = _dummy_sdata(image_cyx)

        es = ElementResolver(
            data=sdata,
            element_type="shapes",
            sampleid={"test": {"elements": None, "foo": "sample"}},
            shapes_element_id={"shapes": {"foo": "element", "bar": "element"}},
        )
        _ = es.resolve()

        assert len(es.elements) == 1
        assert es.elements[0].kwargs["foo"] == "sample"
        assert es.elements[0].kwargs["bar"] == "element"

    def test_sample_element_kwargs_have_highest_precedence(self, image_cyx):
        """Sample-element kwargs override sample and element kwargs."""
        sdata = _dummy_sdata(image_cyx)

        es = ElementResolver(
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
            shapes_element_id={"shapes": {"foo": "element"}},
        )
        _ = es.resolve()

        assert len(es.elements) == 1
        assert es.elements[0].kwargs["foo"] == "sample_element"

    def test_sample_element_without_global_element_resolves(self, image_cyx):
        """Sample-element requests do not require global element requests."""
        sdata = _dummy_sdata(image_cyx)

        es = ElementResolver(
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

        es = ElementResolver(
            data=sdata,
            element_type="shapes",
            sampleid={
                "test": {
                    "elements": {
                        "cells": {"element_id": "nuclei", "foo": "sample"}
                    },
                },
            },
            shapes_element_id={
                "cells": {"element_id": "shapes", "foo": "element"}
            },
        )
        _ = es.resolve()

        assert len(es.elements) == 1
        assert es.elements[0].name == "cells"
        assert es.elements[0].element_id == "test_nuclei"
        assert es.elements[0].kwargs["foo"] == "sample"

    def test_same_element_different_names_preserves_aliases(self, image_cyx):
        """Different logical names for one element remain separate specs."""
        sdata = _dummy_sdata(image_cyx)

        es = ElementResolver(
            data=sdata,
            element_type="shapes",
            sampleid="test",
            shapes_element_id={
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
        """Same named sample/global request resolves to one final spec."""
        sdata = _dummy_sdata(image_cyx)

        es = ElementResolver(
            data=sdata,
            element_type="shapes",
            sampleid={"test": {"elements": "shapes"}},
            shapes_element_id="shapes",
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
                None,
                "test_hires_image",
                {None},
                {"test_hires_image"},
                id="none_sample_scope_for_full_id",
            ),
            pytest.param(
                None,
                "hires_image",
                {None},
                {"test_hires_image"},
                id="none_sample_scope_for_full_id",
            ),
            pytest.param(
                "test",
                "hires_image",
                {"test"},
                {"test_hires_image"},
                id="single_sample_scope_for_label",
            ),
            pytest.param(
                {"test": None, "nonexistent": None},
                None,
                {"test"},
                {"test_hires_image", "test_lowres_image"},
                id="mapping_sample_scope_ignores_missing",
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
        """Image selections preserve resolved sample scopes."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver(
            data=sdata,
            element_type="images",
            sampleid=sampleid,
            images_element_id=images_element_id,
        )
        _ = es.resolve()

        assert {e.sampleid for e in es.elements} == expected_sampleids
        assert {e.element_id for e in es.elements} == expected_element_ids

    def test_element_ids_should_include_all_types_when_untyped(self, image_cyx):
        """`element_ids()` includes keys across all element types."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver(data=sdata, element_type=None, sampleid="test")
        _ = es.resolve()
        eids = {e.element_id for e in es.elements}
        assert "test_hires_image" in eids
        assert "test_lowres_image" in eids
        assert "test_shapes" in eids
        assert "test_rna" in eids

    def test_untyped_scalar_element_ids_keep_types_separate(self, image_cyx):
        """Explicit scalar selectors for different types all resolve."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver(
            data=sdata,
            element_type=None,
            shapes_element_id="test_shapes",
            images_element_id="test_hires_image",
        )
        _ = es.resolve()

        assert {(e.element_type, e.element_id) for e in es.elements} == {
            ("images", "test_hires_image"),
            ("shapes", "test_shapes"),
        }

    def test_untyped_same_alias_keeps_element_type_overrides(self, image_cyx):
        """Same aliases for different element types remain independent."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementResolver(
            data=sdata,
            element_type=None,
            sampleid="test",
            images_element_id={
                "same_alias": {"element_id": "hires_image", "foo": "image"}
            },
            shapes_element_id={
                "same_alias": {"element_id": "shapes", "foo": "shape"}
            },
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
        es = ElementResolver(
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
        es = ElementResolver(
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
        es = ElementResolver(
            data=sdata,
            element_type=None,
            sampleid=None,
            images_element_id="test_hires_image",
        )
        _ = es.resolve()
        assert [e.sampleid for e in es.elements] == [None]
        assert {e.name for e in es.elements} == {None}
        assert {e.element_id for e in es.elements} == {"test_hires_image"}
