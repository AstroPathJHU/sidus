"""tests for sdata_utlils"""

import numpy as np
import dask.dataframe as dd
from anndata import AnnData
import pandas as pd
import pytest
from spatialdata.transformations import set_transformation, Identity

from sidus import io
from sidus.tools.sdata_utils._accessors import (
    ElementHandler,
    AnnotatedElementHandler,
)
from sidus.tools.sdata_utils._accessors_utils import (
    TargetSpec,
    TargetSpecNormalizer,
)

from ..._helpers_tests import (
    create_astropath_sample,
    parametrize_with_names,
    _test_polygons,
    _dummy_sdata,
)

# pylint: disable=protected-access
# pylint: disable=no-value-for-parameter


class TestElementHandlerDirectElementInput:
    """Tests for `ElementHandler`."""

    @parametrize_with_names("element_type", (None, "images"))
    def test_direct_image(self, image_cyx, element_type):
        """`data` can be an xarray image element (DataArray/DataTree)."""

        # element_type explicitly provided
        es = ElementHandler(data=image_cyx, element_type=element_type)
        assert list(es.sdata.images.keys()) == ["images_0"]
        assert es.sdata.images["images_0"] is image_cyx
        assert es.element_ids() == ["images_0"]

    @parametrize_with_names("element_type", (None, "shapes"))
    def test_direct_shapes(self, element_type):
        """`data` can be a GeoDataFrame shapes element."""
        shapes = _test_polygons()

        es = ElementHandler(data=shapes, element_type=element_type)
        assert list(es.sdata.shapes.keys()) == ["shapes_0"]
        assert es.sdata.shapes["shapes_0"] is shapes
        assert es.element_ids() == ["shapes_0"]

    @parametrize_with_names("element_type", (None, "tables"))
    def test_direct_tables(self, element_type):
        """`data` can be an AnnData table element."""
        table = AnnData(np.zeros((3, 1)))
        table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])
        table.obs["response"] = [1, 2, 3]

        es = ElementHandler(data=table, element_type=element_type)
        assert list(es.sdata.tables.keys()) == ["tables_0"]
        assert es.sdata.tables["tables_0"] is table
        assert es.element_ids() == ["tables_0"]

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

        es = ElementHandler(data=points, element_type=element_type)
        assert list(es.sdata.points.keys()) == ["points_0"]
        assert es.sdata.points["points_0"] is points
        assert es.element_ids() == ["points_0"]


class TestElementHandlerTables:
    """Tests for `ElementHandler`."""

    @parametrize_with_names("sampleid", [None, "test", "nonexistent"])
    @parametrize_with_names("table_name", [None, "test_rna"])
    @parametrize_with_names(
        "column", [None, "nonexistent_column", "total_counts"]
    )
    def test_tables_element_type_as_tables(
        self, image_cyx, sampleid, table_name, column
    ):
        """ElementHandler should find table names with sampleid/table_name."""
        sdata = _dummy_sdata(image_cyx)
        kwargs = {
            "data": sdata,
            "element_type": "tables",
            "sampleid": sampleid,
            "table_name": table_name,
            "column": column,
        }
        #
        es = ElementHandler(**kwargs)
        if (
            table_name is None and sampleid in (None, "nonexistent")
        ) or column == "nonexistent_column":
            assert len(es.elements[sampleid]["tables"]) == 0
        else:
            elements = es.elements[sampleid]["tables"]
            assert list(elements.keys()) == es.element_ids()
            assert len(elements) == 1
            assert "test_rna" in elements

    @parametrize_with_names("sampleid", [None, "test", "nonexistent"])
    @parametrize_with_names("table_name", [None, "test_rna"])
    @parametrize_with_names(
        "column", [None, "nonexistent_column", "total_counts"]
    )
    def test_tables_element_type_none(
        self,
        image_cyx,
        sampleid,
        table_name,
        column,
    ):
        """ElementHandler should find table names with sampleid/table_name."""
        sdata = _dummy_sdata(image_cyx)
        kwargs = {
            "data": sdata,
            "element_type": None,
            "sampleid": sampleid,
            "table_name": table_name,
            "column": column,
        }
        #
        es = ElementHandler(**kwargs)
        elements = es.elements[sampleid]["tables"]
        n_elements = len(elements)
        #
        if (
            table_name is None and sampleid in (None, "nonexistent")
        ) or column == "nonexistent_column":
            assert n_elements == 0
        else:
            assert n_elements == 1
            assert "test_rna" in elements

    @parametrize_with_names("sampleid", [None, "test", "nonexistent"])
    @parametrize_with_names(
        "column", [None, "nonexistent_column", "total_counts"]
    )
    @parametrize_with_names("element_type", ["tables", None])
    def test_tables_input_table_name_error(
        self,
        image_cyx,
        sampleid,
        column,
        element_type,
    ):
        """ElementHandler should find table names with sampleid/table_name."""
        sdata = _dummy_sdata(image_cyx)
        kwargs = {
            "data": sdata,
            "element_type": element_type,
            "sampleid": sampleid,
            "table_name": "nonexistent",
            "column": column,
        }
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for"
        ):
            ElementHandler(**kwargs)


class TestElementHandlerImages:
    """Tests for `ElementHandler`."""

    @parametrize_with_names("sampleid", [None, "test", "nonexistent"])
    @parametrize_with_names(
        "images_element_id",
        [None, "test_hires_image", "hires_image", "nonexistent"],
    )
    def test_images(self, image_cyx, sampleid, images_element_id):
        """Requesting images for a non-existent sampleid should raise."""
        sdata = _dummy_sdata(image_cyx)
        kwargs = {
            "data": sdata,
            "element_type": "images",
            "sampleid": sampleid,
            "images_element_id": images_element_id,
        }

        if images_element_id == "nonexistent" or (
            images_element_id == "hires_image" and sampleid == "nonexistent"
        ):
            with pytest.raises(
                ValueError,
                match=r"Could not find any matching elements for.*",
            ):
                ElementHandler(**kwargs)
        elif images_element_id is None and sampleid == "nonexistent":
            es = ElementHandler(**kwargs)
            assert len(es.element_ids()) == 0
        elif images_element_id is not None:
            es = ElementHandler(**kwargs)
            assert len(es.element_ids()) == 1
            assert set(es.element_ids()) == {"test_hires_image"}
        else:
            es = ElementHandler(**kwargs)
            assert len(es.element_ids()) == 2
            assert set(es.element_ids()) == {
                "test_hires_image",
                "test_lowres_image",
            }

    def test_sampleid_mapping_multiple_samples(self, image_cyx):
        """sampleid may be a mapping of sample keys -> sample specs."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test2_image"] = sdata["test_hires_image"].copy()
        es = ElementHandler(
            data=sdata,
            element_type="images",
            sampleid={
                "test": {"images": "hires_image"},
                "test2": None,
            },
        )

        assert set(es.samples) == {"test", "test2"}
        assert set(es.element_ids()) == {"test2_image", "test_hires_image"}
        assert len(es.elements["test2"]["images"]) == 1
        assert len(es.elements["test"]["images"]) == 1

    def test_sampleid_mapping_nested_element_ids(self, image_cyx):
        """sample specs may include nested element id selections."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type="images",
            sampleid={
                "test": {
                    "images": "hires_image",
                }
            },
        )

        assert es.samples == ["test"]
        assert es.element_ids() == ["test_hires_image"]

    def test_element_id_mapping_selects_expected(self, image_cyx):
        """Element-id args may be mappings of id -> element spec."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type="images",
            sampleid="test",
            images_element_id={
                "hires_image": None,
            },
        )
        assert es.element_ids() == ["test_hires_image"]


class TestElementHandlerShapes:
    """Tests for `ElementHandler`."""

    def test_shapes(self, datafiles):
        """Providing a list of shape ids returns a mapping of those keys."""
        spatialproject = io.load_project(
            project_path=datafiles, datatypes="rna", modality="visium"
        )
        spatialproject["pt14_spots"] = spatialproject["pt15_spots"].copy()
        keys_to_request = ["pt15_spots", "pt14_spots"]
        es = ElementHandler(
            data=spatialproject,
            shapes_element_id=keys_to_request,
            element_type="shapes",
        )
        assert set(es.element_ids()) == set(keys_to_request)
        for k in es.element_ids():
            assert es.sdata[k] is spatialproject[k]

        set_transformation(
            spatialproject["pt14_spots"],
            transformation=Identity(),
            to_coordinate_system="test",
        )
        with pytest.raises(
            ValueError,
            match=r"Could not find any matching elements for.*",
        ):
            ElementHandler(
                data=spatialproject,
                shapes_element_id=keys_to_request,
                element_type="shapes",
                coordinate_system="test",
            )

    def test_element_id_mapping_preserves_element_spec(self, image_cyx):
        """Per-element specs from mappings are merged into final specs."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type="shapes",
            sampleid="test",
            shapes_element_id={
                "shapes": {
                    "foo": "bar",
                }
            },
        )
        assert es.element_ids() == ["test_shapes"]
        spec = es.elements["test"]["shapes"]["test_shapes"]
        assert spec["foo"] == "bar"

    def test_sampleid_mapping_nested_samples_string(self, image_cyx):
        """sample specs may include nested element id selections."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type="shapes",
            sampleid={
                "test": {
                    "shapes": "test_shapes",
                    "column": "total_counts",
                }
            },
        )

        assert es.samples == ["test"]
        assert es.element_ids() == ["test_shapes"]
        idx_name = TargetSpec.from_value(key="total_counts", value=None)
        assert es.elements["test"]["shapes"]["test_shapes"]["column"] == {
            "total_counts": idx_name
        }

    def test_sampleid_mapping_nested_samples_column(self, image_cyx):
        """sample specs may include nested element id selections."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type="shapes",
            sampleid={
                "test": {
                    "shapes": ["test_shapes"],
                    "column": "total_counts",
                }
            },
        )

        assert es.samples == ["test"]
        assert es.element_ids() == ["test_shapes"]
        idx_name = TargetSpec.from_value(key="total_counts", value=None)
        assert es.elements["test"]["shapes"]["test_shapes"]["column"] == {
            "total_counts": idx_name
        }

    def test_sampleid_mapping_nested_samples_element_column(self, image_cyx):
        """sample specs may include nested element id selections."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type="shapes",
            sampleid={
                "test": {
                    "shapes": {"test_shapes": {"column": "total_counts"}},
                }
            },
        )

        assert es.samples == ["test"]
        assert es.element_ids() == ["test_shapes"]
        idx_name = TargetSpec.from_value(key="total_counts", value=None)
        assert es.elements["test"]["shapes"]["test_shapes"]["column"] == {
            "total_counts": idx_name
        }


class TestElementHandlerSelectionViews:
    """Tests for sample and element query helpers."""

    def test_samples_should_return_none_sample_scope_when_no_sample(
        self, image_cyx
    ):
        """`samples` includes ``None`` when no concrete sample key exists."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type="images",
            sampleid=None,
            images_element_id="test_hires_image",
        )

        assert es.samples == [None]
        out = es.elements_by_sample()
        assert list(out.keys()) == [None]
        assert set(out[None]) == {"test_hires_image"}

    def test_samples_should_return_single_sample_as_list(self, image_cyx):
        """`samples` returns a list for a single selected sample."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type="images",
            sampleid="test",
            images_element_id="hires_image",
        )

        assert es.samples == ["test"]

    def test_samples_should_return_multiple_samples_as_list(self, image_cyx):
        """`samples` returns all selected sample keys as a list."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type="images",
            sampleid={"test": None, "nonexistent": None},
        )

        assert set(es.samples) == {"test", "nonexistent"}
        out = es.elements_by_sample()
        assert set(out.keys()) == {"test", "nonexistent"}
        assert set(out["test"]) == {"test_hires_image", "test_lowres_image"}
        assert out["nonexistent"] == []

    def test_element_ids_should_include_all_types_when_untyped(self, image_cyx):
        """`element_ids()` includes keys across all element types."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(data=sdata, element_type=None, sampleid="test")

        assert "test_hires_image" in es.element_ids()
        assert "test_lowres_image" in es.element_ids()
        assert "test_shapes" in es.element_ids()
        assert "test_rna" in es.element_ids()

    def test_element_ids_should_filter_to_active_type(self, image_cyx):
        """`element_ids()` returns only active `element_type` keys."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type="shapes",
            sampleid="test",
        )

        assert es.element_ids() == ["test_shapes"]

    def test_elements_by_sample_should_return_all_types_for_all_samples(
        self, image_cyx
    ):
        """`elements_by_sample()` groups all element keys by sample."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type=None,
            sampleid={"test": None, "nonexistent": None},
        )
        assert set(es.samples) == {"test", "nonexistent"}
        out = es.elements_by_sample()
        assert set(out.keys()) == {"test", "nonexistent"}
        assert set(out["test"]) == {
            "test_hires_image",
            "test_lowres_image",
            "test_shapes",
            "test_rna",
        }
        assert out["nonexistent"] == []

    def test_elements_by_sample_should_return_none_sample_scope(
        self, image_cyx
    ):
        """`elements_by_sample()` groups keys under the ``None`` sample."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type=None,
            sampleid=None,
            images_element_id="test_hires_image",
        )
        assert es.samples == [None]
        out = es.elements_by_sample()
        assert set(out.keys()) == {None}
        assert set(out[None]) == {"test_hires_image"}

    def test_elements_by_sample_should_filter_to_requested_sample(
        self, image_cyx
    ):
        """`elements_by_sample(sampleid=...)` filters by sample."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type="images",
            sampleid={"test": None, "nonexistent": None},
        )

        out = es.elements_by_sample(sampleid="test")
        assert list(out.keys()) == ["test"]
        assert set(out["test"]) == {"test_hires_image", "test_lowres_image"}

    def test_elements_by_sample_should_filter_to_requested_element_type(
        self, image_cyx
    ):
        """`elements_by_sample(element_type=...)` filters by type."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type=None,
            sampleid="test",
        )

        out = es.elements_by_sample(sampleid="test", element_type="shapes")
        assert out == {"test": ["test_shapes"]}

    def test_elements_by_sample_should_keep_empty_samples_when_type_given(
        self, image_cyx
    ):
        """Type-filtered output preserves samples with no matching keys."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type=None,
            sampleid={"test": None, "nonexistent": None},
        )

        out = es.elements_by_sample(element_type="images")
        assert set(out.keys()) == {"test", "nonexistent"}
        assert out["nonexistent"] == []
        assert set(out["test"]) == {"test_hires_image", "test_lowres_image"}

    def test_element_types_should_return_nonempty_element_types(
        self, image_cyx
    ):
        """`element_types` lists types with at least one matched element."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(data=sdata, element_type=None, sampleid="test")

        assert set(es.element_types) == {"images", "shapes", "tables"}

    def test_query_elements_should_filter_by_sample_type_and_id(
        self, image_cyx
    ):
        """`query_elements()` filters by sample, type, and element id."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(
            data=sdata,
            element_type=None,
            sampleid={"test": None, "nonexistent": None},
        )

        out = es.query_elements(
            sampleid="test",
            element_type="images",
            element_id="test_hires_image",
        )

        assert list(out.keys()) == ["test"]
        assert list(out["test"].keys()) == ["images"]
        assert list(out["test"]["images"].keys()) == ["test_hires_image"]

    def test_element_ids_should_filter_by_sample_and_type(self, image_cyx):
        """`element_ids()` returns flat ids for requested filters."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(data=sdata, element_type=None, sampleid="test")

        assert es.element_ids(sampleid="test", element_type="shapes") == [
            "test_shapes"
        ]

    def test_get_elements_should_return_flat_objects(self, image_cyx):
        """`get_elements()` returns a flat element-id/object mapping."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(data=sdata, element_type=None, sampleid="test")

        out = es.get_elements(element_type="images")

        assert set(out.keys()) == {"test_hires_image", "test_lowres_image"}
        assert out["test_hires_image"] is sdata["test_hires_image"]

    def test_get_elements_should_return_nested_objects_when_requested(
        self, image_cyx
    ):
        """`get_elements(flatten=False)` preserves nested element shape."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(data=sdata, element_type=None, sampleid="test")

        out = es.get_elements(element_type="shapes", flatten=False)

        assert list(out.keys()) == ["test"]
        assert out["test"]["shapes"]["test_shapes"] is sdata["test_shapes"]

    def test_get_elements_should_include_specs_when_requested(self, image_cyx):
        """`get_elements(include_specs=True)` returns object/spec records."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(data=sdata, element_type="shapes", sampleid="test")

        out = es.get_elements(include_specs=True)

        assert out["test_shapes"]["element"] is sdata["test_shapes"]
        assert (
            out["test_shapes"]["spec"]
            == es.elements["test"]["shapes"]["test_shapes"]
        )

    def test_get_element_should_return_one_matching_object(self, image_cyx):
        """`get_element()` returns the single object matching filters."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(data=sdata, element_type=None, sampleid="test")

        out = es.get_element(element_type="shapes")

        assert out is sdata["test_shapes"]

    def test_get_element_should_raise_when_no_elements_match(self, image_cyx):
        """`get_element()` raises when filters match no elements."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(data=sdata, element_type=None, sampleid="test")

        with pytest.raises(ValueError, match=r"No elements found"):
            es.get_element(element_id="missing")

    def test_get_element_should_raise_when_multiple_elements_match(
        self, image_cyx
    ):
        """`get_element()` raises when filters match multiple elements."""
        sdata = _dummy_sdata(image_cyx)
        es = ElementHandler(data=sdata, element_type=None, sampleid="test")

        with pytest.raises(ValueError, match=r"Multiple elements found"):
            es.get_element(element_type="images")


class TestAnnotatedElementHandlerInternals:
    """Tests for `AnnotatedElementHandler` internal normalization/validation."""

    @staticmethod
    def _make_handler_without_init(monkeypatch):
        # Bypass __init__ so we can test instance methods in isolation.
        monkeypatch.setattr(
            AnnotatedElementHandler,
            "__init__",
            lambda self, *a, **k: None,
        )
        return AnnotatedElementHandler()

    def test_validate_table_search_args_table_name(self, monkeypatch):
        """Table names parsing works correctly."""
        h = self._make_handler_without_init(monkeypatch)
        nrm = TargetSpecNormalizer()
        target_kwargs = nrm.normalize_one(
            {"a": {"table_name": "t1"}, "b": {"table_name": "t2"}},
            name="column",
        )
        with pytest.raises(ValueError, match=r"got multiple table names"):
            h._validate_table_name_consistency(["a", "b"], target_kwargs)

        target_kwargs = nrm.normalize_one({"a": {}, "b": {}}, name="column")
        table_name = h._validate_table_name_consistency(
            ["a", "b"], target_kwargs
        )
        assert table_name is None

        target_kwargs = nrm.normalize_one(
            {
                "col1": {"table_name": "T"},
                "col2": {"var_column": "v"},
            },
            name="column",
        )
        table_name = h._validate_table_name_consistency(
            ["col1", "col2"], target_kwargs
        )
        assert table_name == "T"


class TestAnnotatedElementHandlerShapes:
    """Tests for `AnnotatedElementHandler` shape annotation behavior."""

    @parametrize_with_names("table_name", [None, "test_rna", "nonexistent"])
    @parametrize_with_names(
        "column", [None, "total_counts", "nonexistent_column"]
    )
    def test_shapes(self, image_cyx, table_name, column):
        """AnnotatedElementHandler resolves shapes/table columns as expected."""
        sdata = _dummy_sdata(image_cyx)
        in_column = column
        if column is not None and table_name is not None:
            in_column = {column: {"table_name": table_name}}

        kwargs = {
            "data": sdata,
            "sampleid": "test",
            "shapes_element_id": "shapes",
            "column": in_column,
        }
        if column is None:
            aeh = AnnotatedElementHandler(**kwargs)
            assert list(aeh.elements["test"]["shapes"].keys()) == [
                "test_shapes"
            ]
            idx_name = sdata["test_shapes"].index.names[0]
            assert list(
                aeh.elements["test"]["shapes"]["test_shapes"]["column"].keys()
            ) == [idx_name]
            assert aeh.elements["test"]["shapes"]["test_shapes"]["groups"] == {}
        elif table_name == "nonexistent":
            with pytest.raises(
                ValueError,
                match=r"Could not find any matching elements for",
            ):
                AnnotatedElementHandler(**kwargs)
        elif column == "total_counts" and table_name in (None, "test_rna"):
            aeh = AnnotatedElementHandler(**kwargs)
            assert list(aeh.elements["test"]["shapes"].keys()) == [
                "test_shapes"
            ]
            idx_name = TargetSpec.from_value(
                key=column, value={"table_name": "test_rna"}
            )
            assert aeh.elements["test"]["shapes"]["test_shapes"]["column"] == {
                "total_counts": idx_name
            }
            assert aeh.elements["test"]["shapes"]["test_shapes"]["groups"] == {}
        else:
            with pytest.raises(ValueError, match=r"No tables found.*"):
                AnnotatedElementHandler(**kwargs)

    def test_shapes_no_sampleid(self, image_cyx):
        """When sampleid is None, exact shapes key can be provided."""
        sdata = _dummy_sdata(image_cyx)
        sdata["test_spots"] = sdata["test_shapes"].copy()
        kwargs = {
            "data": sdata,
            "sampleid": None,
            "shapes_element_id": "test_shapes",
            "column": {"total_counts": {"table_name": "test_rna"}},
        }
        aeh = AnnotatedElementHandler(**kwargs)
        assert list(aeh.elements[None]["shapes"].keys()) == ["test_shapes"]
        idx_name = TargetSpec.from_value(
            key="total_counts", value={"table_name": "test_rna"}
        )
        assert aeh.elements[None]["shapes"]["test_shapes"]["column"] == {
            "total_counts": idx_name
        }
        assert aeh.elements[None]["shapes"]["test_shapes"]["groups"] == {}

    def test_invalid_element_type(self, image_cyx):
        """AnnotatedElementHandler rejects unsupported element types."""
        sdata = _dummy_sdata(image_cyx)
        with pytest.raises(
            ValueError, match=r"must be either 'shapes' or 'points'"
        ):
            AnnotatedElementHandler(
                data=sdata,
                sampleid="test",
                shapes_element_id="shapes",
                element_type="images",
            )

    def test_sample_mapping_column(self, image_cyx):
        """Sample mapping specs should populate per-element column filters."""
        sdata = _dummy_sdata(image_cyx)
        aeh = AnnotatedElementHandler(
            data=sdata,
            sampleid={
                "test": {
                    "shapes": ["shapes"],
                    "column": "total_counts",
                }
            },
            element_type="shapes",
        )
        assert aeh.element_ids() == ["test_shapes"]
        idx_name = TargetSpec.from_value(
            key="total_counts", value={"table_name": "test_rna"}
        )
        assert aeh.elements["test"]["shapes"]["test_shapes"]["column"] == {
            "total_counts": idx_name
        }

    def test_element_mapping_column(self, image_cyx):
        """Element mapping specs should populate per-element column filters."""
        sdata = _dummy_sdata(image_cyx)
        aeh = AnnotatedElementHandler(
            data=sdata,
            sampleid="test",
            shapes_element_id={
                "shapes": {
                    "column": "total_counts",
                }
            },
            element_type="shapes",
        )
        assert aeh.element_ids() == ["test_shapes"]
        idx_name = TargetSpec.from_value(
            key="total_counts", value={"table_name": "test_rna"}
        )
        assert aeh.elements["test"]["shapes"]["test_shapes"]["column"] == {
            "total_counts": idx_name
        }

    def test_top_level_list_column(self, image_cyx):
        """Top-level list column input should remain supported."""
        sdata = _dummy_sdata(image_cyx)
        aeh = AnnotatedElementHandler(
            data=sdata,
            sampleid="test",
            shapes_element_id="shapes",
            column=["total_counts"],
            element_type="shapes",
        )
        assert aeh.element_ids() == ["test_shapes"]
        idx_name = TargetSpec.from_value(
            key="total_counts", value={"table_name": "test_rna"}
        )
        assert aeh.elements["test"]["shapes"]["test_shapes"]["column"] == {
            "total_counts": idx_name
        }
