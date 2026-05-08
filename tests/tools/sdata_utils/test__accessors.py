"""tests for sdata_utlils"""

import pytest
import dask.dataframe as dd
from anndata import AnnData
from geopandas import GeoDataFrame
from spatialdata.transformations import set_transformation, Identity
from xarray import DataArray, DataTree

from sidus import io
from sidus.logging.exceptions import ElementLookupError
from sidus.tools.sdata_utils._accessors import (
    ElementHandler,
    AnnotatedElementHandler,
)

from ..._helpers_tests import (
    load_rna_sdata,
    preprocessed_sample,
    create_astropath_sample,
    parametrize_with_names,
)

# pylint: disable=protected-access
# pylint: disable=no-value-for-parameter


class TestElementHandler:
    """Tests for `ElementHandler`."""

    @parametrize_with_names("element_type", (None, "images"))
    def test_direct_xarray_image(self, sampleid_pt15, datafiles, element_type):
        """`data` can be an xarray image element (DataArray/DataTree)."""
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
        image = next(iter(sdata.images.values()))
        assert isinstance(image, (DataArray, DataTree))

        # element_type explicitly provided
        es = ElementHandler(data=image, element_type=element_type)
        assert list(es.sdata.images.keys()) == ["images_0"]
        assert es.sdata.images["images_0"] is image
        assert es.elements == ["images_0"]

    @parametrize_with_names("element_type", (None, "shapes"))
    def test_direct_geodataframe_shapes(
        self, sampleid_pt15, datafiles, element_type
    ):
        """`data` can be a GeoDataFrame shapes element."""
        sdata = preprocessed_sample(sampleid_pt15, datafiles)
        shapes = next(iter(sdata.shapes.values()))
        assert isinstance(shapes, GeoDataFrame)

        es = ElementHandler(data=shapes, element_type=element_type)
        assert list(es.sdata.shapes.keys()) == ["shapes_0"]
        assert es.sdata.shapes["shapes_0"] is shapes
        assert es.elements == ["shapes_0"]

    @parametrize_with_names("element_type", (None, "tables"))
    def test_direct_anndata_table(self, sampleid_pt15, datafiles, element_type):
        """`data` can be an AnnData table element."""
        sdata = preprocessed_sample(sampleid_pt15, datafiles)
        table = next(iter(sdata.tables.values()))
        assert isinstance(table, AnnData)

        es = ElementHandler(data=table, element_type=element_type)
        assert list(es.sdata.tables.keys()) == ["tables_0"]
        assert es.sdata.tables["tables_0"] is table
        assert es.elements == ["tables_0"]

    @parametrize_with_names("element_type", (None, "points"))
    def test_direct_dask_dataframe_points(self, tmp_path, element_type):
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
        assert es.elements == ["points_0"]

    @parametrize_with_names("sampleid", [None, "pt15", "nonexistent"])
    @parametrize_with_names("table_name", [None, "pt15_rna"])
    @parametrize_with_names(
        "column", [None, "nonexistent_column", "total_counts"]
    )
    def test_tables_element_type_tables(
        self,
        sampleid_pt15,
        datafiles,
        sampleid,
        table_name,
        column,
    ):
        """ElementHandler should find table names with sampleid/table_name."""
        sdata = preprocessed_sample(sampleid_pt15, datafiles, dummy_copy=True)
        kwargs = {
            "data": sdata,
            "element_type": "tables",
            "sampleid": sampleid,
            "table_name": table_name,
            "column": column,
        }
        #
        if (
            table_name is None and sampleid in (None, "nonexistent")
        ) or column == "nonexistent_column":
            with pytest.raises(
                ElementLookupError, match=r"No tables found for requested ids.*"
            ):
                ElementHandler(**kwargs)
        else:
            es = ElementHandler(**kwargs)
            elements = es.selected_elements["tables"]
            assert elements == es.elements
            assert len(elements) == 1
            assert "pt15_rna" in elements

    @parametrize_with_names("sampleid", [None, "pt15", "nonexistent"])
    @parametrize_with_names("table_name", [None, "pt15_rna"])
    @parametrize_with_names(
        "column", [None, "nonexistent_column", "total_counts"]
    )
    def test_tables_element_type_none(
        self,
        sampleid_pt15,
        datafiles,
        sampleid,
        table_name,
        column,
    ):
        """ElementHandler should find table names with sampleid/table_name."""
        sdata = preprocessed_sample(sampleid_pt15, datafiles, dummy_copy=True)
        kwargs = {
            "data": sdata,
            "element_type": None,
            "sampleid": sampleid,
            "table_name": table_name,
            "column": column,
        }
        #
        es = ElementHandler(**kwargs)
        elements = es.selected_elements["tables"]
        n_elements = len(elements)
        #
        if (
            table_name is None and sampleid in (None, "nonexistent")
        ) or column == "nonexistent_column":
            assert n_elements == 0
        else:
            assert n_elements == 1
            assert "pt15_rna" in elements

    @parametrize_with_names("sampleid", [None, "pt15", "nonexistent"])
    @parametrize_with_names(
        "column", [None, "nonexistent_column", "total_counts"]
    )
    @parametrize_with_names("element_type", ["tables", None])
    def test_tables_input_table_name_error(
        self,
        sampleid_pt15,
        datafiles,
        sampleid,
        column,
        element_type,
    ):
        """ElementHandler should find table names with sampleid/table_name."""
        sdata = preprocessed_sample(sampleid_pt15, datafiles, dummy_copy=True)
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

    @parametrize_with_names("sampleid", [None, "pt15", "nonexistent"])
    @parametrize_with_names(
        "images_element_id",
        [None, "pt15_hires_image", "hires_image", "nonexistent"],
    )
    def test_images(
        self, sampleid_pt15, datafiles, sampleid, images_element_id
    ):
        """Requesting images for a non-existent sampleid should raise."""
        sdata = load_rna_sdata(sampleid_pt15, datafiles)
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
            with pytest.raises(
                ElementLookupError,
                match=r"No images found for requested ids.*",
            ):
                ElementHandler(**kwargs)
        elif images_element_id is not None:
            es = ElementHandler(**kwargs)
            assert len(es.elements) == 1
            assert es.elements[0] == "pt15_hires_image"
        else:
            es = ElementHandler(**kwargs)
            assert len(es.elements) == 2
            assert list(es.elements)[0] == "pt15_hires_image"
            assert list(es.elements)[1] == "pt15_lowres_image"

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
        assert set(es.elements) == set(keys_to_request)
        for k in es.elements:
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

    def test_normalize_target_specs(self, monkeypatch):
        """String/mapping/list inputs are normalized to expected form."""
        h = self._make_handler_without_init(monkeypatch)

        out = h._normalize_target_specs("colA", "column")
        assert out == [{"colA": {}}]

        mapping_in = {"colB": "val", "colC": ["a", "b"], "colD": None}
        out = h._normalize_target_specs(mapping_in, "column")
        assert isinstance(out, list) and len(out) == 1
        norm = out[0]
        assert norm["colB"] == {"vals": "val"}
        assert norm["colC"] == {"vals": ["a", "b"]}
        assert norm["colD"] == {}

        list_in = ["colX", {"colY": None}]
        out = h._normalize_target_specs(list_in, "groups")
        assert out == [{"colX": {}}, {"colY": {}}]

    def test_normalize_target_specs_invalid_type(self, monkeypatch):
        """Input must be string, mapping, list/tuple, or None."""
        h = self._make_handler_without_init(monkeypatch)
        with pytest.raises(
            ValueError,
            match=r"`column` input must be a string, mapping, list, tuple,.*",
        ):
            h._normalize_target_specs(123, "column")

    def test_normalize_single_spec_mapping_invalid_value(self, monkeypatch):
        """Mapping values must be mappings, strings, lists/tuples, or None."""
        h = self._make_handler_without_init(monkeypatch)
        bad = {"col": 32.5}
        with pytest.raises(
            ValueError,
            match=r"`name` mapping values must be mappings, strings, int,.*",
        ):
            h._normalize_single_spec_mapping(bad, "name")

    def test_validate_table_search_args_table_name(self, monkeypatch):
        """Table names parsing works correctly."""
        h = self._make_handler_without_init(monkeypatch)

        target_kwargs = {"a": {"table_name": "t1"}, "b": {"table_name": "t2"}}
        with pytest.raises(ValueError, match=r"got multiple table names"):
            h._validate_table_search_args(["a", "b"], target_kwargs)

        target_kwargs = {"a": {}, "b": {}}
        table_name, var_column = h._validate_table_search_args(
            ["a", "b"], target_kwargs
        )
        assert table_name is None
        assert var_column == [None, None]

        target_kwargs = {
            "col1": {"table_name": "T"},
            "col2": {"var_column": "v"},
        }
        table_name, var_column = h._validate_table_search_args(
            ["col1", "col2"], target_kwargs
        )
        assert table_name == "T"
        assert var_column == [None, "v"]


class TestAnnotatedElementHandlerShapes:
    """Tests for `AnnotatedElementHandler` shape annotation behavior."""

    @parametrize_with_names("table_name", [None, "pt15_rna", "nonexistent"])
    @parametrize_with_names(
        "column", [None, "total_counts", "nonexistent_column"]
    )
    def test_annotatedelementhandler_shapes(
        self, sampleid_pt15, datafiles, table_name, column
    ):
        """AnnotatedElementHandler resolves shapes/table columns as expected."""
        sdata = preprocessed_sample(sampleid_pt15, datafiles, dummy_copy=True)
        in_column = column
        if column is not None and table_name is not None:
            in_column = {column: {"table_name": table_name}}

        kwargs = {
            "data": sdata,
            "sampleid": sampleid_pt15,
            "shapes_element_id": "spots",
            "column": in_column,
        }
        if column is None:
            aeh = AnnotatedElementHandler(**kwargs)
            assert list(aeh.element_filters.keys()) == ["pt15_spots"]
            idx_name = sdata["pt15_spots"].index.names[0]
            assert aeh.element_filters["pt15_spots"]["column"] == {idx_name: {}}
            assert aeh.element_filters["pt15_spots"]["groups"] == {}
        elif table_name == "nonexistent":
            with pytest.raises(
                ValueError,
                match=r"Could not find any matching elements for",
            ):
                AnnotatedElementHandler(**kwargs)
        elif column == "total_counts" and table_name in (None, "pt15_rna"):
            aeh = AnnotatedElementHandler(**kwargs)
            assert list(aeh.element_filters.keys()) == ["pt15_spots"]
            idx_name = {column: {"table_name": "pt15_rna"}}
            assert aeh.element_filters["pt15_spots"]["column"] == idx_name
            assert aeh.element_filters["pt15_spots"]["groups"] == {}
        else:
            with pytest.raises(
                ElementLookupError,
                match=r"No tables found for requested ids.*",
            ):
                AnnotatedElementHandler(**kwargs)

    def test_annotatedelementhandler_shapes_no_sampleid(
        self, sampleid_pt15, datafiles
    ):
        """When sampleid is None, exact shapes key can be provided."""
        sdata = preprocessed_sample(sampleid_pt15, datafiles)
        sdata["pt14_spots"] = sdata["pt15_spots"].copy()
        kwargs = {
            "data": sdata,
            "sampleid": None,
            "shapes_element_id": "pt15_spots",
            "column": "total_counts",
        }
        aeh = AnnotatedElementHandler(**kwargs)
        assert list(aeh.element_filters.keys()) == ["pt15_spots"]
        idx_name = {"total_counts": {"table_name": "pt15_rna"}}
        assert aeh.element_filters["pt15_spots"]["column"] == idx_name
        assert aeh.element_filters["pt15_spots"]["groups"] == {}
