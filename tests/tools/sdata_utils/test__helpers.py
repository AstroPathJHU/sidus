"""tests for sdata_utlils"""

import pytest
from spatialdata.transformations import set_transformation, Identity

from sidus import io
from sidus.logging.exceptions import ElementLookupError
from sidus.tools.sdata_utils._accessors import (
    ElementHandler,
    AnnotatedElementHandler,
)

from ..._helpers_tests import load_rna_sdata, preprocessed_sample

# pylint: disable=protected-access
# pylint: disable=no-value-for-parameter


@pytest.mark.parametrize("sampleid", [None, "pt15", "nonexistent"])
@pytest.mark.parametrize("table_name", [None, "pt15_rna", "nonexistent"])
@pytest.mark.parametrize("column", [None, "nonexistent_column", "total_counts"])
@pytest.mark.parametrize("element_type", ["tables", None])
def test_elementhandler_tables(
    sampleid_pt15, datafiles, sampleid, table_name, column, element_type
):
    """
    ElementHandler should find table names when given sampleid and table_name.
    """
    sdata = preprocessed_sample(sampleid_pt15, datafiles, dummy_copy=True)
    kwargs = {
        "data": sdata,
        "element_type": element_type,
        "sampleid": sampleid,
        "table_name": table_name,
        "column": column,
    }
    #
    if table_name == "nonexistent":
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for"
        ):
            ElementHandler(**kwargs)

    elif (table_name == "pt15_rna" or sampleid == "pt15") and column in (
        None,
        "total_counts",
    ):
        es = ElementHandler(**kwargs)
        assert len(es.edata.tables) == 1
        assert "pt15_rna" == list(es.edata.tables.keys())[0]
    elif (
        table_name == "pt15_rna" or sampleid == "pt15"
    ) and column == "nonexistent_column":
        with pytest.raises(
            ValueError, match=r"Column 'nonexistent_column' & var column.*"
        ):
            ElementHandler(**kwargs)
    elif element_type is None:
        es = ElementHandler(**kwargs)
        assert len(es.edata.tables) == 0

    else:
        with pytest.raises(
            ElementLookupError, match=r"No tables found for requested ids.*"
        ):
            ElementHandler(**kwargs)


@pytest.mark.parametrize("sampleid", [None, "pt15", "nonexistent"])
@pytest.mark.parametrize(
    "images_element_id",
    [None, "pt15_hires_image", "hires_image", "nonexistent"],
)
def test_elementhandler_images(
    sampleid_pt15, datafiles, sampleid, images_element_id
):
    """
    Requesting images for a non-existent sampleid should raise.
    """
    sdata = load_rna_sdata(sampleid_pt15, datafiles)
    #
    kwargs = {
        "data": sdata,
        "element_type": "images",
        "sampleid": sampleid,
        "images_element_id": images_element_id,
    }
    #
    if (images_element_id == "hires_image" and sampleid == "nonexistent") or (
        images_element_id == "nonexistent"
    ):
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for.*"
        ):
            ElementHandler(**kwargs)
    elif images_element_id is None and sampleid in (None, "nonexistent"):
        with pytest.raises(
            ElementLookupError, match=r"No images found for requested ids.*"
        ):
            ElementHandler(**kwargs)
    elif images_element_id is not None:
        es = ElementHandler(**kwargs)
        assert len(es.edata.images) == 1
        assert list(es.edata.images.keys())[0] == "pt15_hires_image"
    else:
        es = ElementHandler(**kwargs)
        assert len(es.edata.images) == 2
        assert list(es.edata.images.keys())[0] == "pt15_hires_image"
        assert list(es.edata.images.keys())[1] == "pt15_lowres_image"


def test_elementhandler_shapes(datafiles):
    """
    Providing a list of shape element ids should return a dict mapping those
    keys to the corresponding shape objects from the SpatialData.
    """
    spatialproject = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    spatialproject["pt14_spots"] = spatialproject["pt15_spots"].copy()
    #
    keys_to_request = ["pt15_spots", "pt14_spots"]
    es = ElementHandler(
        data=spatialproject,
        shapes_element_id=keys_to_request,
        element_type="shapes",
    )
    assert set(es.edata.shapes.keys()) == set(keys_to_request)
    for k, v in es.edata.shapes.items():
        # ensure the returned object matches what's stored in the SpatialData
        assert v is spatialproject[k]
    #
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


def _make_handler_without_init(monkeypatch):
    # Bypass __init__ so we can test instance methods in isolation.
    monkeypatch.setattr(
        AnnotatedElementHandler, "__init__", lambda self, *a, **k: None
    )
    return AnnotatedElementHandler()


def test_normalize_target_specs(monkeypatch):
    """
    Test that string, mapping, and list inputs are normalized to expected.
    """
    h = _make_handler_without_init(monkeypatch)

    # string input -> single-entry list with empty kwargs
    out = h._normalize_target_specs("colA", "column")
    assert out == [{"colA": {}}]

    # mapping input with various value types
    mapping_in = {"colB": "val", "colC": ["a", "b"], "colD": None}
    out = h._normalize_target_specs(mapping_in, "column")
    # mapping values that are str/list become {"vals": ...}, None becomes {}
    assert isinstance(out, list) and len(out) == 1
    norm = out[0]
    assert norm["colB"] == {"vals": "val"}
    assert norm["colC"] == {"vals": ["a", "b"]}
    assert norm["colD"] == {}

    # list of mixed strings and mappings
    list_in = ["colX", {"colY": None}]
    out = h._normalize_target_specs(list_in, "groups")
    assert out == [{"colX": {}}, {"colY": {}}]


def test_normalize_target_specs_invalid_type(monkeypatch):
    """Input must be string, mapping, list/tuple, or None."""
    h = _make_handler_without_init(monkeypatch)
    with pytest.raises(
        ValueError,
        match=r"`column` input must be a string, mapping, list, tuple,.*",
    ):
        h._normalize_target_specs(123, "column")


def test_normalize_single_spec_mapping_invalid_value(monkeypatch):
    """Mapping values must be mappings, strings, lists/tuples, or None."""
    h = _make_handler_without_init(monkeypatch)
    bad = {"col": 32.5}
    with pytest.raises(
        ValueError,
        match=r"`name` mapping values must be mappings, strings, int,.*",
    ):
        h._normalize_single_spec_mapping(bad, "name")


def test_validate_table_search_args_table_name(monkeypatch):
    """Test that table names parsing works correctly."""
    h = _make_handler_without_init(monkeypatch)

    # multiple different table_name values should raise
    target_kwargs = {"a": {"table_name": "t1"}, "b": {"table_name": "t2"}}
    with pytest.raises(ValueError, match=r"got multiple table names"):
        h._validate_table_search_args(["a", "b"], target_kwargs)

    # no table_name provided -> table_name is None, var_column list of Nones
    target_kwargs = {"a": {}, "b": {}}
    table_name, var_column = h._validate_table_search_args(
        ["a", "b"], target_kwargs
    )
    assert table_name is None
    assert var_column == [None, None]

    # single table_name provided -> returned and var_column extracted
    target_kwargs = {"col1": {"table_name": "T"}, "col2": {"var_column": "v"}}
    table_name, var_column = h._validate_table_search_args(
        ["col1", "col2"], target_kwargs
    )
    assert table_name == "T"
    assert var_column == [None, "v"]


@pytest.mark.parametrize("table_name", [None, "pt15_rna", "nonexistent"])
@pytest.mark.parametrize("column", [None, "total_counts", "nonexistent_column"])
def test_annotatedelementhandler_shapes(
    sampleid_pt15, datafiles, table_name, column
):
    """
    ElementHandler should find table names when given sampleid and table_name.
    """
    sdata = preprocessed_sample(sampleid_pt15, datafiles, dummy_copy=True)
    in_column = column
    if column is not None and table_name is not None:
        in_column = {column: {"table_name": table_name}}
    #
    kwargs = {
        "data": sdata,
        "sampleid": sampleid_pt15,
        "shapes_element_id": "spots",
        "column": in_column,
    }
    #
    if column is None:
        aeh = AnnotatedElementHandler(**kwargs)
        assert list(aeh.element_filters.keys()) == ["pt15_spots"]
        idx_name = sdata["pt15_spots"].index.names[0]
        assert aeh.element_filters["pt15_spots"]["column"] == {idx_name: {}}
        assert aeh.element_filters["pt15_spots"]["groups"] == {}
    elif table_name == "nonexistent":
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for"
        ):
            AnnotatedElementHandler(**kwargs)
    elif column == "total_counts" and table_name in (None, "pt15_rna"):
        aeh = AnnotatedElementHandler(**kwargs)
        assert list(aeh.element_filters.keys()) == ["pt15_spots"]
        idx_name = {column: {"table_name": "pt15_rna"}}
        assert aeh.element_filters["pt15_spots"]["column"] == idx_name
        assert aeh.element_filters["pt15_spots"]["groups"] == {}
    elif column == "nonexistent_column" and table_name in (None, "pt15_rna"):
        with pytest.raises(
            ValueError, match=r"Column 'nonexistent_column' & var column.*"
        ):
            AnnotatedElementHandler(**kwargs)
    else:
        with pytest.raises(
            ElementLookupError, match=r"No tables found for requested ids.*"
        ):
            AnnotatedElementHandler(**kwargs)


def test_annotatedelementhandler_shapes_no_sampleid(sampleid_pt15, datafiles):
    """
    ElementHandler should find table names when given sampleid and table_name.
    """
    sdata = preprocessed_sample(sampleid_pt15, datafiles)
    sdata["pt14_spots"] = sdata["pt15_spots"].copy()
    #
    kwargs = {
        "data": sdata,
        "sampleid": None,
        "shapes_element_id": "pt15_spots",
        "column": "total_counts",
    }
    #
    aeh = AnnotatedElementHandler(**kwargs)
    assert list(aeh.element_filters.keys()) == ["pt15_spots"]
    #
    idx_name = {"total_counts": {"table_name": "pt15_rna"}}
    assert aeh.element_filters["pt15_spots"]["column"] == idx_name
    assert aeh.element_filters["pt15_spots"]["groups"] == {}
