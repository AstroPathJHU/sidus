"""Tests for transformation, coordinate system, and bounding box utilities."""

import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from shapely.geometry import box
from spatialdata import SpatialData
from spatialdata.transformations import Identity, Scale, get_transformation

from sidus.logging.exceptions import BBoxInputError, CoordinateSystemError
from sidus.utils import _spatial as sp
from sidus.utils._images import ImageProperties
from sidus.utils._spatial import (
    BBox,
    _get_bbox_edges,
    _validate_coordinate_system,
    _validate_coordinate_system_consistency,
    _validate_transform_attrs,
    _validate_transforms,
    bbox_from_points_model,
    bbox_from_shapes_model,
)


class TestValidateTransformAttrs:
    """Tests for `_validate_transform_attrs`."""

    @pytest.mark.parametrize("element", [None, AnnData()], ids=["none", "anndata"])
    def test_passes_through_when_element_is_anndata_or_none(self, element):
        """AnnData and None elements carry no transforms and pass through without raising."""
        _validate_transform_attrs(element)

    def test_adds_global_identity_when_element_has_no_transforms(self, cell_shapes):
        """An element without any transforms attr gains a `global` Identity."""
        del cell_shapes.attrs["transform"]
        _validate_transform_attrs(cell_shapes)
        assert isinstance(get_transformation(cell_shapes, "global"), Identity)

    def test_adds_named_identity_when_system_missing(self, cell_shapes):
        """A missing named coordinate system is added as Identity, keeping existing ones."""
        _validate_transform_attrs(cell_shapes, coordinate_system="other")
        transforms = get_transformation(cell_shapes, get_all=True)
        assert set(transforms) == {"global", "other"}
        assert isinstance(transforms["other"], Identity)

    def test_keeps_existing_transform_when_system_present(self, cell_shapes):
        """An already-present coordinate system is not overwritten."""
        scale = Scale([2.0, 2.0], axes=("y", "x"))
        cell_shapes.attrs["transform"] = {"global": scale}
        _validate_transform_attrs(cell_shapes, coordinate_system="global")
        assert get_transformation(cell_shapes, "global") is scale


class TestValidateCoordinateSystemConsistency:
    """Tests for `_validate_coordinate_system_consistency`."""

    @pytest.fixture
    def pair(self, request, cell_shapes):
        """Shapes ``a`` and ``b``, each holding an Identity in the systems its param lists."""
        elements = {}
        for name, systems in zip("ab", request.param, strict=True):
            elements[name] = cell_shapes.copy()
            elements[name].attrs["transform"] = {cs: Identity() for cs in systems}
        return SpatialData.init_from_elements(elements)

    @pytest.mark.parametrize("pair", [[["cs1"], ["cs1", "cs2"]]], indirect=True)
    def test_resolves_common_system_when_requested_or_found(self, pair):
        """A common system is returned when named or found (``True``); ``False`` gives None."""
        results = [
            _validate_coordinate_system_consistency(pair, ["a", "b"], coordinate_system=cs)
            for cs in ("cs1", True, False)
        ]
        assert results == ["cs1", "cs1", None]

    @pytest.mark.parametrize("pair", [[["cs1"], ["cs2"]]], indirect=True)
    def test_raises_when_no_system_common_to_all(self, pair):
        """A system missing from one element raises, whether requested or searched for."""
        with pytest.raises(CoordinateSystemError, match="All elements must have"):
            _validate_coordinate_system_consistency(pair, ["a", "b"], coordinate_system="cs1")
        with pytest.raises(CoordinateSystemError, match="No common coordinate system"):
            _validate_coordinate_system_consistency(pair, ["a", "b"])

    @pytest.mark.parametrize("pair", [[["global", "cs1"], ["global", "cs1"]]], indirect=True)
    def test_prefers_global_when_several_systems_common(self, pair):
        """`global` is preferred among multiple common coordinate systems."""
        assert _validate_coordinate_system_consistency(pair, ["a", "b"]) == "global"

    def test_scans_non_table_elements_when_elements_none(self, sdata_image):
        """`elements=None` scans images, labels, shapes, and points, not tables."""
        assert _validate_coordinate_system_consistency(sdata_image, None) == "global"

    @pytest.mark.parametrize("pair", [[["cs_a", "cs_b"], ["cs_a", "cs_b"]]], indirect=True)
    def test_returns_list_when_several_non_global_systems_common(self, pair):
        """Multiple shared, non-`global` coordinate systems return a list of them."""
        result = _validate_coordinate_system_consistency(pair, ["a", "b"])
        assert sorted(result) == ["cs_a", "cs_b"]


class TestValidateCoordinateSystem:
    """Tests for `_validate_coordinate_system`."""

    def test_returns_none_when_element_none(self):
        """A None element returns None without inspecting transforms."""
        assert _validate_coordinate_system(None) is None

    @pytest.mark.parametrize(
        ("systems", "expected"),
        [([], None), (["foo"], "foo"), (["foo", "global"], "global")],
        ids=["none", "single", "global-preferred"],
    )
    def test_resolves_system_when_none_one_or_global(self, cell_shapes, systems, expected):
        """No system gives None, a single one is returned, and `global` wins among several."""
        cell_shapes.attrs["transform"] = {cs: Identity() for cs in systems}
        assert _validate_coordinate_system(cell_shapes) == expected

    def test_prefers_first_identity_when_no_global(self, cell_shapes):
        """The first coordinate system with an Identity transform wins over Scale."""
        scale = Scale([2.0, 2.0], axes=("y", "x"))
        cell_shapes.attrs["transform"] = {"a": scale, "b": Identity()}
        assert _validate_coordinate_system(cell_shapes) == "b"

    def test_falls_back_to_first_system_when_no_global_or_identity(self, cell_shapes):
        """With no `global` and no Identity, the first coordinate system is used."""
        scale = Scale([2.0, 2.0], axes=("y", "x"))
        cell_shapes.attrs["transform"] = {"a": scale, "b": scale}
        assert _validate_coordinate_system(cell_shapes) == "a"

    def test_raises_when_requested_system_missing(self, cell_shapes):
        """An explicit coordinate system absent from the element raises."""
        with pytest.raises(CoordinateSystemError, match="element of type"):
            _validate_coordinate_system(cell_shapes, coordinate_system="missing")


class TestValidateTransforms:
    """Tests for `_validate_transforms`."""

    def test_resolves_stored_transform_when_system_named(self, cell_shapes):
        """A named system resolves to its stored transform; none named raises, no fallback."""
        scale = Scale([2.0, 2.0], axes=("y", "x"))
        cell_shapes.attrs["transform"] = {"global": scale}
        assert _validate_transforms(cell_shapes, coordinate_system="global") is scale
        with pytest.raises(ValueError, match="transform or coordinate system"):
            _validate_transforms(cell_shapes, coordinate_system=None, transforms=None)

    def test_passes_transform_through_when_given_explicitly(self, cell_shapes):
        """An explicit BaseTransformation is returned as is; any other type raises."""
        identity = Identity()
        assert _validate_transforms(cell_shapes, transforms=identity) is identity
        with pytest.raises(TypeError, match="Unsupported transform type"):
            _validate_transforms(cell_shapes, transforms=np.eye(3))


class TestBBoxFromDict:
    """Tests for `BBox.from_dict`."""

    @pytest.mark.parametrize(
        ("bbox", "expected"),
        [
            ({"x": (3, 4), "y": (1, 2)}, (1, 2, 3, 4)),
            ({"x": (3, 4), "y": (1, 2), "z": (5, 6)}, (1, 2, 3, 4, 5, 6)),
            ({"ymin": 1, "ymax": 2, "xmin": 3, "xmax": 4}, (1, 2, 3, 4)),
        ],
        ids=["x-y", "x-y-z", "min-max"],
    )
    def test_bounds_map_by_key_when_key_form_varies(self, bbox, expected):
        """The x/y, x/y/z, and explicit min/max key forms map onto the BBox fields."""
        assert BBox.from_dict(bbox) == BBox(*expected)


class TestBBoxFromSequence:
    """Tests for `BBox.from_sequence`."""

    @pytest.mark.parametrize(
        ("bbox", "expected"),
        [((1, 2, 3, 4), (1, 2, 3, 4, None, None)), ((1, 2, 3, 4, 5, 6), (1, 2, 3, 4, 5, 6))],
        ids=["four", "six"],
    )
    def test_fields_map_positionally_when_length_four_or_six(self, bbox, expected):
        """4- and 6-element flat sequences map positionally onto BBox fields."""
        assert BBox.from_sequence(bbox) == expected

    def test_raises_when_length_not_four_or_six(self):
        """A sequence with neither 4 nor 6 elements raises ValueError."""
        with pytest.raises(ValueError, match="Must have 4 or 6 elements"):
            BBox.from_sequence((0.0, 1.0, 2.0))


class TestBBoxFromInput:
    """Tests for `BBox.from_input`."""

    def test_returns_same_bbox_when_given_bbox(self):
        """An existing BBox instance is returned unchanged."""
        bbox = BBox(0.0, 20.0, 0.0, 10.0)
        assert BBox.from_input(bbox) is bbox

    @pytest.mark.parametrize(
        ("bbox", "parser"),
        [({"x": (3, 4), "y": (1, 2)}, BBox.from_dict), ([1, 2, 3, 4], BBox.from_sequence)],
        ids=["dict", "list"],
    )
    def test_delegates_to_parser_when_dict_or_list(self, bbox, parser):
        """A dict input delegates to `from_dict` and a list to `from_sequence`."""
        assert BBox.from_input(bbox) == parser(bbox)

    def test_returns_none_when_input_none(self):
        """A None input returns None."""
        assert BBox.from_input(None) is None

    def test_raises_when_input_type_unsupported(self):
        """An unsupported input type raises TypeError."""
        with pytest.raises(TypeError, match="Invalid bbox input"):
            BBox.from_input(5)

    @pytest.mark.parametrize(
        ("build", "bounds"),
        [
            pytest.param(dict, {"y": (2, 1), "x": (3, 4), "z": (5, 6)}, id="axes-y"),
            pytest.param(dict, {"y": (1, 2), "x": (4, 3), "z": (5, 6)}, id="axes-x"),
            pytest.param(dict, {"y": (1, 2), "x": (3, 4), "z": (6, 5)}, id="axes-z"),
            pytest.param(dict, {"ymin": 2, "ymax": 1, "xmin": 3, "xmax": 4}, id="min-max-y"),
            pytest.param(dict, {"ymin": 1, "ymax": 2, "xmin": 4, "xmax": 3}, id="min-max-x"),
            pytest.param(dict, {"zmin": 6, "zmax": 5}, id="min-max-z"),
            pytest.param(tuple, (2, 1, 3, 4), id="sequence-y"),
            pytest.param(list, (1, 2, 4, 3), id="sequence-x"),
            pytest.param(tuple, (1, 2, 3, 4, 6, 5), id="sequence-z"),
            pytest.param(BBox.from_sequence, (2, 1, 3, 4), id="instance-y"),
            pytest.param(BBox.from_sequence, (1, 2, 4, 3), id="instance-x"),
            pytest.param(BBox.from_sequence, (1, 2, 3, 4, 6, 5), id="instance-z"),
        ],
    )
    def test_raises_when_min_above_max_in_any_form(self, build, bounds):
        """A minimum above its maximum is refused on each axis, whatever the input form."""
        with pytest.raises(BBoxInputError, match="is above its maximum"):
            BBox.from_input(build(bounds))

    @pytest.mark.parametrize(
        ("bbox", "expected"),
        [
            ({"y": (1, 1), "x": (2, 2), "z": (3, 3)}, (1, 1, 2, 2, 3, 3)),
            ((1, 1, 2, 2), (1, 1, 2, 2)),
            ({"ymin": 2, "xmax": 1}, (2, None, None, 1)),
        ],
        ids=["equal-axes", "equal-sequence", "unpaired-bounds"],
    )
    def test_accepts_bounds_when_min_not_above_max(self, bbox, expected):
        """Equal bounds pass, and a bound without its pair on the same axis is not compared."""
        assert BBox.from_input(bbox) == BBox(*expected)


class TestBBoxAsArray:
    """Tests for `BBox.as_array`."""

    @pytest.mark.parametrize(
        ("bounds", "expected"),
        [((1, 2, 3, 4, 5, 6), [[1, 2], [3, 4], [5, 6]]), ((1, 2), [[1, 2]])],
        ids=["all-dims", "y-only"],
    )
    def test_rows_list_set_dims_when_some_unset(self, bounds, expected):
        """Rows hold each fully set dim's (min, max) in y, x, z order; unset dims drop."""
        np.testing.assert_array_equal(BBox(*bounds).as_array, expected)


class TestBBoxToOutputDomain:
    """Tests for `BBox.to_output_domain`."""

    def test_domain_follows_spacing_when_scalar_or_per_axis(self):
        """Scalar or per-axis (y, x) spacing gives the ceiled shape and first pixel center."""
        bbox = BBox(ymin=0.0, ymax=11.0, xmin=0.0, xmax=20.0)
        scalar_shape, scalar_origin = bbox.to_output_domain(2.0)
        axis_shape, axis_origin = bbox.to_output_domain(np.array([2.0, 4.0]))

        assert (scalar_shape, axis_shape) == ((6, 10), (6, 5))
        np.testing.assert_allclose(scalar_origin, [1.0, 1.0], rtol=1e-12)
        np.testing.assert_allclose(axis_origin, [1.0, 2.0], rtol=1e-12)

    def test_raises_naming_bound_when_bound_unset(self):
        """An unset bound raises, naming that bound."""
        with pytest.raises(ValueError, match="ymin"):
            BBox(ymax=10.0, xmin=0.0, xmax=20.0).to_output_domain(2.0)


class TestBboxFromPointsModel:
    """Tests for `bbox_from_points_model`."""

    @pytest.mark.parametrize(
        ("columns", "expected"),
        [
            ({"x": [1, 5, 3], "y": [2, 8, 4]}, (2, 8, 1, 5)),
            ({"x": [1, 5, 3], "y": [2, 8, 4], "z": [0, 3, 1]}, (2, 8, 1, 5, 0, 3)),
        ],
        ids=["x-y", "x-y-z"],
    )
    def test_bbox_spans_present_axes_when_z_optional(self, mocker, columns, expected):
        """The bbox spans the x and y columns, and z when present, in one compute."""
        ddf = dd.from_pandas(pd.DataFrame(columns, dtype=float), npartitions=2)
        spy = mocker.spy(sp.dd, "compute")

        assert bbox_from_points_model(ddf) == BBox(*expected)
        assert spy.call_count == 1

    def test_raises_when_no_requested_axis_present(self):
        """A DataFrame with none of the requested axes raises ValueError."""
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        ddf = dd.from_pandas(df, npartitions=1)
        with pytest.raises(ValueError, match="None of the requested axes"):
            bbox_from_points_model(ddf)


class TestBboxFromPointsModelWithCounts:
    """Tests for the fused bounds-and-count entry point of `bbox_from_points_model`."""

    def test_counts_rows_in_one_compute_when_with_counts(self, mocker):
        """`with_counts` adds the row count in one compute; a `column` keeps non-null rows."""
        values = {"x": [0, 1, 5, 9], "y": [0, 2, 8, 9], "value": [np.nan, 1, 2, np.nan]}
        ddf = dd.from_pandas(pd.DataFrame(values, dtype=float), npartitions=2)
        spy = mocker.spy(sp.dd, "compute")

        assert bbox_from_points_model(ddf, with_counts=True) == (BBox(0.0, 9.0, 0.0, 9.0), 4)
        assert spy.call_count == 1
        filtered = bbox_from_points_model(ddf, with_counts=True, column="value")
        assert filtered == (BBox(2.0, 8.0, 1.0, 5.0), 2)

    def test_bbox_empty_and_count_zero_when_no_rows(self):
        """An empty selection reports no extent at all rather than degenerate bounds."""
        ddf = dd.from_pandas(pd.DataFrame({"x": [], "y": []}, dtype=float), npartitions=1)
        assert bbox_from_points_model(ddf, with_counts=True) == (BBox(), 0)


class TestBboxFromShapesModel:
    """Tests for `bbox_from_shapes_model`."""

    @pytest.fixture
    def squares(self):
        """Two unit squares, the far one carrying a null ``value``."""
        geometry = [box(0, 0, 1, 1), box(4, 4, 5, 5)]
        return gpd.GeoDataFrame({"value": [1.0, np.nan]}, geometry=geometry)

    def test_bbox_spans_geometries_when_counted_or_filtered(self, squares):
        """Bounds span every geometry; `with_counts` adds the count; a `column` drops nulls."""
        full = BBox(0.0, 5.0, 0.0, 5.0)
        assert bbox_from_shapes_model(squares) == full
        assert bbox_from_shapes_model(squares, with_counts=True) == (full, 2)
        filtered = bbox_from_shapes_model(squares, with_counts=True, column="value")
        assert filtered == (BBox(0.0, 1.0, 0.0, 1.0), 1)

    def test_bbox_empty_and_count_zero_when_no_rows_match(self, squares):
        """Non-finite total bounds report no extent at all rather than NaN bounds."""
        squares["value"] = np.nan
        assert bbox_from_shapes_model(squares, with_counts=True, column="value") == (BBox(), 0)


class TestGetBboxEdges:
    """Tests for `_get_bbox_edges`."""

    @pytest.mark.parametrize(
        ("shape", "lo", "hi", "n"),
        [((2, 2), 10, 100, 10), ((1000, 1000), 5, 20, 20), ((100, 100), 5, 1000, 100)],
        ids=["clipped-to-min", "clipped-to-max", "within-range"],
    )
    def test_edges_lie_on_perimeter_when_count_clipped(self, shape, lo, hi, n):
        """Edge points number 4*n, n clipped to [lo, hi], and all lie on the bbox perimeter."""
        props = ImageProperties(shape=shape)
        bbox = props.bbox_physical
        edge_min, edge_max = bbox[:, 0], bbox[:, 1]

        y_edges, x_edges = _get_bbox_edges(lo, hi, props)

        assert y_edges.shape == x_edges.shape == (4 * n,)
        on_y_edge = np.isclose(y_edges, edge_min[0]) | np.isclose(y_edges, edge_max[0])
        on_x_edge = np.isclose(x_edges, edge_min[1]) | np.isclose(x_edges, edge_max[1])
        assert np.all(on_y_edge | on_x_edge)
        assert np.all((y_edges >= edge_min[0]) & (y_edges <= edge_max[0]))
        assert np.all((x_edges >= edge_min[1]) & (x_edges <= edge_max[1]))
