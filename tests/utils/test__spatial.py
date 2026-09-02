"""Tests for transformation, coordinate system, and bounding box utilities."""

import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from shapely.geometry import Polygon
from spatialdata import SpatialData
from spatialdata.transformations import Identity, Scale, get_transformation

from sidus.logging.exceptions import CoordinateSystemError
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


def _shapes(transforms: dict | None = None) -> gpd.GeoDataFrame:
    """Build a minimal shapes GeoDataFrame with an explicit ``attrs["transform"]``."""
    square = Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    gdf = gpd.GeoDataFrame({"geometry": [square]}, geometry="geometry")
    if transforms is not None:
        gdf.attrs = {"transform": transforms}
    return gdf


class TestValidateTransformAttrs:
    """Tests for `_validate_transform_attrs`."""

    @pytest.mark.parametrize(
        "element",
        [pytest.param(None, id="none"), pytest.param(AnnData(), id="anndata")],
    )
    def test_should_noop_for_anndata_or_none(self, element):
        """AnnData and None elements are returned untouched."""
        assert _validate_transform_attrs(element) is None

    def test_should_add_global_identity_when_element_has_no_transforms(self):
        """An element without any transforms attr gains a `global` Identity."""
        gdf = _shapes()
        _validate_transform_attrs(gdf)
        assert isinstance(get_transformation(gdf, "global"), Identity)

    def test_should_add_named_coordinate_system_when_missing(self):
        """A missing named coordinate system is added as Identity, keeping existing ones."""
        gdf = _shapes({"global": Identity()})
        _validate_transform_attrs(gdf, coordinate_system="other")
        transforms = get_transformation(gdf, get_all=True)
        assert set(transforms) == {"global", "other"}
        assert isinstance(transforms["other"], Identity)

    def test_should_leave_existing_coordinate_system_untouched(self):
        """An already-present coordinate system is not overwritten."""
        scale = Scale([2.0, 2.0], axes=("y", "x"))
        gdf = _shapes({"global": scale})
        _validate_transform_attrs(gdf, coordinate_system="global")
        assert get_transformation(gdf, "global") is scale


class TestValidateCoordinateSystem:
    """Tests for `_validate_coordinate_system`."""

    def test_should_return_none_for_none_element(self):
        """A None element returns None without inspecting transforms."""
        assert _validate_coordinate_system(None) is None

    def test_should_return_none_when_element_has_no_coordinate_systems(self):
        """An element with an empty transform mapping returns None."""
        gdf = _shapes({})
        assert _validate_coordinate_system(gdf) is None

    def test_should_return_the_only_coordinate_system(self):
        """A single coordinate system is returned directly."""
        gdf = _shapes({"foo": Identity()})
        assert _validate_coordinate_system(gdf) == "foo"

    def test_should_prefer_global_when_present(self):
        """`global` is preferred among several coordinate systems."""
        gdf = _shapes({"foo": Identity(), "global": Identity()})
        assert _validate_coordinate_system(gdf) == "global"

    def test_should_prefer_first_identity_when_no_global(self):
        """The first coordinate system with an Identity transform wins over Scale."""
        gdf = _shapes({"a": Scale([2.0, 2.0], axes=("y", "x")), "b": Identity()})
        assert _validate_coordinate_system(gdf) == "b"

    def test_should_fallback_to_first_coordinate_system(self):
        """With no `global` and no Identity, the first coordinate system is used."""
        gdf = _shapes(
            {
                "a": Scale([2.0, 2.0], axes=("y", "x")),
                "b": Scale([3.0, 3.0], axes=("y", "x")),
            }
        )
        assert _validate_coordinate_system(gdf) == "a"

    def test_should_raise_for_missing_explicit_coordinate_system(self):
        """An explicit coordinate system absent from the element raises."""
        gdf = _shapes({"global": Identity()})
        with pytest.raises(CoordinateSystemError):
            _validate_coordinate_system(gdf, coordinate_system="missing")


class TestValidateCoordinateSystemConsistency:
    """Tests for `_validate_coordinate_system_consistency`."""

    def _sdata(self, **elements: dict) -> SpatialData:
        return SpatialData.init_from_elements(
            {name: _shapes(transforms) for name, transforms in elements.items()}
        )

    def test_should_return_explicit_coordinate_system_when_present_on_all_elements(self):
        """An explicit coordinate system present on every element is returned."""
        sdata = self._sdata(a={"cs1": Identity()}, b={"cs1": Identity(), "cs2": Identity()})
        result = _validate_coordinate_system_consistency(
            sdata, ["a", "b"], coordinate_system="cs1"
        )
        assert result == "cs1"

    def test_should_raise_when_explicit_coordinate_system_missing_from_an_element(self):
        """An explicit coordinate system missing from one element raises."""
        sdata = self._sdata(a={"cs1": Identity()}, b={"cs2": Identity()})
        with pytest.raises(CoordinateSystemError):
            _validate_coordinate_system_consistency(sdata, ["a", "b"], coordinate_system="cs1")

    def test_should_prefer_global_common_coordinate_system(self):
        """`global` is preferred among multiple common coordinate systems."""
        sdata = self._sdata(
            a={"global": Identity(), "cs1": Identity()},
            b={"global": Identity(), "cs1": Identity()},
        )
        assert _validate_coordinate_system_consistency(sdata, ["a", "b"]) == "global"

    def test_should_raise_value_error_when_no_common_coordinate_system(self):
        """No shared coordinate system across elements raises ValueError."""
        sdata = self._sdata(a={"cs1": Identity()}, b={"cs2": Identity()})
        with pytest.raises(ValueError, match="No common coordinate system"):
            _validate_coordinate_system_consistency(sdata, ["a", "b"])

    def test_should_return_none_when_coordinate_system_is_false(self):
        """`coordinate_system=False` short-circuits to None."""
        sdata = self._sdata(a={"cs1": Identity()})
        assert (
            _validate_coordinate_system_consistency(sdata, ["a"], coordinate_system=False)
            is None
        )

    def test_should_treat_coordinate_system_true_as_none(self):
        """`coordinate_system=True` behaves like the default `None`."""
        sdata = self._sdata(a={"cs1": Identity()}, b={"cs1": Identity()})
        result = _validate_coordinate_system_consistency(
            sdata, ["a", "b"], coordinate_system=True
        )
        assert result == "cs1"

    def test_elements_none_scans_all_element_types(self, mock_sdata_image):
        """`elements=None` scans images, labels, shapes, and points, not tables."""
        assert _validate_coordinate_system_consistency(mock_sdata_image, None) == "global"

    def test_should_return_list_for_multiple_common_coordinate_systems(self):
        """Multiple shared, non-`global` coordinate systems return a sorted list."""
        sdata = self._sdata(
            a={"cs_a": Identity(), "cs_b": Identity()},
            b={"cs_a": Identity(), "cs_b": Identity()},
        )
        result = _validate_coordinate_system_consistency(sdata, ["a", "b"])
        assert sorted(result) == ["cs_a", "cs_b"]


class TestValidateTransforms:
    """Tests for `_validate_transforms`."""

    def test_should_resolve_transform_from_coordinate_system(self):
        """A coordinate system name resolves to the element's stored transform."""
        scale = Scale([2.0, 2.0], axes=("y", "x"))
        gdf = _shapes({"cs1": scale})
        assert _validate_transforms(gdf, coordinate_system="cs1") is scale

    def test_should_passthrough_explicit_base_transformation(self):
        """An explicit BaseTransformation is returned unchanged."""
        gdf = _shapes({"global": Identity()})
        identity = Identity()
        assert _validate_transforms(gdf, transforms=identity) is identity

    def test_should_raise_type_error_for_non_base_transformation(self):
        """A non-BaseTransformation `transforms` input raises TypeError."""
        gdf = _shapes({"global": Identity()})
        with pytest.raises(TypeError, match="Unsupported transform type"):
            _validate_transforms(gdf, transforms=np.eye(3))

    def test_should_raise_value_error_when_no_coordinate_system_or_transforms(self):
        """No coordinate system and no transforms raises ValueError, no `global` fallback."""
        gdf = _shapes({"global": Identity()})
        with pytest.raises(ValueError, match="Could not find transformation"):
            _validate_transforms(gdf, coordinate_system=None, transforms=None)


class TestBBoxFromDict:
    """Tests for `BBox.from_dict`."""

    def test_should_build_from_x_y_form(self):
        """The x/y keyed form maps to (ymin, ymax, xmin, xmax)."""
        bbox = BBox.from_dict({"x": (0.0, 10.0), "y": (0.0, 20.0)})
        assert bbox == BBox(ymin=0.0, ymax=20.0, xmin=0.0, xmax=10.0)

    def test_should_build_from_x_y_z_form(self):
        """The x/y/z keyed form includes the z bounds."""
        bbox = BBox.from_dict({"x": (0.0, 10.0), "y": (0.0, 20.0), "z": (1.0, 2.0)})
        assert bbox == BBox(ymin=0.0, ymax=20.0, xmin=0.0, xmax=10.0, zmin=1.0, zmax=2.0)

    def test_should_build_from_min_max_form(self):
        """The explicit ymin/ymax/xmin/xmax/zmin/zmax form is used directly."""
        bbox = BBox.from_dict(
            {
                "ymin": 0.0,
                "ymax": 20.0,
                "xmin": 0.0,
                "xmax": 10.0,
                "zmin": 1.0,
                "zmax": 2.0,
            }
        )
        assert bbox == BBox(ymin=0.0, ymax=20.0, xmin=0.0, xmax=10.0, zmin=1.0, zmax=2.0)


class TestBBoxFromSequence:
    """Tests for `BBox.from_sequence`."""

    @pytest.mark.parametrize(
        ("bbox_seq", "expected"),
        [
            pytest.param((0.0, 20.0, 0.0, 10.0), BBox(0.0, 20.0, 0.0, 10.0), id="four"),
            pytest.param(
                (0.0, 20.0, 0.0, 10.0, 1.0, 2.0),
                BBox(0.0, 20.0, 0.0, 10.0, 1.0, 2.0),
                id="six",
            ),
        ],
    )
    def test_should_build_from_flat_sequence(self, bbox_seq, expected):
        """4- and 6-element flat sequences map positionally onto BBox fields."""
        assert BBox.from_sequence(bbox_seq) == expected

    def test_should_raise_for_invalid_length(self):
        """A sequence with neither 4 nor 6 elements raises ValueError."""
        with pytest.raises(ValueError, match="Must have 4 or 6 elements"):
            BBox.from_sequence((0.0, 1.0, 2.0))


class TestBBoxFromInput:
    """Tests for `BBox.from_input`."""

    def test_should_passthrough_existing_bbox(self):
        """An existing BBox instance is returned unchanged."""
        bbox = BBox(0.0, 20.0, 0.0, 10.0)
        assert BBox.from_input(bbox) is bbox

    def test_should_build_from_dict(self):
        """A dict input delegates to `from_dict`."""
        assert BBox.from_input({"x": (0.0, 10.0), "y": (0.0, 20.0)}) == BBox.from_dict(
            {
                "x": (0.0, 10.0),
                "y": (0.0, 20.0),
            }
        )

    def test_should_build_from_list(self):
        """A list input delegates to `from_sequence`."""
        assert BBox.from_input([0.0, 20.0, 0.0, 10.0]) == BBox.from_sequence(
            (
                0.0,
                20.0,
                0.0,
                10.0,
            )
        )

    def test_should_return_none_for_none_input(self):
        """A None input returns None."""
        assert BBox.from_input(None) is None

    def test_should_raise_type_error_for_unsupported_input(self):
        """An unsupported input type raises TypeError."""
        with pytest.raises(TypeError, match="Invalid bbox input"):
            BBox.from_input(5)


class TestBBoxAsArray:
    """Tests for `BBox.as_array`."""

    def test_should_include_all_fully_specified_dims(self):
        """A fully-specified 3D bbox has shape (3, 2)."""
        bbox = BBox(0.0, 20.0, 0.0, 10.0, 1.0, 2.0)
        assert bbox.as_array.shape == (3, 2)
        assert np.array_equal(bbox.as_array, [[0.0, 20.0], [0.0, 10.0], [1.0, 2.0]])

    def test_should_drop_unset_dims(self):
        """Dims with a None min or max are dropped, so shape reflects only set dims."""
        bbox = BBox(ymin=0.0, ymax=20.0)
        assert bbox.as_array.shape == (1, 2)
        assert np.array_equal(bbox.as_array, [[0.0, 20.0]])


class TestBBoxToOutputDomain:
    """Tests for `BBox.to_output_domain`."""

    def test_should_compute_shape_and_origin_with_scalar_spacing(self):
        """A scalar spacing yields the same output spacing along both axes."""
        bbox = BBox(ymin=0.0, ymax=11.0, xmin=0.0, xmax=20.0)
        out_shape, out_origin = bbox.to_output_domain(2.0)
        assert out_shape == (6, 10)
        assert np.allclose(out_origin, [1.0, 1.0])

    def test_should_compute_shape_and_origin_with_anisotropic_spacing(self):
        """A 2-vector spacing yields independent output spacing per axis."""
        bbox = BBox(ymin=0.0, ymax=10.0, xmin=0.0, xmax=20.0)
        out_shape, out_origin = bbox.to_output_domain(np.array([2.0, 4.0]))
        assert out_shape == (5, 5)
        assert np.allclose(out_origin, [1.0, 2.0])

    @pytest.mark.parametrize("missing", ["ymin", "ymax", "xmin", "xmax"])
    def test_should_raise_value_error_naming_the_unset_bound(self, missing):
        """Each of ymin/ymax/xmin/xmax being unset raises, naming that bound."""
        fields = {"ymin": 0.0, "ymax": 10.0, "xmin": 0.0, "xmax": 20.0, missing: None}
        bbox = BBox(**fields)
        with pytest.raises(ValueError, match=missing):
            bbox.to_output_domain(2.0)


class TestBboxFromPointsModel:
    """Tests for `bbox_from_points_model`."""

    def test_should_compute_bbox_for_x_y_columns(self, mocker):
        """x/y-only columns produce a BBox with x/y bounds and None z bounds."""
        df = pd.DataFrame({"x": [1.0, 5.0, 3.0], "y": [2.0, 8.0, 4.0]})
        ddf = dd.from_pandas(df, npartitions=2)
        spy = mocker.spy(sp.dd, "compute")

        bbox = bbox_from_points_model(ddf)

        assert bbox == BBox(ymin=2.0, ymax=8.0, xmin=1.0, xmax=5.0)
        assert spy.call_count == 1

    def test_should_compute_bbox_for_x_y_z_columns(self, mocker):
        """x/y/z columns produce a fully-specified BBox."""
        df = pd.DataFrame(
            {"x": [1.0, 5.0], "y": [2.0, 8.0], "z": [0.0, 3.0]},
        )
        ddf = dd.from_pandas(df, npartitions=1)
        spy = mocker.spy(sp.dd, "compute")

        bbox = bbox_from_points_model(ddf)

        assert bbox == BBox(ymin=2.0, ymax=8.0, xmin=1.0, xmax=5.0, zmin=0.0, zmax=3.0)
        assert spy.call_count == 1

    def test_should_raise_when_no_requested_axis_present(self):
        """A DataFrame with none of the requested axes raises ValueError."""
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        ddf = dd.from_pandas(df, npartitions=1)
        with pytest.raises(ValueError, match="None of the requested axes"):
            bbox_from_points_model(ddf)


class TestBboxFromPointsModelWithCounts:
    """Tests for the fused bounds-and-count entry point of `bbox_from_points_model`."""

    @staticmethod
    def _frame() -> dd.DataFrame:
        """Points whose ``value`` column is null exactly where x or y is extreme."""
        df = pd.DataFrame(
            {
                "x": [0.0, 1.0, 5.0, 9.0],
                "y": [0.0, 2.0, 8.0, 9.0],
                "value": [np.nan, 1.0, 2.0, np.nan],
            }
        )
        return dd.from_pandas(df, npartitions=2)

    def test_should_return_bounds_and_row_count_in_one_pass(self, mocker):
        """`with_counts` adds the row count without adding a second graph execution."""
        plain = bbox_from_points_model(self._frame())
        spy = mocker.spy(sp.dd, "compute")

        bbox, count = bbox_from_points_model(self._frame(), with_counts=True)

        assert bbox == plain
        assert count == 4
        assert spy.call_count == 1

    def test_should_restrict_bounds_and_count_to_non_null_column_rows(self):
        """A `column` filters both halves of the fused pass to its non-null rows."""
        bbox, count = bbox_from_points_model(self._frame(), with_counts=True, column="value")

        assert bbox == BBox(ymin=2.0, ymax=8.0, xmin=1.0, xmax=5.0)
        assert count == 2

    @pytest.mark.parametrize("column", [None, "value"])
    def test_should_return_an_empty_bbox_and_zero_count_when_no_rows_match(self, column):
        """An empty selection reports no extent at all rather than degenerate bounds."""
        df = pd.DataFrame({"x": [], "y": [], "value": []}, dtype=float)
        ddf = dd.from_pandas(df, npartitions=1)

        bbox, count = bbox_from_points_model(ddf, with_counts=True, column=column)

        assert bbox == BBox()
        assert count == 0


class TestBboxFromShapesModel:
    """Tests for `bbox_from_shapes_model`."""

    @staticmethod
    def _shapes_frame() -> gpd.GeoDataFrame:
        """Two unit squares, the far one carrying a null ``value``."""
        near = Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        far = Polygon([(4.0, 4.0), (5.0, 4.0), (5.0, 5.0), (4.0, 5.0)])
        return gpd.GeoDataFrame(
            {"geometry": [near, far], "value": [1.0, np.nan]}, geometry="geometry"
        )

    def test_should_compute_bbox_spanning_every_geometry(self):
        """The plain form spans the union of all geometries."""
        assert bbox_from_shapes_model(self._shapes_frame()) == BBox(
            ymin=0.0, ymax=5.0, xmin=0.0, xmax=5.0
        )

    def test_should_return_bounds_and_shape_count_when_with_counts(self):
        """`with_counts` adds the geometry count and leaves the bounds unchanged."""
        bbox, count = bbox_from_shapes_model(self._shapes_frame(), with_counts=True)

        assert bbox == BBox(ymin=0.0, ymax=5.0, xmin=0.0, xmax=5.0)
        assert count == 2

    def test_should_restrict_bounds_and_count_to_non_null_column_rows(self):
        """A `column` drops the null-valued geometry from both halves."""
        bbox, count = bbox_from_shapes_model(
            self._shapes_frame(), with_counts=True, column="value"
        )

        assert bbox == BBox(ymin=0.0, ymax=1.0, xmin=0.0, xmax=1.0)
        assert count == 1

    def test_should_return_an_empty_bbox_and_zero_count_when_no_rows_match(self):
        """Non-finite total bounds report no extent at all rather than NaN bounds."""
        gdf = self._shapes_frame()
        gdf["value"] = np.nan

        bbox, count = bbox_from_shapes_model(gdf, with_counts=True, column="value")

        assert bbox == BBox()
        assert count == 0


class TestGetBboxEdges:
    """Tests for `_get_bbox_edges`."""

    @pytest.mark.parametrize(
        ("shape", "min_samples", "max_samples", "n_expected"),
        [
            pytest.param((2, 2), 10, 100, 10, id="clipped-to-min"),
            pytest.param((1000, 1000), 5, 20, 20, id="clipped-to-max"),
            pytest.param((100, 100), 5, 1000, 100, id="within-range"),
        ],
    )
    def test_should_return_perimeter_points_clipped_to_sample_bounds(
        self, shape, min_samples, max_samples, n_expected
    ):
        """Edge points equal 4*n (clipped) and all lie on the bbox perimeter."""
        props = ImageProperties(shape=shape)
        bbox = props.bbox_physical
        edge_min, edge_max = bbox[:, 0], bbox[:, 1]

        y_edges, x_edges = _get_bbox_edges(min_samples, max_samples, props)

        assert y_edges.shape == x_edges.shape == (4 * n_expected,)
        on_y_edge = np.isclose(y_edges, edge_min[0]) | np.isclose(y_edges, edge_max[0])
        on_x_edge = np.isclose(x_edges, edge_min[1]) | np.isclose(x_edges, edge_max[1])
        assert np.all(on_y_edge | on_x_edge)
        assert np.all((y_edges >= edge_min[0]) & (y_edges <= edge_max[0]))
        assert np.all((x_edges >= edge_min[1]) & (x_edges <= edge_max[1]))
