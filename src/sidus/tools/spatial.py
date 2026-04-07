"""
For spatial tools and stuff.
"""

import cv2
import imantics
import numpy as np
import geopandas as gpd
from shapely import unary_union, get_coordinates, geometry, buffer
from shapely.affinity import affine_transform, translate
from spatialdata.transformations import BaseTransformation, Identity

from .sdata_utils.accessors import ShapesHandler
from ..io._ioutils import add_shape
from ._utils import _as_2d


def join_geoms_on_category(
    sdata,
    sampleid=None,
    element_id=None,
    column=None,
    table_name=None,
    label=None,
    filter_islands=False,
):
    """
    Joins multiple geometeries from a spatialdata object into one.

    Args:
        sdata: the spatial data
        sampleid: a sampleid for the plots (will try to look up element and
            table_name)
        element_id: The shape to start with
        column: A column to group the join on from the table
        table_name: The table with the column
        label: A new label for the shape.
    """
    shape_w_col = ShapesHandler(
        sdata,
        sampleid=sampleid,
        element_id=element_id,
        column=column,
        table_name=table_name,
    ).get_shapes()
    radius = shape_w_col.radius.iloc[0]
    # merge regions with the same spot next to it, then clean up each group.
    shape_w_col["geometry"] = shape_w_col["geometry"].buffer(radius * 1.5)
    #
    merged_gdf = (
        shape_w_col.groupby(column, observed=True)
        .agg({"geometry": unary_union})
        .reset_index()
    )
    #
    # grow and shrink each group again by 4 spots to fill holes
    #
    merged_gdf["geometry"] = (
        merged_gdf.set_geometry("geometry").buffer(radius).buffer(-radius)
    )
    if filter_islands:
        # filter regions less than two spots in size
        merged_gdf = merged_gdf.set_geometry("geometry").explode(
            ignore_index=True
        )
        merged_gdf["area"] = merged_gdf.geometry.area
        merged_gdf = merged_gdf[
            merged_gdf["area"] >= 2 * np.pi * (50 * 2) ** 2
        ].reset_index(drop=True)
        #
        merged_gdf = merged_gdf.sort_values(by="area", ascending=False)
        merged_gdf["geometry"] = (
            merged_gdf.set_geometry("geometry")
            .buffer(radius * 2.5)
            .buffer(-radius * 2.5)
        )
    #
    # final_geometries = []
    # assigned_spots = set()
    #
    # for _, row in merged_gdf.iterrows():
    #    geom = row.geometry
    #    remaining_spots = shape_w_col.loc[
    #        ~shape_w_col.index.isin(assigned_spots), "geometry"
    #    ]
    #    contained_spots = remaining_spots[
    #        remaining_spots.within(geom)
    #    ].index.tolist()
    #    if contained_spots:
    #        assigned_spots.update(contained_spots)
    #        final_geometries.append(geom)
    #    else:
    #        final_geometries.append(None)
    #
    # merged_gdf["geometry"] = final_geometries
    # merged_gdf = merged_gdf.dropna(subset=["geometry"]).reset_index(drop=True)
    merged_gdf = merged_gdf.rename({column: "lname"}, axis=1).set_index("lname")
    # clean up again... shouldn't be needed

    #
    if label is None:
        label = f"{sampleid}_regions"
    add_shape(sdata, merged_gdf.set_geometry("geometry"), label=label)


def _is_point(geom_data) -> bool:
    """
    Checks if the geometry column is "Point" or not.
    """
    return geom_data["geometry"].geom_type.iloc[0] == "Point"


def _validate_transform(transform, inverse=False) -> np.ndarray:
    """
    Validates the transformation matrix.

    Args:
        transform: The transformation matrix to validate.
        inverse: Whether to validate the inverse transformation.

    Returns:
        The validated transformation matrix.
    """
    if isinstance(transform, BaseTransformation):
        if inverse:
            transform = transform.inverse()
        return transform.to_affine_matrix(("x", "y"), ("x", "y"))
    #
    if not isinstance(transform, np.ndarray) and transform.shape != (3, 3):
        raise ValueError("Transform must be a numpy array and a 3x3 matrix.")
    #
    if inverse:
        return np.linalg.inv(transform)
    #
    return transform


def _transform_geoms(geom_data, transform, inverse=False, inplace=True):
    """
    Applies an affine transformation from the :class:`.ShapesHandler`.

    The affine transformations should usually be applied after updating
    the bounds.
    """
    if isinstance(transform, Identity):
        return geom_data
    #
    if not inplace:
        geom_data = geom_data.copy()
    #
    transform = _validate_transform(transform, inverse=inverse)
    #
    transform = (
        transform[0:2, 0:2].flatten().tolist() + transform[0:2, 2].tolist()
    )
    #
    geom_data["geometry"] = geom_data["geometry"].apply(
        lambda geom: affine_transform(geom, transform)
    )
    return geom_data


def _translate_geoms(geom_data, bb, inplace=True):
    """
    Applies an affine transformation from the :class:`.ShapesHandler`.

    The affine transformations should usually be applied after updating
    the bounds.
    """
    if bb is not None:
        if not inplace:
            geom_data = geom_data.copy()
        geom_data["geometry"] = geom_data["geometry"].apply(
            lambda geom: translate(geom, xoff=-bb[0], yoff=-bb[1])
        )
    return geom_data


def _geom_to_point(geom_data, inplace=True):
    """
    Converts the geometry column to points.
    """
    if not _is_point(geom_data):
        if not inplace:
            geom_data = geom_data.copy()
        geom_data["geometry"] = geom_data["geometry"].centroid
    return geom_data


def _parse_rescale_factors(input_scale, output_scale):
    """
    Parse input and output scales to compute scale factors.

    Args:
        input_scale: The scale of the input data. Can be a single float or a
            tuple of two floats representing (y_scale, x_scale). Sometimes
            called spacing.
        output_scale: The desired scale of the output data. Can be a single
            float or a tuple of two floats representing (y_scale, x_scale).
            Sometimes called spacing.

    Returns:
        A numpy array of shape (2,) representing the scale factors for y and x
        dimensions.
    """
    output_scale = _as_2d(output_scale)
    input_scale = _as_2d(input_scale)
    scale_factor = input_scale / output_scale
    return scale_factor


def scale_coordinates(coords, input_scale, output_scale):
    """
    Scale coordinates from input scale to output scale.

    Args:
        coords: A numpy array of shape (N, 2) representing the coordinates to
            be scaled.
        input_scale: The scale of the input coordinates.
        output_scale: The desired scale of the output coordinates.

    Returns:
        A numpy array of shape (N, 2) representing the scaled coordinates.
    """
    scale_factor = _parse_rescale_factors(input_scale, output_scale)
    #
    coords = np.asarray(coords, dtype=np.float32)
    return (coords * scale_factor).astype(coords.dtype)


def scale_bbox(bbox, input_scale, output_scale):
    """
    Scale bounding box from input scale to output scale.

    Args:
        bbox: A tuple (y0, x0, y1, x1) representing the bounding box to be
            scaled.
        input_scale: The scale of the input bounding box.
        output_scale: The desired scale of the output bounding box.

    Returns:
        A tuple (y0, x0, y1, x1) representing the scaled bounding box.
    """
    #
    min_yx = scale_coordinates(bbox[:2], input_scale, output_scale)
    max_yx = scale_coordinates(bbox[2:], input_scale, output_scale)
    #
    return (*min_yx, *max_yx)


def label_matrix_from_points(
    gdf, transformation=None, buffer_size=None, size=None
):
    """
    Create a label matrix from point geometries in a GeoDataFrame.

    Args:
        gdf: GeoDataFrame containing point geometries.
        transformation: Transformation to apply to geometries.
        buffer_size: Buffer distance to create polygons around points.

    Returns:
        Label matrix where each pixel is labeled according to the point
        geometries.
    """
    gdf = gdf.copy()
    #
    if _is_point(gdf):
        if buffer_size is None and "radius" in gdf.columns:
            gdf["geometry"] = gdf["geometry"].buffer(gdf["radius"])
        elif buffer_size is not None:
            gdf["geometry"] = gdf["geometry"].buffer(buffer_size)
    #
    if transformation is not None:
        _transform_geoms(gdf, transformation, inverse=True)
    #
    if size is None:
        _, _, maxx, maxy = gdf.total_bounds  # (minx, miny, maxx, maxy)
        size = (int(maxy) + 1, int(maxx) + 1)
    # Compute grid size
    img_mask = np.zeros(size, dtype=np.int32)
    label_values = gdf.index.to_numpy(dtype=int)
    #
    for i, polygon in enumerate(gdf.geometry):
        coordinates = np.round(get_coordinates(polygon)).astype(np.int64)
        img_mask = cv2.fillPoly(
            img_mask, np.array([coordinates]), color=int(label_values[i] + 1)
        )
    #
    return img_mask


def mask_to_geom(input_mask):
    """
    Convert an image mask (0s, and 1s) to a geopandas dataframe.
    """
    #
    polygons = imantics.Mask(input_mask).polygons()
    #
    points = []
    for poly_set in polygons.points:
        if np.shape(poly_set)[0] > 4:
            #
            poly = {"type": "Polygon", "coordinates": [poly_set.tolist()]}
            #
            points.append(geometry.shape(poly))
    #
    geo = unary_union(buffer(points, 0))
    #
    return gpd.GeoDataFrame(index=[0], geometry=[geo])
