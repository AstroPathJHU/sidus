"""For spatial tools and stuff."""

import cv2
import geopandas as gpd
import imantics
import numpy as np
import shapely
from shapely import buffer, geometry, get_coordinates, unary_union
from shapely.affinity import affine_transform, translate
from spatialdata.transformations import BaseTransformation, Identity

from sidus.shared.utils._spatial import _validate_transform
from sidus.tools.apply_transforms import apply_transforms_to_points
from sidus.tools.handlers._shapes import ShapesHandler, add_shape

MIN_POINTS_IN_POLYGON = 4


def join_geoms_on_category(
    sdata,
    sampleid=None,
    element_id=None,
    column=None,
    label=None,
    *,
    filter_islands=False,
):
    """Joins multiple geometeries from a spatialdata object into one.

    Args:
        sdata: the spatial data
        sampleid: a sampleid for the plots (will try to look up element and
            table_name)
        element_id: The shape to start with
        column: A column to group the join on from the table
        label: A new label for the shape.
        filter_islands: Whether to filter out small islands of geometry that
            are less than 2 spots in size.
    """
    shape_data = ShapesHandler.from_inputs(
        sdata, sampleid=sampleid, shapes_element_id=element_id, column=column
    )
    shapes = shape_data.get_shapes()
    shape_w_col = next(iter(shapes.values()))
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
    merged_gdf = merged_gdf.rename({column: "lname"}, axis=1).set_index("lname")
    #
    if label is None:
        label = f"{sampleid}_regions"
    add_shape(sdata, merged_gdf.set_geometry("geometry"), label=label)


def _is_point(geom_data) -> bool:
    """Checks if the geometry column is "Point" or not."""
    return geom_data["geometry"].geom_type.iloc[0] == "Point"


def _transform_geoms(
    geom_data: gpd.GeoDataFrame,
    coordinate_system: str | None = None,
    transform: BaseTransformation | np.ndarray | None = None,
    *,
    inverse: bool = False,
    inplace: bool = True,
):
    """Applies an affine transformation from the :class:`.ShapesHandler`.

    The affine transformations should usually be applied after updating
    the bounds.
    """
    #
    if isinstance(transform, Identity):
        return geom_data
    #
    transform = _validate_transform(
        geom_data,
        coordinate_system=coordinate_system,
        transform=transform,
        inverse=inverse,
    )
    #
    if np.equal(transform, np.eye(3)).all():
        return geom_data
    #
    if not inplace:
        geom_data = geom_data.copy()
    #
    transform = (
        transform[0:2, 0:2].flatten().tolist() + transform[0:2, 2].tolist()
    )
    #
    geom_data["geometry"] = geom_data["geometry"].apply(
        lambda geom: affine_transform(geom, transform)
    )
    return geom_data


def apply_transform_to_geometry(
    geoms,
    transformation,
    *,
    inverse: bool = False,
    max_segment_length=None,
    simplify_tolerance=None,
    preserve_topology: bool = True,
):
    """Apply a coordinate transform to a geometry or array of geometries.

    Allows for nonlinear transformations, it is recommended to use
    segmentization for better results. If segmentization is used,
    there is an option to simplify the geometry after transformation
    to reduce the number of vertices.

    Args:
        geoms: A shapely geometry or array of geometries to transform.
        transformation: The transformation to apply.
        inverse: Whether to apply the inverse of the transformation.
        max_segment_length: If not None, the maximum length of segments to use
            when segmentizing the geometry before transformation. This can help
            improve the accuracy of nonlinear transformations.
        simplify_tolerance: If not None, the tolerance to use when simplifying
            the geometry after transformation.
        preserve_topology: Whether to preserve the topology of the geometry
            during simplification.
    """
    was_segmentized = max_segment_length is not None

    if was_segmentized:
        geoms = shapely.segmentize(
            geoms,
            max_segment_length=max_segment_length,
        )

    def _transform(coords):
        x = coords[:, 0]
        y = coords[:, 1]

        y_t, x_t = apply_transforms_to_points(
            y, x, transformation, inverse=inverse
        )

        return np.column_stack([x_t, y_t])

    geoms_t = shapely.transform(geoms, _transform)

    if was_segmentized and simplify_tolerance is not None:
        geoms_t = shapely.simplify(
            geoms_t,
            tolerance=simplify_tolerance,
            preserve_topology=preserve_topology,
        )

    return geoms_t


def apply_transform_to_geodataframe(
    gdf: gpd.GeoDataFrame,
    transformation,
    *,
    inverse: bool = False,
    geometry_col: str | None = None,
    max_segment_length=None,
    simplify_tolerance=None,
    preserve_topology: bool = True,
    copy: bool = True,
) -> gpd.GeoDataFrame:
    """Apply a coordinate transform to a GeoDataFrame geometry column.

    Allows for nonlinear transformations, it is recommended to use
    segmentization for better results. If segmentization is used,
    there is an option to simplify the geometry after transformation
    to reduce the number of vertices.

    None and empty geometries are preserved unchanged.

    Args:
        gdf: The GeoDataFrame to transform.
        transformation: The transformation to apply.
        inverse: Whether to apply the inverse of the transformation.
        geometry_col: The name of the geometry column to transform. If None, the
            active geometry column will be used.
        max_segment_length: If not None, the maximum length of segments to use
            when segmentizing the geometry before transformation. This can help
            improve the accuracy of nonlinear transformations.
        simplify_tolerance: If not None, the tolerance to use when simplifying
            the geometry after transformation.
        preserve_topology: Whether to preserve the topology of the geometry
            during simplification.
        copy: Whether to return a copy of the GeoDataFrame or modify in place.
    """
    if copy:
        gdf = gdf.copy()

    geometry_col = geometry_col or gdf.geometry.name
    geom = gdf[geometry_col]

    mask = geom.notna() & ~geom.is_empty

    if not mask.any():
        return gdf

    transformed = apply_transform_to_geometry(
        geom.loc[mask].array,
        transformation,
        inverse=inverse,
        max_segment_length=max_segment_length,
        simplify_tolerance=simplify_tolerance,
        preserve_topology=preserve_topology,
    )

    gdf.loc[mask, geometry_col] = transformed

    return gdf


def _translate_geoms(geom_data, bb, *, inplace=True):
    """Applies an affine transformation from the :class:`.ShapesHandler`.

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


def _geom_to_point(geom_data, *, inplace=True):
    """Converts the geometry column to points."""
    if not _is_point(geom_data):
        if not inplace:
            geom_data = geom_data.copy()
        geom_data["geometry"] = geom_data["geometry"].centroid
    return geom_data


def label_matrix_from_points(
    gdf, transformation=None, buffer_size=None, size=None
):
    """Create a label matrix from point geometries in a GeoDataFrame.

    Args:
        gdf: GeoDataFrame containing point geometries.
        transformation: Transformation to apply to geometries.
        buffer_size: Buffer distance to create polygons around points.
        size: Size of the output label matrix. If None, it will be
            determined based on the bounds of the geometries.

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
        _transform_geoms(gdf, transform=transformation, inverse=True)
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
    """Convert an image mask (0s, and 1s) to a geopandas dataframe."""
    #
    polygons = imantics.Mask(input_mask).polygons()
    #
    points = []
    for poly_set in polygons.points:
        if np.shape(poly_set)[0] > MIN_POINTS_IN_POLYGON:
            #
            poly = {"type": "Polygon", "coordinates": [poly_set.tolist()]}
            #
            points.append(geometry.shape(poly))
    #
    geo = unary_union(buffer(points, 0))
    #
    return gpd.GeoDataFrame(index=[0], geometry=[geo])
