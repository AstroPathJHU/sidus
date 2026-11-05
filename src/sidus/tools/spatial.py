"""For spatial tools and stuff."""

from collections import defaultdict
from collections.abc import Generator
from itertools import islice

import cv2
import dask
import dask.array as da
import geopandas as gpd
import imantics
import numpy as np
import shapely
from shapely.affinity import translate
from xarray import DataArray

from sidus.logging.exceptions import ChunkBatchSizeError
from sidus.shared._constants import SpatialCONST
from sidus.tools.apply_transforms import apply_transforms_to_geodataframe
from sidus.tools.handlers._annotated import ShapesHandler, add_shape


def join_geoms_on_category(
    sdata: gpd.GeoDataFrame,
    sampleid: str | None = None,
    element_id: str | None = None,
    column: str | None = None,
    label: str | None = None,
    *,
    filter_islands: bool = False,
) -> None:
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
        sdata, sampleid=sampleid, shapes=element_id, column=column
    )
    shapes = shape_data.query()
    shape_w_col = next(iter(shapes.values()))
    radius = shape_w_col.radius.iloc[0]
    # merge regions with the same spot next to it, then clean up each group.
    shape_w_col["geometry"] = shape_w_col["geometry"].buffer(radius * 1.5)
    #
    merged_gdf = (
        shape_w_col.groupby(column, observed=True)
        .agg({"geometry": shapely.unary_union})
        .reset_index()
    )
    #
    # grow and shrink each group again by 4 spots to fill holes
    #
    merged_gdf["geometry"] = merged_gdf.set_geometry("geometry").buffer(radius).buffer(-radius)
    if filter_islands:
        # filter regions less than two spots in size
        merged_gdf = merged_gdf.set_geometry("geometry").explode(ignore_index=True)
        merged_gdf["area"] = merged_gdf.geometry.area
        merged_gdf = merged_gdf[merged_gdf["area"] >= 2 * np.pi * (50 * 2) ** 2].reset_index(
            drop=True
        )
        #
        merged_gdf = merged_gdf.sort_values(by="area", ascending=False)
        merged_gdf["geometry"] = (
            merged_gdf.set_geometry("geometry").buffer(radius * 2.5).buffer(-radius * 2.5)
        )
    #
    merged_gdf = merged_gdf.rename({column: "lname"}, axis=1).set_index("lname")
    #
    if label is None:
        label = f"{sampleid}_regions"
    add_shape(sdata, merged_gdf.set_geometry("geometry"), label=label)


def _is_point(geom_data: gpd.GeoDataFrame) -> bool:
    """Checks if the geometry column is "Point" or not.

    An empty frame has no geometry to inspect, so it is not a point frame.
    """
    if geom_data.empty:
        return False
    return geom_data["geometry"].geom_type.iloc[0] == "Point"


def _translate_geoms(
    geom_data: gpd.GeoDataFrame, bb: tuple[float, float] | None = None, *, inplace: bool = True
) -> gpd.GeoDataFrame:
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


def _geom_to_point(geom_data: gpd.GeoDataFrame, *, inplace: bool = False) -> gpd.GeoDataFrame:
    """Converts the geometry column to points.

    With ``inplace=False`` the centroids land on a returned shallow copy whose
    non-geometry columns share memory with the input.
    """
    if _is_point(geom_data):
        return geom_data
    #
    if not inplace:
        return geom_data.set_geometry(geom_data["geometry"].centroid)
    geom_data["geometry"] = geom_data["geometry"].centroid
    #
    return geom_data


def _as_polygon_parts(
    geom: shapely.Polygon | shapely.MultiPolygon | shapely.GeometryCollection,
) -> Generator[shapely.Polygon]:
    """Yield Polygon parts from Polygon, MultiPolygon, or GeometryCollection."""
    if geom is None or geom.is_empty:
        return

    if geom.geom_type == "Polygon":
        yield geom

    elif geom.geom_type == "MultiPolygon":
        yield from geom.geoms

    elif geom.geom_type == "GeometryCollection":
        for part in geom.geoms:
            if part.geom_type == "Polygon":
                yield part
            elif part.geom_type == "MultiPolygon":
                yield from part.geoms


def _polygon_to_contours(
    poly: shapely.Polygon, xoff: float = 0, yoff: float = 0
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Convert a shapely Polygon to contours in local pixel coordinates."""
    exterior = np.asarray(poly.exterior.coords, dtype=np.float64)
    exterior[:, 0] -= xoff
    exterior[:, 1] -= yoff

    exterior = np.round(exterior).astype(np.int32).reshape(-1, 1, 2)

    interiors = []
    for ring in poly.interiors:
        hole = np.asarray(ring.coords, dtype=np.float64)
        hole[:, 0] -= xoff
        hole[:, 1] -= yoff
        interiors.append(np.round(hole).astype(np.int32).reshape(-1, 1, 2))

    return exterior, interiors


def _infer_size_from_gdf(gdf: gpd.GeoDataFrame) -> tuple[int, int]:
    """Infer size of output label matrix from the bounds of the geometries."""
    _, _, maxx, maxy = gdf.total_bounds
    return int(np.ceil(maxy)) + 1, int(np.ceil(maxx)) + 1


def _label_values(
    gdf: gpd.GeoDataFrame, label_col: str | None = None, dtype: type[np.generic] = np.int32
) -> np.ndarray:
    """Get labels from GeoDataFrame or generate if no column specified."""
    if label_col is None:
        return np.arange(1, len(gdf) + 1, dtype=dtype)

    return gdf[label_col].to_numpy().astype(dtype)


def _points_to_polygons(
    gdf: gpd.GeoDataFrame, buffer_size: float | None = None, *, copy: bool = True
) -> gpd.GeoDataFrame:
    """Convert point geometries to polygons by buffering."""
    if copy:
        gdf = gdf.copy()
    #
    if _is_point(gdf):
        if buffer_size is None and "radius" in gdf.columns:
            gdf["geometry"] = gdf["geometry"].buffer(gdf["radius"])
        elif buffer_size is not None:
            gdf["geometry"] = gdf["geometry"].buffer(buffer_size)
    return gdf


def _render_shapes_to_mask(
    gdf: gpd.GeoDataFrame,
    labels: np.ndarray,
    dtype: type[np.generic],
    shape: tuple[int, int],
    bounds: tuple[float, float, float, float],
    *,
    clip: bool = False,
) -> np.ndarray:
    """Render geometries to a mask using OpenCV."""
    out = np.zeros(shape, dtype=dtype)
    #
    draw_window = shapely.geometry.box(*bounds) if clip else None
    #
    for geom, lab in zip(gdf.geometry.values, labels, strict=True):
        if geom is None or geom.is_empty:
            continue

        polys = geom if not clip else geom.intersection(draw_window)

        for poly in _as_polygon_parts(polys):
            minx, miny, maxx, maxy = poly.bounds

            xs = (max(int(np.floor(minx)), 0), min(int(np.ceil(maxx)) + 1, shape[1]))
            ys = (max(int(np.floor(miny)), 0), min(int(np.ceil(maxy)) + 1, shape[0]))

            if xs[0] >= xs[1] or ys[0] >= ys[1]:
                continue

            view = out[ys[0] : ys[1], xs[0] : xs[1]]
            if clip:
                contours = _polygon_to_contours(
                    poly, xoff=xs[0] + bounds[0], yoff=ys[0] + bounds[1]
                )
            else:
                contours = _polygon_to_contours(poly, xoff=xs[0], yoff=ys[0])

            cv2.fillPoly(view, [contours[0]], color=int(lab))

            if contours[1]:
                cv2.fillPoly(view, contours[1], color=0)
    #
    return out


def label_matrix_from_geometries(
    gdf: gpd.GeoDataFrame,
    *,
    buffer_size: float | None = None,
    coordinate_system: str | None = None,
    inverse: bool = False,
    label_col: str | None = None,
    shape: tuple[int, int] | None = None,
    dtype: type[np.generic] = np.int32,
    copy: bool = True,
) -> DataArray:
    """Convert a GeoDataFrame of geometries to a label matrix.

    Converts the geometries to polygons if they are points, applies an optional
    transformation, and rasterizes the geometries to a label matrix of the
    given size and dtype. The label values are taken from the specified column
    or generated as a sequence if no column is specified.

    Args:
        gdf: The GeoDataFrame containing the geometries to convert.
        buffer_size: If the geometries are points, the size of the buffer to
            apply to convert them to polygons. If None, it will look for a
            "radius" column in the GeoDataFrame to use as the buffer size. If
            the geometries are not points, this parameter is ignored.
        coordinate_system: The coordinate system to use for the transformation.
        inverse: Whether to apply the inverse of the transformation.
        label_col: The name of the column to use for label values. If None,
            labels will be generated as a sequence starting from 1.
        shape: The size of the output label matrix as (height, width). If None,
            the size will be inferred from the bounds of the geometries.
        dtype: The data type of the output label matrix.
        copy: Whether to copy the input GeoDataFrame or modify in place.

    Returns:
        An xarray DataArray containing the label matrix with dimensions (y, x)
        and coordinates corresponding to pixel indices.
    """
    if copy:
        gdf = gdf.copy()
    #
    gdf = _points_to_polygons(gdf, buffer_size=buffer_size, copy=False)
    #
    if coordinate_system is not None:
        apply_transforms_to_geodataframe(
            gdf, coordinate_system=coordinate_system, inverse=inverse, copy=False
        )

    shape = shape if shape is not None else _infer_size_from_gdf(gdf)
    labels = _label_values(gdf, label_col=label_col, dtype=dtype)
    out = _render_shapes_to_mask(gdf, labels, dtype, shape, gdf.total_bounds)
    coords = {"y": np.arange(shape[0]), "x": np.arange(shape[1])}
    #
    return DataArray(out, dims=("y", "x"), coords=coords, name="image")


def mask_to_geom(input_mask: np.ndarray) -> gpd.GeoDataFrame:
    """Convert an image mask (0s, and 1s) to a geopandas dataframe."""
    #
    polygons = imantics.Mask(input_mask).polygons()
    #
    points = []
    for poly_set in polygons.points:
        if np.shape(poly_set)[0] > SpatialCONST.MIN_POINTS_IN_POLYGON:
            #
            poly = {"type": "Polygon", "coordinates": [poly_set.tolist()]}
            #
            points.append(shapely.geometry.shape(poly))
    #
    geo = shapely.unary_union(shapely.buffer(points, 0))
    #
    return gpd.GeoDataFrame(index=[0], geometry=[geo])


def _iter_chunks(
    labels: da.Array, batch_size: int = 8
) -> Generator[tuple[np.ndarray, int, int]]:
    """Yield each computed chunk with its ``(y0, x0)`` pixel offset in the whole raster.

    Chunks are computed ``batch_size`` at a time in one dask call, in row-major order.
    """
    labels = da.asarray(labels.data if isinstance(labels, DataArray) else labels)
    #
    if batch_size < 1:
        raise ChunkBatchSizeError(batch_size)
    #
    blocks = labels.to_delayed()
    ys = np.cumsum((0, *labels.chunks[0]))
    xs = np.cumsum((0, *labels.chunks[1]))
    tiles = ((blocks[i, j], int(ys[i]), int(xs[j])) for i, j in np.ndindex(blocks.shape))
    #
    while batch := list(islice(tiles, batch_size)):
        arrays = dask.compute(*(tile[0] for tile in batch))
        for array, (_, y0, x0) in zip(arrays, batch, strict=True):
            yield array, y0, x0


def _chunk_bounds(
    chunk: np.ndarray, background: int = 0
) -> dict[int, tuple[int, int, int, int, int]]:
    """Map each non-background label in a chunk to ``(count, y0, x0, y1, x1)``.

    The box is in chunk-local pixel indices with exclusive maxima.
    """
    ys, xs = np.nonzero(chunk != background)
    if not ys.size:
        return {}
    #
    labels, inverse, counts = np.unique(chunk[ys, xs], return_inverse=True, return_counts=True)
    #
    n = len(labels)
    ymin = np.full(n, chunk.shape[0], dtype=np.int64)
    xmin = np.full(n, chunk.shape[1], dtype=np.int64)
    ymax = np.zeros(n, dtype=np.int64)
    xmax = np.zeros(n, dtype=np.int64)
    #
    np.minimum.at(ymin, inverse, ys)
    np.minimum.at(xmin, inverse, xs)
    np.maximum.at(ymax, inverse, ys + 1)
    np.maximum.at(xmax, inverse, xs + 1)
    #
    return {
        int(lab): (int(count), int(y0), int(x0), int(y1), int(x1))
        for lab, count, y0, x0, y1, x1 in zip(
            labels, counts, ymin, xmin, ymax, xmax, strict=True
        )
    }


def label_bounds(
    labels: DataArray | da.Array, background: int = 0, batch_size: int = 8
) -> dict[int, tuple[int, int, int, int, int]]:
    """Compute the pixel count and bounding box of every label in a raster.

    The raster is visited one batch of chunks at a time, so a labels element larger than
    memory is measured without being loaded whole.

    Args:
        labels: A 2-D integer raster, as a labels element or a dask array.
        background: The label value that is not a region and is left out.
        batch_size: The number of chunks computed together in one dask call.

    Raises:
        ChunkBatchSizeError: If ``batch_size`` is less than one.

    Returns:
        A mapping from label to ``(count, y0, x0, y1, x1)``: the number of pixels holding
        the label and its bounding box in pixel indices, with exclusive maxima.
    """
    bounds = {}
    for chunk, y0, x0 in _iter_chunks(labels, batch_size):
        for lab, (count, r0, c0, r1, c1) in _chunk_bounds(chunk, background).items():
            bounds[lab] = (
                (
                    bounds[lab][0] + count,
                    min(bounds[lab][1], r0 + y0),
                    min(bounds[lab][2], c0 + x0),
                    max(bounds[lab][3], r1 + y0),
                    max(bounds[lab][4], c1 + x0),
                )
                if lab in bounds
                else (count, r0 + y0, c0 + x0, r1 + y0, c1 + x0)
            )
    #
    return bounds


def _mask_to_geometry(
    mask: np.ndarray, xoff: float = 0, yoff: float = 0
) -> shapely.Geometry | None:
    """Union the pixel footprints of a boolean mask, or ``None`` when it has no foreground.

    Each horizontal run of foreground pixels becomes one rectangle. Pixel ``(row, col)`` is
    centered at ``(xoff + col, yoff + row)`` and extends half a pixel to either side.
    """
    changes = np.diff(
        np.pad(np.asarray(mask, dtype=bool), ((0, 0), (1, 1))).astype(np.int8), axis=1
    )
    rows, starts = np.nonzero(changes == 1)
    #
    if not rows.size:
        return None
    #
    _, stops = np.nonzero(changes == -1)
    #
    return shapely.union_all(
        shapely.box(
            xoff + starts - 0.5, yoff + rows - 0.5, xoff + stops - 0.5, yoff + rows + 0.5
        )
    )


def labels_to_gdf(
    labels: DataArray | da.Array | np.ndarray,
    *,
    background: int = 0,
    min_pixels: int = 1,
    min_area: float = 0.0,
    crs: str | None = None,
    batch_size: int = 8,
) -> gpd.GeoDataFrame:
    """Convert a labels raster into one exact pixel-footprint geometry per label.

    Geometries are built in pixel index space: pixel ``(row, col)`` is centered at
    ``(x=col, y=row)`` and spans half a pixel to either side, so the area of a geometry
    equals its pixel count. The raster's own coordinates and transforms are not read. The
    raster is visited one batch of chunks at a time, so a labels element larger than
    memory converts without being loaded whole.

    Args:
        labels: A 2-D integer raster, as a labels element, a dask array, or a numpy array.
        background: The label value that is not a region and gets no geometry.
        min_pixels: The smallest pixel count a label must reach to be kept.
        min_area: The smallest footprint area a label must reach to be kept; one pixel
            has unit area.
        crs: The coordinate reference system to set on the returned frame.
        batch_size: The number of chunks computed together in one dask call.

    Raises:
        ChunkBatchSizeError: If ``batch_size`` is less than one.

    Returns:
        A frame with a ``label`` column and a ``geometry`` column holding a polygon, or a
        multipolygon for a label whose pixels touch only at corners.

    Example:
        >>> import numpy as np
        >>> from sidus.tools.spatial import labels_to_gdf
        >>> gdf = labels_to_gdf(np.array([[0, 1, 1], [0, 0, 2]]))
        >>> gdf["label"].tolist(), gdf.geometry.area.tolist()
        ([1, 2], [2.0, 1.0])
    """
    counts = defaultdict(int)
    pieces = defaultdict(list)
    #
    for chunk, y0, x0 in _iter_chunks(labels, batch_size):
        for lab, (count, r0, c0, r1, c1) in _chunk_bounds(chunk, background).items():
            counts[lab] += count
            mask = chunk[r0:r1, c0:c1] == lab
            pieces[lab].append(_mask_to_geometry(mask, xoff=x0 + c0, yoff=y0 + r0))
    #
    rows = [
        {"label": lab, "geometry": shapely.union_all(parts)}
        for lab, parts in pieces.items()
        if counts[lab] >= max(min_pixels, min_area)
    ]
    return gpd.GeoDataFrame(rows, columns=["label", "geometry"], geometry="geometry", crs=crs)
