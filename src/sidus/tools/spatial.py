"""Geometry joins, rasterizing geometries to labels, and vectorizing labels to geometries."""

from collections import defaultdict
from itertools import pairwise

import dask
import dask.array as da
import geopandas as gpd
import numpy as np
import shapely
from shapely.affinity import translate
from spatialdata.models import Labels2DModel
from spatialdata.transformations import Identity
from spatialdata.transformations._utils import _get_transformations
from xarray import DataArray

from sidus.logging.exceptions import LabelDtypeRangeError, RasterShapeUndefinedError
from sidus.shared._constants import SpatialCONST
from sidus.tools.apply_transforms import apply_transforms_to_geodataframe
from sidus.tools.handlers._annotated import ShapesHandler, add_shape
from sidus.utils._images import ImageProperties, _map_chunks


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


def _infer_size_from_gdf(gdf: gpd.GeoDataFrame) -> tuple[int, int]:
    """Infer the label matrix shape covering the origin to the geometries' maximum bounds."""
    _, _, maxx, maxy = gdf.total_bounds
    if np.isnan(maxx):
        raise RasterShapeUndefinedError
    return int(np.ceil(maxy)), int(np.ceil(maxx))


def _label_values(
    gdf: gpd.GeoDataFrame, label_col: str | None = None, dtype: type[np.generic] = np.int32
) -> np.ndarray:
    """Get labels from GeoDataFrame or generate if no column specified."""
    values = np.arange(1, len(gdf) + 1) if label_col is None else gdf[label_col].to_numpy()
    if values.size and (
        values.min() < np.iinfo(dtype).min or values.max() > np.iinfo(dtype).max
    ):
        raise LabelDtypeRangeError(values.min(), values.max(), dtype)
    #
    return values.astype(dtype)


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


def _polygon_parts(geometries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand geometries to their non-empty polygon parts and the index of each part's source.

    Multipart geometries and collections, nested to any depth, contribute their polygon
    parts; points, lines, and empty geometries contribute nothing.
    """
    parts, index = geometries, np.arange(len(geometries))
    while (shapely.get_type_id(parts) >= shapely.GeometryType.MULTIPOINT).any():
        parts, part_index = shapely.get_parts(parts, return_index=True)
        index = index[part_index]
    #
    keep = (shapely.get_type_id(parts) == shapely.GeometryType.POLYGON) & ~shapely.is_empty(
        parts
    )
    return parts[keep], index[keep]


def _expand_ranges(first: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand integer ranges to their values and the index of the range each value came from.

    Range ``i`` holds the ``counts[i]`` consecutive integers starting at ``first[i]``.
    """
    owner = np.repeat(np.arange(len(counts)), counts)
    return owner, first[owner] + np.arange(owner.size) - np.repeat(
        np.cumsum(counts) - counts, counts
    )


def _ring_edges(polygons: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return every ring edge of ``polygons`` with the edge that follows it around its ring.

    Returns the start and end coordinates of each edge, the index of its polygon, and the
    index of its successor, whose start is the edge's end.
    """
    rings, ring_polygon = shapely.get_rings(polygons, return_index=True)
    coords, coord_ring = shapely.get_coordinates(rings, return_index=True)
    #
    # consecutive coordinates of one ring form an edge; a ring's last edge closes onto its first
    #
    same_ring = coord_ring[1:] == coord_ring[:-1]
    edge_ring = coord_ring[:-1][same_ring]
    successor = np.arange(1, edge_ring.size + 1)
    successor[np.diff(edge_ring, append=-1) != 0] = np.flatnonzero(
        np.diff(edge_ring, prepend=-1) != 0
    )
    return coords[:-1][same_ring], coords[1:][same_ring], ring_polygon[edge_ring], successor


def _tied_rows(
    start: np.ndarray,
    end: np.ndarray,
    edge_polygon: np.ndarray,
    successor: np.ndarray,
    extent: tuple[int, int, int, int],
) -> np.ndarray:
    """Find the tile rows whose center line meets a polygon's boundary without crossing it.

    That happens along a horizontal edge on the center line, or at a vertex on it that is
    the upper end of both of its edges. Returns the sorted keys ``polygon * height + row``,
    with ``row`` tile-local. Edges with integer coordinates never produce one.
    """
    y = end[:, 1]
    row = y - 0.5
    tied = ((row == np.floor(row)) & (row >= extent[0]) & (row < extent[1])) & (
        (start[:, 1] == y) | ((start[:, 1] < y) & (end[successor, 1] < y))
    )
    return np.unique(
        edge_polygon[tied] * (extent[1] - extent[0]) + row[tied].astype(np.intp) - extent[0]
    )


def _crossing_spans(
    start: np.ndarray,
    end: np.ndarray,
    edge_polygon: np.ndarray,
    extent: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair each polygon's crossings of every tile row's center line into inside spans.

    An edge crosses the rows whose centers lie in ``[lower y, upper y)``. Returns each
    non-empty span's key ``polygon * height + row`` and its first and stop columns, in grid
    columns, covering the centers strictly between two consecutive crossings.
    """
    lower_y = np.minimum(start[:, 1], end[:, 1])
    upper_y = np.maximum(start[:, 1], end[:, 1])
    first_row = np.maximum(np.ceil(lower_y - 0.5), extent[0]).astype(np.intp)
    n_rows = np.minimum(np.ceil(upper_y - 0.5), extent[1]).astype(np.intp) - first_row
    crossed = n_rows > 0
    #
    # measure from the lower endpoint and divide last, so a crossing that lands on a vertex
    # or on a center of half-integer geometry is exact
    #
    (x0, y0), (x1, y1) = start[crossed].T, end[crossed].T
    lower_x, lower_y = np.where(y0 < y1, x0, x1), lower_y[crossed]
    run, rise = x1 - x0, y1 - y0
    edge, rows = _expand_ranges(first_row[crossed], n_rows[crossed])
    xs = lower_x[edge] + (rows + 0.5 - lower_y[edge]) * run[edge] / rise[edge]
    key = edge_polygon[crossed][edge] * (extent[1] - extent[0]) + rows - extent[0]
    #
    # every closed ring crosses a row an even number of times, so sorted crossings pair up
    #
    order = np.lexsort((xs, key))
    xs, key = xs[order], key[order]
    col_start = np.maximum(np.floor(xs[0::2] - 0.5) + 1, extent[2]).astype(np.intp)
    col_stop = np.minimum(np.ceil(xs[1::2] - 0.5), extent[3]).astype(np.intp)
    keep = col_start < col_stop
    return key[0::2][keep], col_start[keep], col_stop[keep]


def _contained_spans(
    polygons: np.ndarray, keys: np.ndarray, extent: tuple[int, int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a one-pixel span for every center a keyed polygon contains in its keyed row.

    ``keys`` are ``polygon * height + row`` with ``row`` tile-local; the spans carry the
    same keys and grid columns. :func:`shapely.contains_xy` decides each center within the
    polygon's bounds.
    """
    height = extent[1] - extent[0]
    polygon, row = keys // height, keys % height
    xmin, _, xmax, _ = shapely.bounds(polygons[polygon]).T
    first_col = np.maximum(np.floor(xmin - 0.5) + 1, extent[2]).astype(np.intp)
    n_cols = np.maximum(np.minimum(np.ceil(xmax - 0.5), extent[3]) - first_col, 0)
    owner, cols = _expand_ranges(first_col, n_cols.astype(np.intp))
    inside = shapely.contains_xy(
        polygons[polygon[owner]], cols + 0.5, row[owner] + extent[0] + 0.5
    )
    return keys[owner][inside], cols[inside], cols[inside] + 1


def _scanline_spans(
    geometries: np.ndarray, extent: tuple[int, int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find the tile-local column spans each geometry covers in each tile row.

    Returns the geometry index, row, first column, and stop column of every non-empty span,
    in tile-local indices. Each polygon part of a geometry contributes spans covering exactly
    the pixels whose centers lie inside it, so holes and boundary centers stay outside and
    the parts of one geometry may overlap. Rows where a part's boundary runs along or turns
    back on the center line are decided by :func:`shapely.contains_xy` at each center.
    """
    polygons, polygon_geometry = _polygon_parts(geometries)
    start, end, edge_polygon, successor = _ring_edges(polygons)
    tied = _tied_rows(start, end, edge_polygon, successor, extent)
    key, col_start, col_stop = _crossing_spans(start, end, edge_polygon, extent)
    if tied.size:
        untied = ~np.isin(key, tied)
        tied_key, tied_start, tied_stop = _contained_spans(polygons, tied, extent)
        key = np.r_[key[untied], tied_key]
        col_start = np.r_[col_start[untied], tied_start]
        col_stop = np.r_[col_stop[untied], tied_stop]
    #
    height = extent[1] - extent[0]
    return (
        polygon_geometry[key // height],
        key % height,
        col_start - extent[2],
        col_stop - extent[2],
    )


def _fill_by_pixel_center(
    geometries: np.ndarray,
    labels: np.ndarray,
    extent: tuple[int, int, int, int],
    dtype: type[np.generic],
) -> np.ndarray:
    """Fill each geometry's label into the tile pixels whose centers it contains, in row order.

    ``extent`` is the tile as ``(row_start, row_stop, col_start, col_stop)`` in grid
    indices. Pixel ``(row, col)`` has its center at ``(col + 0.5, row + 0.5)``. Each geometry
    fills, tile row by tile row, the runs of pixels whose centers lie inside it, and a later
    geometry overwrites an earlier one where they overlap.
    """
    width = extent[3] - extent[2]
    out = np.zeros((extent[1] - extent[0], width), dtype=dtype)
    geom, rows, col_start, col_stop = _scanline_spans(geometries, extent)
    if not geom.size:
        return out
    #
    # order spans by row and start column; a span overlaps an earlier one in its row when
    # it starts before the furthest stop so far, and rows never compare across one another
    #
    starts = rows * width + col_start
    order = np.argsort(starts)
    geom, rows, col_start, col_stop = (a[order] for a in (geom, rows, col_start, col_stop))
    furthest = np.maximum.accumulate(rows * width + col_stop)
    overlaps = np.r_[False, starts[order][1:] < furthest[:-1]]
    bounds = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1], True])
    #
    # a row holds few spans, so its columns are expanded inline; calling _expand_ranges per
    # row costs about half the fill of a large region in call overhead
    #
    for lo, hi in pairwise(bounds):
        lengths = col_stop[lo:hi] - col_start[lo:hi]
        cols = np.arange(lengths.sum()) + np.repeat(
            col_start[lo:hi] - (np.cumsum(lengths) - lengths), lengths
        )
        if not overlaps[lo:hi].any():
            out[rows[lo], cols] = np.repeat(labels[geom[lo:hi]], lengths)
            continue
        # where spans overlap the later geometry wins; ufunc.at keeps the maximum per pixel
        winner = np.full(width, -1, dtype=np.intp)
        np.maximum.at(winner, cols, np.repeat(geom[lo:hi], lengths))
        filled = winner >= 0
        out[rows[lo], filled] = labels[winner[filled]]
    #
    return out


def _tiled_fill(
    geometries: np.ndarray, labels: np.ndarray, shape: tuple[int, int], dtype: type[np.generic]
) -> da.Array:
    """Assemble the pixel-center fill as a dask array with one block per square tile.

    One :class:`shapely.STRtree` query pairs every tile with the geometries intersecting it.
    A tile with such geometries becomes one delayed :func:`_fill_by_pixel_center` task over
    them in row order; any other tile is background zeros. Null and empty geometries are
    never indexed, so they fill nothing.
    """
    row_edges = [*range(0, shape[0], SpatialCONST.LABEL_TILE_SIZE), shape[0]]
    col_edges = [*range(0, shape[1], SpatialCONST.LABEL_TILE_SIZE), shape[1]]
    extents = [
        (r0, r1, c0, c1) for r0, r1 in pairwise(row_edges) for c0, c1 in pairwise(col_edges)
    ]
    #
    # pair tiles with geometries, ordered by tile and then by row within each tile
    #
    tiles = shapely.box(*np.array([(c0, r0, c1, r1) for r0, r1, c0, c1 in extents]).T)
    tile_idx, geom_idx = shapely.STRtree(geometries).query(tiles, predicate="intersects")
    order = np.lexsort((geom_idx, tile_idx))
    tile_idx, geom_idx = tile_idx[order], geom_idx[order]
    bounds = np.searchsorted(tile_idx, np.arange(len(extents) + 1))
    #
    blocks = []
    for i, (r0, r1, c0, c1) in enumerate(extents):
        hits = geom_idx[bounds[i] : bounds[i + 1]]
        if not hits.size:
            blocks.append(da.zeros((r1 - r0, c1 - c0), dtype=dtype))
            continue
        task = dask.delayed(_fill_by_pixel_center)(
            geometries[hits], labels[hits], (r0, r1, c0, c1), dtype
        )
        blocks.append(da.from_delayed(task, shape=(r1 - r0, c1 - c0), dtype=dtype))
    #
    n_cols = len(col_edges) - 1
    return da.block([blocks[i : i + n_cols] for i in range(0, len(blocks), n_cols)])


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
    """Rasterize geometries to a labels spatial image.

    Pixel edges lie on integers, and a pixel takes a geometry's label when its center, at
    index plus one half on each axis, lies inside the geometry; a center exactly on the
    boundary is outside. Holes stay background, and where geometries overlap the later row
    wins. Only polygon parts fill, so multipart geometries and collections fill through their
    polygons, and lines and unbuffered points fill nothing. The grid starts at the origin, and
    geometry outside ``shape`` is clipped. The output carries the transformations of ``gdf``,
    so it sits beside the shapes it came from in a :class:`~spatialdata.SpatialData` object.
    When ``coordinate_system`` is given, the raster is already in that system and carries an
    identity transformation to it instead.

    The image is computed lazily in fixed-size square tiles, one dask chunk per tile, with
    smaller tiles along the bottom and right edges. Each tile is an independent task.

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
        A dask-backed labels spatial image with dimensions ``(y, x)``.
    """
    transformations = (
        _get_transformations(gdf)
        if coordinate_system is None
        else {coordinate_system: Identity()}
    )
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
    out = _tiled_fill(gdf.geometry.to_numpy(), labels, shape, dtype)
    #
    return Labels2DModel.parse(out, dims=("y", "x"), transformations=transformations)


def _chunk_footprints(
    chunk: np.ndarray, y0: int, x0: int, background: int
) -> dict[int, tuple[int, shapely.Geometry]]:
    """Map every label in one raster chunk to its pixel count and exact footprint piece.

    Footprints are in whole-raster pixel-edge space: pixel ``(row, col)`` spans
    ``x0 + col`` to ``x0 + col + 1`` and ``y0 + row`` to ``y0 + row + 1``. The boundary
    between two horizontally or vertically adjacent pixels of different values is one unit
    edge, owned by each non-background side. Unit edges meet only at lattice points, so each
    label's edges are noded linework that GEOS polygonizes into faces. A face lies wholly
    inside or outside its label, so one pixel per face decides whether it is kept; this
    also drops an enclosed hole whose ring touches the shell, which build-area's even-odd
    nesting would fill. Kept faces share no edge, so a label with several is a valid
    multipolygon whose parts touch only at corners.
    """
    chunk = np.asarray(chunk)
    values, codes, counts = np.unique(chunk, return_inverse=True, return_counts=True)
    keep = values != background
    values, counts = values[keep], counts[keep]
    #
    if not values.size:
        return {}
    #
    # codes index the kept labels; background and padding take -1, which no label holds
    codes = np.where(keep, np.cumsum(keep) - 1, -1)[codes.reshape(chunk.shape)]
    #
    # vertical edges sit between horizontal neighbours: x is the edge column, y the row
    padded = np.pad(codes, ((0, 0), (1, 1)), constant_values=-1)
    rows, cols = np.nonzero(padded[:, 1:] != padded[:, :-1])
    vertical = np.stack([cols, rows, cols, rows + 1], axis=-1).reshape(-1, 2, 2)
    vertical_owners = (padded[rows, cols], padded[rows, cols + 1])
    #
    # horizontal edges sit between vertical neighbours: y is the edge row, x the column
    padded = np.pad(codes, ((1, 1), (0, 0)), constant_values=-1)
    rows, cols = np.nonzero(padded[1:] != padded[:-1])
    horizontal = np.stack([cols, rows, cols + 1, rows], axis=-1).reshape(-1, 2, 2)
    horizontal_owners = (padded[rows, cols], padded[rows + 1, cols])
    #
    # every edge once per side; background sides own nothing
    edges = np.concatenate([vertical, vertical, horizontal, horizontal]) + np.array([x0, y0])
    owners = np.concatenate([*vertical_owners, *horizontal_owners])
    owned = owners >= 0
    edges, owners = edges[owned], owners[owned]
    #
    order = np.argsort(owners, kind="stable")
    lines = shapely.multilinestrings(shapely.linestrings(edges[order]), indices=owners[order])
    #
    faces, index = shapely.get_parts(shapely.polygonize(lines[:, None]), return_index=True)
    x, y = shapely.get_coordinates(shapely.point_on_surface(faces)).T
    rows, cols = np.floor(y).astype(int) - y0, np.floor(x).astype(int) - x0
    inside = codes[rows, cols] == index
    faces, index = faces[inside], index[inside]
    #
    pieces = shapely.multipolygons(faces, indices=index)
    single = np.flatnonzero(np.bincount(index, minlength=values.size) == 1)
    pieces[single] = faces[np.searchsorted(index, single)]
    #
    return {
        int(lab): (int(count), piece)
        for lab, count, piece in zip(values, counts, pieces, strict=True)
    }


def mask_to_geom(
    labels: DataArray,
    *,
    background: int = 0,
    min_pixels: int = 1,
    crs: str | None = None,
    batch_size: int = 8,
) -> gpd.GeoDataFrame:
    """Convert a labels element into one exact pixel-footprint geometry per label.

    Each geometry covers exactly the pixels holding its label, in the raster's own pixel
    coordinates: a pixel spans half a spacing to either side of its center, so for a labels
    element parsed by the SpatialData labels model pixel edges fall on integers and centers
    at index plus one half. Each chunk converts as its own dask task on the active
    scheduler's workers, and the results of ``batch_size`` chunks are gathered per dask call,
    so a labels element larger than memory converts without being loaded whole.

    Args:
        labels: A 2-D labels element, backed by a dask or a numpy array.
        background: The label value that is not a region and gets no geometry.
        min_pixels: The smallest pixel count a label must reach to be kept.
        crs: The coordinate reference system to set on the returned frame.
        batch_size: The number of chunks converted together in one dask call.

    Raises:
        :class:`~.ChunkBatchSizeError`: If ``batch_size`` is less than one.

    Returns:
        A frame with a ``label`` column and a ``geometry`` column, sorted by label. Each
        geometry is a polygon with interiors for holes, or a multipolygon for a label whose
        pixels touch only at corners. A raster holding only the background gives an empty
        frame with both columns.

    Example:
        >>> import numpy as np
        >>> from spatialdata.models import Labels2DModel
        >>> from sidus.tools.spatial import mask_to_geom
        >>> labels = Labels2DModel.parse(np.array([[0, 2, 2], [0, 0, 1]]))
        >>> gdf = mask_to_geom(labels)
        >>> gdf["label"].tolist()
        [1, 2]
        >>> gdf.geometry.bounds.to_numpy().tolist()
        [[2.0, 1.0, 3.0, 2.0], [1.0, 0.0, 3.0, 1.0]]
    """
    counts = defaultdict(int)
    pieces = defaultdict(list)
    #
    for footprints in _map_chunks(
        labels, _chunk_footprints, background, batch_size=batch_size
    ):
        for lab, (count, piece) in footprints.items():
            counts[lab] += count
            pieces[lab].append(piece)
    #
    # only labels crossing chunk edges have several pieces to dissolve
    kept = sorted(lab for lab, count in counts.items() if count >= min_pixels)
    geometries = [
        shapely.union_all(pieces[lab]) if len(pieces[lab]) > 1 else pieces[lab][0]
        for lab in kept
    ]
    #
    # pixel edges to the raster's coordinates; origin and spacing are in (y, x) order
    props = ImageProperties.from_spatial_image(labels)
    (sy, sx), (oy, ox) = props.spacing, props.origin
    geometries = shapely.transform(
        geometries, lambda xy: xy * (sx, sy) + (ox - sx / 2, oy - sy / 2)
    )
    #
    return gpd.GeoDataFrame(
        {"label": np.array(kept, dtype=labels.dtype), "geometry": geometries},
        geometry="geometry",
        crs=crs,
    )
