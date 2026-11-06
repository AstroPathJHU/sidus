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


def _fill_by_pixel_center(
    geometries: np.ndarray,
    labels: np.ndarray,
    extent: tuple[int, int, int, int],
    dtype: type[np.generic],
) -> np.ndarray:
    """Fill each geometry's label into the tile pixels whose centers it contains, in row order.

    ``extent`` is the tile as ``(row_start, row_stop, col_start, col_stop)`` in grid
    indices. Pixel ``(row, col)`` has its center at ``(col + 0.5, row + 0.5)``. Only the
    pixels whose centers fall within both a geometry's bounds and the tile are tested, and a
    later geometry overwrites an earlier one where they overlap.
    """
    out = np.zeros((extent[1] - extent[0], extent[3] - extent[2]), dtype=dtype)
    #
    for geom, lab in zip(geometries, labels, strict=True):
        minx, miny, maxx, maxy = geom.bounds
        xs = (
            max(int(np.ceil(minx - 0.5)), extent[2]),
            min(int(np.floor(maxx - 0.5)) + 1, extent[3]),
        )
        ys = (
            max(int(np.ceil(miny - 0.5)), extent[0]),
            min(int(np.floor(maxy - 0.5)) + 1, extent[1]),
        )
        if xs[0] >= xs[1] or ys[0] >= ys[1]:
            continue
        #
        window = out[
            ys[0] - extent[0] : ys[1] - extent[0], xs[0] - extent[2] : xs[1] - extent[2]
        ]
        xs1 = np.arange(xs[0], xs[1]) + 0.5
        ys1 = np.arange(ys[0], ys[1]) + 0.5
        window[shapely.contains_xy(geom, xs1[None, :], ys1[:, None])] = lab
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
    wins. The grid starts at the origin, and geometry outside ``shape`` is clipped. The
    output carries the transformations of ``gdf``, so it sits beside the shapes it came from
    in a :class:`~spatialdata.SpatialData` object. When ``coordinate_system`` is given, the
    raster is already in that system and carries an identity transformation to it instead.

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
