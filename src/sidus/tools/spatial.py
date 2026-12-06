"""Geometry joins, rasterizing geometries to labels, and vectorizing labels to geometries."""

from collections import defaultdict
from itertools import pairwise

import dask
import dask.array as da
import geopandas as gpd
import numpy as np
import shapely
from shapely.affinity import translate
from spatialdata import SpatialData
from spatialdata.models import Labels2DModel
from spatialdata.transformations import Identity, Scale, Sequence, Translation
from spatialdata.transformations._utils import _get_transformations
from xarray import DataArray

from sidus.logging.exceptions import (
    LabelDtypeRangeError,
    RasterShapeUndefinedError,
    SidusValueError,
)
from sidus.shared._constants import GeoPandasCONST, SpatialCONST
from sidus.shared._docs import _docstring
from sidus.tools.apply_transforms import apply_transforms_to_geodataframe
from sidus.tools.handlers._annotated import ShapesHandler, add_shape
from sidus.utils._images import ImageProperties, _map_chunks


def join_geoms_on_category(
    sdata: SpatialData,
    sampleid: str | None = None,
    element_id: str | None = None,
    column: str | None = None,
    label: str | None = None,
    *,
    filter_islands: bool = False,
) -> None:
    """Join the spots of a shapes element into one region per category.

    Spots that share a ``column`` value and lie next to one another merge into a region,
    and the regions are added to ``sdata`` as a new shapes element.

    Args:
        sdata: The :class:`~spatialdata.SpatialData` object to read the shapes from and
            add the regions to.
        sampleid: The sample whose shapes element and table are used.
        element_id: The shapes element to join.
        column: The table column whose categories define the regions.
        label: The label of the new shapes element. Defaults to ``<sampleid>_regions``.
        filter_islands: Whether to drop islands of spots smaller than two spots in area.
    """
    shape_data = ShapesHandler.from_inputs(
        sdata, sampleid=sampleid, shapes=element_id, column=column
    )
    shapes = shape_data.query()
    shape_w_col = next(iter(shapes.values()))
    radius = shape_w_col.radius.iloc[0]
    # merge regions with the same spot next to it, then clean up each group.
    shape_w_col[GeoPandasCONST.GEOMETRY] = shape_w_col[GeoPandasCONST.GEOMETRY].buffer(
        radius * 1.5
    )
    #
    merged_gdf = (
        shape_w_col.groupby(column, observed=True)
        .agg({GeoPandasCONST.GEOMETRY: shapely.unary_union})
        .reset_index()
    )
    #
    # grow and shrink each group by one spot radius to fill holes
    #
    merged_gdf[GeoPandasCONST.GEOMETRY] = (
        merged_gdf.set_geometry(GeoPandasCONST.GEOMETRY).buffer(radius).buffer(-radius)
    )
    if filter_islands:
        # filter regions less than two spots in size
        merged_gdf = merged_gdf.set_geometry(GeoPandasCONST.GEOMETRY).explode(
            ignore_index=True
        )
        merged_gdf["area"] = merged_gdf.geometry.area
        merged_gdf = merged_gdf[merged_gdf["area"] >= 2 * np.pi * (50 * 2) ** 2].reset_index(
            drop=True
        )
        #
        merged_gdf = merged_gdf.sort_values(by="area", ascending=False)
        merged_gdf[GeoPandasCONST.GEOMETRY] = (
            merged_gdf.set_geometry(GeoPandasCONST.GEOMETRY)
            .buffer(radius * 2.5)
            .buffer(-radius * 2.5)
        )
    #
    merged_gdf = merged_gdf.rename({column: "lname"}, axis=1).set_index("lname")
    #
    if label is None:
        label = f"{sampleid}_regions"
    add_shape(sdata, merged_gdf.set_geometry(GeoPandasCONST.GEOMETRY), label=label)


def _translate_geoms(
    geom_data: gpd.GeoDataFrame, bb: tuple[float, float] | None = None, *, inplace: bool = True
) -> gpd.GeoDataFrame:
    """Shift the geometries by ``-bb``; ``bb=None`` leaves them unchanged."""
    if bb is not None:
        if not inplace:
            geom_data = geom_data.copy()
        geom_data[GeoPandasCONST.GEOMETRY] = geom_data[GeoPandasCONST.GEOMETRY].apply(
            lambda geom: translate(geom, xoff=-bb[0], yoff=-bb[1])
        )
    return geom_data


class _GeomUtils:
    """Convert a frame's geometry column between points and polygons.

    The result lands on a full copy when ``copy`` is set, on a shallow copy when
    ``inplace`` is false, and on the input frame otherwise.
    """

    def __init__(
        self, gdf: gpd.GeoDataFrame, *, inplace: bool = True, copy: bool = False
    ) -> None:
        self._gdf = gdf
        self._inplace = inplace
        self._copy = copy

    def is_point(self) -> bool:
        """Return whether the first geometry is a point; an empty frame gives ``False``."""
        return (
            False
            if self._gdf.empty
            else (self._gdf[GeoPandasCONST.GEOMETRY].geom_type.iloc[0] == "Point")
        )

    def _wrap_inplace(self, geometry: gpd.GeoSeries) -> gpd.GeoDataFrame:
        """With ``inplace=False`` the geometry lands on a returned shallow copy.

        The non-geometry columns share memory with the input.
        """
        if not self._inplace:
            return self._gdf.set_geometry(geometry)
        #
        self._gdf[GeoPandasCONST.GEOMETRY] = geometry
        #
        return self._gdf

    def _wrap_return(self, geometry: gpd.GeoSeries) -> gpd.GeoDataFrame:
        """Place ``geometry`` on a full copy when ``copy`` is set, else as ``inplace`` says."""
        return (
            self._gdf.copy().set_geometry(geometry)
            if self._copy
            else self._wrap_inplace(geometry)
        )

    def polygons_to_points(self) -> gpd.GeoDataFrame:
        """Replace polygons with their centroids; points are returned as they are."""
        return (
            self._gdf
            if self.is_point()
            else self._wrap_return(self._gdf[GeoPandasCONST.GEOMETRY].centroid)
        )

    def points_to_polygons(self, buffer_size: float | None) -> gpd.GeoDataFrame:
        """Buffer points into polygons by ``buffer_size``, or by the ``radius`` column if None.

        Other geometries, and points with neither a size nor a column, are returned as they are.
        """
        if not self.is_point():
            return self._gdf
        #
        if buffer_size is None and GeoPandasCONST.RADIUS in self._gdf.columns:
            return self._wrap_return(
                self._gdf[GeoPandasCONST.GEOMETRY].buffer(self._gdf[GeoPandasCONST.RADIUS])
            )
        if buffer_size is not None:
            return self._wrap_return(self._gdf[GeoPandasCONST.GEOMETRY].buffer(buffer_size))
        return self._gdf


def _is_point(geom_data: gpd.GeoDataFrame) -> bool:
    """Return whether the first geometry is a point; an empty frame gives ``False``."""
    return _GeomUtils(geom_data).is_point()


def _polygons_to_points(
    geom_data: gpd.GeoDataFrame, *, inplace: bool = False
) -> gpd.GeoDataFrame:
    """Converts the geometry column to points.

    With ``inplace=False`` the centroids land on a returned shallow copy whose
    non-geometry columns share memory with the input.
    """
    return _GeomUtils(geom_data, inplace=inplace).polygons_to_points()


def _points_to_polygons(
    gdf: gpd.GeoDataFrame, buffer_size: float | None, *, inplace: bool = False
) -> gpd.GeoDataFrame:
    """Buffer point geometries into polygons.

    Points grow by ``buffer_size``, or by their ``radius`` column when none is given;
    other geometries and points with neither are left as they are. With ``inplace=False``
    the polygons land on a returned shallow copy.
    """
    return _GeomUtils(gdf, inplace=inplace).points_to_polygons(buffer_size)


def _pixel_edge_frame(image: DataArray) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``(x, y)`` spacing and first pixel corner mapping pixel edges onto ``image``.

    Pixel-edge coordinates, where pixel ``(row, col)`` spans ``col`` to ``col + 1`` and ``row``
    to ``row + 1``, map to ``image``'s coordinates as ``xy * spacing + corner``.
    """
    # origin and spacing are in (y, x) order
    props = ImageProperties.from_spatial_image(image)
    spacing = props.spacing[::-1]
    return spacing, props.origin[::-1] - spacing / 2


class _ScanlineFill:
    """Fill one tile's pixels whose centers lie inside the polygon parts of some geometries.

    ``extent`` is the tile as ``(row_start, row_stop, col_start, col_stop)`` in grid
    indices. Pixel ``(row, col)`` has its center at ``(col + 0.5, row + 0.5)``. Each polygon
    part of a geometry covers exactly the pixels whose centers lie inside it, so holes and
    boundary centers stay outside and the parts of one geometry may overlap. Every ring edge
    is held with its polygon and the edge that follows it around its ring, whose start is the
    edge's end.
    """

    def __init__(self, geometries: np.ndarray, extent: tuple[int, int, int, int]) -> None:
        self._extent = extent
        self._height = extent[1] - extent[0]
        self._width = extent[3] - extent[2]
        self._polygons, self._polygon_geometry = self._polygon_parts(geometries)
        self._start, self._end, self._edge_polygon, self._successor = self._ring_edges(
            self._polygons
        )

    @staticmethod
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
        keep = (
            shapely.get_type_id(parts) == shapely.GeometryType.POLYGON
        ) & ~shapely.is_empty(parts)
        return parts[keep], index[keep]

    @staticmethod
    def _expand_ranges(first: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Expand integer ranges to their values and the index of the range each value came from.

        Range ``i`` holds the ``counts[i]`` consecutive integers starting at ``first[i]``.
        """
        owner = np.repeat(np.arange(len(counts)), counts)
        return owner, first[owner] + np.arange(owner.size) - np.repeat(
            np.cumsum(counts) - counts, counts
        )

    @staticmethod
    def _ring_edges(
        polygons: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return every ring edge of ``polygons`` with the edge that follows it around its ring.

        Returns the start and end coordinates of each edge, the index of its polygon, and the
        index of its successor, whose start is the edge's end.
        """
        rings, ring_polygon = shapely.get_rings(polygons, return_index=True)
        coords, coord_ring = shapely.get_coordinates(rings, return_index=True)
        #
        # consecutive coordinates of one ring form an edge; a ring's last edge closes onto its
        # first
        #
        same_ring = coord_ring[1:] == coord_ring[:-1]
        edge_ring = coord_ring[:-1][same_ring]
        ring_first = np.flatnonzero(np.r_[True, edge_ring[1:] != edge_ring[:-1]])
        ring_last = np.r_[ring_first[1:], edge_ring.size] - 1
        successor = np.arange(1, edge_ring.size + 1)
        successor[ring_last] = ring_first
        return (
            coords[:-1][same_ring],
            coords[1:][same_ring],
            ring_polygon[edge_ring],
            successor,
        )

    def _boundary_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """Find the centers where a boundary meets a row's center line without crossing it.

        That happens along a horizontal edge on the center line, or at a vertex on it that is
        the upper end of both of its edges. Returns the key ``polygon * height + row``, with
        ``row`` tile-local, and the x coordinate of each such center, each twice: a zero-width
        crossing pair that keeps the row's crossing count even and splits any span around the
        center. Edges with integer coordinates never produce one.
        """
        x, y = self._end.T
        row, col = y - 0.5, x - 0.5
        on_line = (row == np.floor(row)) & (row >= self._extent[0]) & (row < self._extent[1])
        #
        peak = (
            on_line
            & (self._start[:, 1] < y)
            & (self._end[self._successor, 1] < y)
            & (col == np.floor(col))
            & (col >= self._extent[2])
            & (col < self._extent[3])
        )
        #
        # a horizontal edge covers every center from one end to the other, inclusive
        #
        flat = on_line & (self._start[:, 1] == y)
        a = np.maximum(np.ceil(np.minimum(self._start[:, 0], x) - 0.5), self._extent[2])
        a = a[flat]
        #
        b = np.minimum(np.floor(np.maximum(self._start[:, 0], x) - 0.5), self._extent[3] - 1)
        b = b[flat]
        #
        out = self._expand_ranges(a.astype(np.intp), np.maximum(b - a + 1, 0).astype(np.intp))
        #
        polygon = np.r_[self._edge_polygon[peak], self._edge_polygon[flat][out[0]]]
        rows = np.r_[row[peak], row[flat][out[0]]].astype(np.intp) - self._extent[0]
        xs = np.r_[x[peak], out[1] + 0.5]
        return np.repeat(polygon * self._height + rows, 2), np.repeat(xs, 2)

    def _crossing_spans(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pair each polygon's crossings of every tile row's center line into inside spans.

        An edge crosses the rows whose centers lie in ``[lower y, upper y)``, so a vertex on a
        center line counts once when the ring passes through it and twice when it is the lower
        end of both edges; :meth:`_boundary_centers` supplies the other ties. Returns each
        non-empty span's key ``polygon * height + row`` and its first and stop columns, in grid
        columns, covering the centers strictly between two consecutive crossings.
        """
        lower_y = np.minimum(self._start[:, 1], self._end[:, 1])
        upper_y = np.maximum(self._start[:, 1], self._end[:, 1])
        row_one = np.maximum(np.ceil(lower_y - 0.5), self._extent[0]).astype(np.intp)
        n_rows = np.minimum(np.ceil(upper_y - 0.5), self._extent[1]).astype(np.intp) - row_one
        crossed = n_rows > 0
        #
        # measure from the lower endpoint and divide last, so a crossing that lands on a vertex
        # or on a center of half-integer geometry is exact
        #
        run, rise = (self._end[crossed] - self._start[crossed]).T
        lower_x = np.where(rise > 0, self._start[crossed, 0], self._end[crossed, 0])
        lower_y = lower_y[crossed]
        edge, rows = self._expand_ranges(row_one[crossed], n_rows[crossed])
        xs = lower_x[edge] + (rows + 0.5 - lower_y[edge]) * run[edge] / rise[edge]
        key = self._edge_polygon[crossed][edge] * self._height + rows - self._extent[0]
        #
        # every closed ring crosses a row an even number of times, and a boundary center adds
        # a pair, so sorted crossings pair up and no span holds a center on the boundary
        #
        pair_key, pair_xs = self._boundary_centers()
        key, xs = np.r_[key, pair_key], np.r_[xs, pair_xs]
        order = np.lexsort((xs, key))
        xs, key = xs[order], key[order]
        col_start = np.maximum(np.floor(xs[0::2] - 0.5) + 1, self._extent[2]).astype(np.intp)
        col_stop = np.minimum(np.ceil(xs[1::2] - 0.5), self._extent[3]).astype(np.intp)
        keep = col_start < col_stop
        return key[0::2][keep], col_start[keep], col_stop[keep]

    def _spans(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Find the tile-local column spans each geometry covers in each tile row.

        Returns the geometry index, row, first column, and stop column of every non-empty span,
        in tile-local indices.
        """
        key, col_start, col_stop = self._crossing_spans()
        return (
            self._polygon_geometry[key // self._height],
            key % self._height,
            col_start - self._extent[2],
            col_stop - self._extent[2],
        )

    def fill(self, labels: np.ndarray, dtype: type[np.generic]) -> np.ndarray:
        """Fill each geometry's label into the tile pixels whose centers it contains, in row order.

        ``labels[i]`` is the label of geometry ``i``. Each geometry fills, tile row by tile
        row, the runs of pixels whose centers lie inside it, and a later geometry overwrites an
        earlier one where they overlap.
        """
        out = np.zeros((self._height, self._width), dtype=dtype)
        geom, rows, col_start, col_stop = self._spans()
        if not geom.size:
            return out
        #
        # order spans by row and start column; a span overlaps an earlier one in its row when
        # it starts before the furthest stop so far, and rows never compare across one another
        #
        starts = rows * self._width + col_start
        order = np.argsort(starts)
        geom, rows, col_start, col_stop = (a[order] for a in (geom, rows, col_start, col_stop))
        furthest = np.maximum.accumulate(rows * self._width + col_stop)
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
            winner = np.full(self._width, -1, dtype=np.intp)
            np.maximum.at(winner, cols, np.repeat(geom[lo:hi], lengths))
            filled = winner >= 0
            out[rows[lo], filled] = labels[winner[filled]]
        #
        return out


class RasterizeGeometries:
    """Rasterize geometries to a labels spatial image.

    Pixel edges lie on integers, and a pixel takes a geometry's label when its center, at
    index plus one half on each axis, lies inside the geometry; a center exactly on the
    boundary is outside. Holes stay background, and where geometries overlap the later row
    wins. Only polygon parts fill, so multipart geometries and collections fill through their
    polygons, and lines and unbuffered points fill nothing. The grid starts at the origin, or
    is the pixel grid of the image given to
    :meth:`~.RasterizeGeometries.label_matrix_from_geometries`, and geometry outside the grid
    is clipped. The output carries the transformations of ``gdf``, so it sits beside the
    shapes it came from in a :class:`~spatialdata.SpatialData` object.

    The image is computed lazily in fixed-size square tiles, one dask chunk per tile, with
    smaller tiles along the bottom and right edges. Each tile is an independent task.

    Args:
        gdf: The GeoDataFrame containing the geometries to convert.
        buffer_size: If the geometries are points, the size of the buffer to
            apply to convert them to polygons. If None, it will look for a
            "radius" column in the GeoDataFrame to use as the buffer size. If
            the geometries are not points, this parameter is ignored.
        coordinate_system: The coordinate system to rasterize in. The geometries are
            transformed into it, and the output carries an identity transformation to it.
        inverse: Whether to apply the inverse of the transformation to
            ``coordinate_system``. Used only when ``coordinate_system`` is given.
        label_col: The name of the column to use for label values. If None,
            labels will be generated as a sequence starting from 1.
        copy: Whether to copy the input GeoDataFrame or modify in place.

    Raises:
        LabelDtypeRangeError: If a label value does not fit ``dtype``.
        RasterShapeUndefinedError: If ``shape`` is not given and ``gdf`` holds
            no geometry to infer it from.

    Example:
        >>> import geopandas as gpd
        >>> import shapely
        >>> from sidus.tools.spatial import RasterizeGeometries
        >>> gdf = gpd.GeoDataFrame(geometry=[shapely.box(1, 1, 4, 4)])
        >>> labels = RasterizeGeometries(gdf).label_matrix_from_geometries()
        >>> labels.shape
        (4, 4)
        >>> int((labels.values == 1).sum())
        9
    """

    SHAPE_AND_IMAGE = "Give `shape` or `image`, not both; `image` sets the raster shape."
    IMAGE_NOT_IN_SYSTEM = (
        "`image` must carry an Identity transformation to %r, as an image queried in that "
        "coordinate system does; it carries %r."
    )

    def __init__(
        self,
        gdf: gpd.GeoDataFrame,
        *,
        buffer_size: float | None = None,
        coordinate_system: str | None = None,
        inverse: bool = False,
        label_col: str | None = None,
        copy: bool = True,
    ) -> None:
        self._transformations = (
            _get_transformations(gdf)
            if coordinate_system is None
            else {coordinate_system: Identity()}
        )
        if copy:
            gdf = gdf.copy()
        #
        _points_to_polygons(gdf, buffer_size, inplace=True)
        #
        if coordinate_system is not None:
            apply_transforms_to_geodataframe(
                gdf, coordinate_system=coordinate_system, inverse=inverse, copy=False
            )
        #
        self._gdf = gdf
        self._coordinate_system = coordinate_system
        self._label_col = label_col

    def _infer_shape(self) -> tuple[int, int]:
        """Infer the label matrix shape covering the origin to the geometries' maximum bounds."""
        _, _, maxx, maxy = self._gdf.total_bounds
        if np.isnan(maxx):
            raise RasterShapeUndefinedError
        return int(np.ceil(maxy)), int(np.ceil(maxx))

    def _label_values(self, dtype: type[np.generic]) -> np.ndarray:
        """Get labels from GeoDataFrame or generate if no column specified."""
        values = (
            np.arange(1, len(self._gdf) + 1)
            if self._label_col is None
            else self._gdf[self._label_col].to_numpy()
        )
        if values.size and (
            values.min() < np.iinfo(dtype).min or values.max() > np.iinfo(dtype).max
        ):
            raise LabelDtypeRangeError(values.min(), values.max(), dtype)
        #
        return values.astype(dtype)

    @staticmethod
    def _tile_extents(shape: tuple[int, int]) -> tuple[list[tuple[int, int, int, int]], int]:
        """Return the extents of square tiles covering ``shape`` in row-major order.

        Also returns the number of tiles in a tile row.
        """
        r_edges = [*range(0, shape[0], SpatialCONST.LABEL_TILE_SIZE), shape[0]]
        c_edges = [*range(0, shape[1], SpatialCONST.LABEL_TILE_SIZE), shape[1]]
        return [
            (r0, r1, c0, c1) for r0, r1 in pairwise(r_edges) for c0, c1 in pairwise(c_edges)
        ], len(c_edges) - 1

    @staticmethod
    def _pair_tiles(
        geometries: np.ndarray, extents: list[tuple[int, int, int, int]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pair each tile with the geometries intersecting it.

        Returns the geometry indices of all tiles, ordered by tile and then by geometry, and
        the offsets that split them per tile.
        """
        tiles = shapely.box(*np.array([(c0, r0, c1, r1) for r0, r1, c0, c1 in extents]).T)
        tile_idx, geom_idx = shapely.STRtree(geometries).query(tiles, predicate="intersects")
        order = np.lexsort((geom_idx, tile_idx))
        tile_idx, geom_idx = tile_idx[order], geom_idx[order]
        return geom_idx, np.searchsorted(tile_idx, np.arange(len(extents) + 1))

    @staticmethod
    def _fill_tile(
        geometries: np.ndarray,
        labels: np.ndarray,
        extent: tuple[int, int, int, int],
        dtype: type[np.generic],
    ) -> np.ndarray:
        """Fill one tile from the geometries intersecting it; the task behind each dask block."""
        return _ScanlineFill(geometries, extent).fill(labels, dtype)

    def _fill_tiles(
        self,
        geoms: np.ndarray,
        labels: np.ndarray,
        shape: tuple[int, int],
        dtype: type[np.generic],
    ) -> da.Array:
        """Assemble the pixel-center fill as a dask array with one block per square tile.

        One :class:`~shapely.STRtree` query pairs every tile with the geometries intersecting it.
        A tile with such geometries becomes one delayed :meth:`_fill_tile` task over them in
        row order; any other tile is background zeros. Null and empty geometries are never
        indexed, so they fill nothing.
        """
        extents, n_cols = self._tile_extents(shape)
        geom_idx, bounds = self._pair_tiles(geoms, extents)
        #
        blocks = []
        for i, (r0, r1, c0, c1) in enumerate(extents):
            hits = geom_idx[bounds[i] : bounds[i + 1]]
            if not hits.size:
                blocks.append(da.zeros((r1 - r0, c1 - c0), dtype=dtype))
                continue
            task = dask.delayed(self._fill_tile)(
                geoms[hits], labels[hits], (r0, r1, c0, c1), dtype
            )
            blocks.append(da.from_delayed(task, shape=(r1 - r0, c1 - c0), dtype=dtype))
        #
        return da.block([blocks[i : i + n_cols] for i in range(0, len(blocks), n_cols)])

    def _on_image_grid(
        self, image: DataArray
    ) -> tuple[np.ndarray, tuple[int, int], dict[str, Sequence]]:
        """Map the geometries into the pixel-edge frame of ``image``'s grid.

        Returns the mapped geometries, the grid's ``(y, x)`` shape, and transformations that
        carry the grid where those of the geometries' frame carry it.
        """
        if self._coordinate_system is not None:
            placement = (_get_transformations(image) or {}).get(self._coordinate_system)
            if not isinstance(placement, Identity):
                raise SidusValueError(
                    self.IMAGE_NOT_IN_SYSTEM, self._coordinate_system, placement
                )
        #
        spacing, corner = _pixel_edge_frame(image)
        geometries = shapely.transform(
            self._gdf.geometry.to_numpy(), lambda xy: (xy - corner) / spacing
        )
        to_frame = [Scale(spacing, axes=("x", "y")), Translation(corner, axes=("x", "y"))]
        transformations = {
            name: Sequence([*to_frame, transform])
            for name, transform in self._transformations.items()
        }
        shape = (image.sizes[SpatialCONST.Y], image.sizes[SpatialCONST.X])
        return geometries, shape, transformations

    def label_matrix_from_geometries(
        self,
        shape: tuple[int, int] | None = None,
        dtype: type[np.generic] = np.int32,
        image: DataArray | None = None,
    ) -> DataArray:
        """Rasterize the geometries to a labels spatial image.

        Args:
            shape: The size of the output label matrix as (height, width). If None,
                the size will be inferred from the bounds of the geometries.
            dtype: The data type of the output label matrix.
            image: An image whose pixel grid the labels take. With ``coordinate_system``, it is
                an image queried in that coordinate system: its pixel-center ``y`` and ``x``
                coordinates lie there, and it carries an Identity transformation to it. Without
                one, its coordinates lie in the geometries' own frame. A pixel takes a
                geometry's label when the image pixel of the same index has its center inside
                the geometry.

        Returns:
            A dask-backed labels spatial image with dimensions ``(y, x)``. Given ``image``, it
            has the image's ``y`` and ``x`` size, and its transformations place each pixel on
            the image pixel of the same index.

        Raises:
            LabelDtypeRangeError: If a label value does not fit ``dtype``.
            RasterShapeUndefinedError: If neither ``shape`` nor ``image`` is given and ``gdf``
                holds no geometry to infer a shape from.
            SidusValueError: If both ``shape`` and ``image`` are given, or if ``image`` carries
                no Identity transformation to ``coordinate_system``.
        """
        if shape is not None and image is not None:
            raise SidusValueError(self.SHAPE_AND_IMAGE)
        #
        geometries, transformations = self._gdf.geometry.to_numpy(), self._transformations
        if image is not None:
            geometries, shape, transformations = self._on_image_grid(image)
        #
        shape = shape or self._infer_shape()
        raster = self._fill_tiles(geometries, self._label_values(dtype), shape, dtype)
        #
        return Labels2DModel.parse(
            raster, dims=SpatialCONST.LABEL_DIMS_2D, transformations=transformations
        )


@_docstring.interpd
def label_matrix_from_geometries(
    gdf: gpd.GeoDataFrame,
    *,
    buffer_size: float | None = None,
    coordinate_system: str | None = None,
    inverse: bool = False,
    label_col: str | None = None,
    copy: bool = True,
    shape: tuple[int, int] | None = None,
    dtype: type[np.generic] = np.int32,
    image: DataArray | None = None,
) -> DataArray:
    """Rasterize geometries to a labels spatial image.

    Args:
        %{RasterizeGeometries:args}s
        shape: The size of the output label matrix as (height, width). If None,
            the size will be inferred from the bounds of the geometries.
        dtype: The data type of the output label matrix.
        image: An image whose pixel grid the labels take. With ``coordinate_system``, it is an
            image queried in that coordinate system: its pixel-center ``y`` and ``x``
            coordinates lie there, and it carries an Identity transformation to it. Without
            one, its coordinates lie in the geometries' own frame. A pixel takes a geometry's
            label when the image pixel of the same index has its center inside the geometry.

    Raises:
        LabelDtypeRangeError: If a label value does not fit ``dtype``.
        RasterShapeUndefinedError: If neither ``shape`` nor ``image`` is given and ``gdf``
            holds no geometry to infer a shape from.
        SidusValueError: If both ``shape`` and ``image`` are given, or if ``image`` carries no
            Identity transformation to ``coordinate_system``.

    Returns:
        A dask-backed labels spatial image with dimensions ``(y, x)``. Given ``image``, it has
        the image's ``y`` and ``x`` size, and its transformations place each pixel on the image
        pixel of the same index.

    .. seealso::

        :class:`~.RasterizeGeometries`:
            The pixel rule, overlap order, and tiling of the raster.
    """
    return RasterizeGeometries(
        gdf,
        buffer_size=buffer_size,
        coordinate_system=coordinate_system,
        inverse=inverse,
        label_col=label_col,
        copy=copy,
    ).label_matrix_from_geometries(shape=shape, dtype=dtype, image=image)


class VectorizeLabels:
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
        ChunkBatchSizeError: If ``batch_size`` is less than one.

    Example:
        >>> import numpy as np
        >>> from spatialdata.models import Labels2DModel
        >>> from sidus.tools.spatial import VectorizeLabels
        >>> labels = Labels2DModel.parse(np.array([[0, 2, 2], [0, 0, 1]]))
        >>> gdf = VectorizeLabels(labels).mask_to_geom()
        >>> gdf["label"].tolist()
        [1, 2]
        >>> gdf.geometry.bounds.to_numpy().tolist()
        [[2.0, 1.0, 3.0, 2.0], [1.0, 0.0, 3.0, 1.0]]
    """

    def __init__(
        self,
        labels: DataArray,
        *,
        background: int = 0,
        min_pixels: int = 1,
        crs: str | None = None,
        batch_size: int = 8,
    ) -> None:
        self._labels = labels
        self._background = background
        self._min_pixels = min_pixels
        self._crs = crs
        self._batch_size = batch_size

    @staticmethod
    def _label_edges(codes: np.ndarray, y0: int, x0: int) -> tuple[np.ndarray, np.ndarray]:
        """Return every unit edge between two pixels of different codes, once per owning side.

        ``codes`` holds a chunk's labels as indices, with ``-1`` for the background. The
        boundary between two horizontally or vertically adjacent pixels of different values is
        one unit edge, owned by each non-background side. Returns each edge's start and end
        coordinates in whole-raster pixel-edge space, where pixel ``(row, col)`` spans
        ``x0 + col`` to ``x0 + col + 1`` and ``y0 + row`` to ``y0 + row + 1``, and the code of
        its owner.
        """
        # vertical edges sit between horizontal neighbours: x is the edge column, y the row
        padded = np.pad(codes, ((0, 0), (1, 1)), constant_values=-1)
        rows, cols = np.nonzero(padded[:, 1:] != padded[:, :-1])
        vert = np.stack([cols, rows, cols, rows + 1], axis=-1).reshape(-1, 2, 2)
        vertical_owners = (padded[rows, cols], padded[rows, cols + 1])
        #
        # horizontal edges sit between vertical neighbours: y is the edge row, x the column
        padded = np.pad(codes, ((1, 1), (0, 0)), constant_values=-1)
        rows, cols = np.nonzero(padded[1:] != padded[:-1])
        horiz = np.stack([cols, rows, cols + 1, rows], axis=-1).reshape(-1, 2, 2)
        horizontal_owners = (padded[rows, cols], padded[rows + 1, cols])
        #
        # every edge once per side; background sides own nothing
        edges = np.concatenate([vert, vert, horiz, horiz]) + np.array([x0, y0])
        owners = np.concatenate([*vertical_owners, *horizontal_owners])
        owned = owners >= 0
        return edges[owned], owners[owned]

    @staticmethod
    def _label_faces(
        codes: np.ndarray, edges: np.ndarray, owners: np.ndarray, y0: int, x0: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Polygonize each code's edges and keep the faces lying inside its pixels.

        Unit edges meet only at lattice points, so each code's edges are noded linework that
        GEOS polygonizes into faces. A face lies wholly inside or outside its code, so one pixel
        per face decides whether it is kept; this also drops an enclosed hole whose ring touches
        the shell, which build-area's even-odd nesting would fill. Returns the kept faces and
        the code of each, sorted by code.
        """
        order = np.argsort(owners, kind="stable")
        lines = shapely.multilinestrings(
            shapely.linestrings(edges[order]), indices=owners[order]
        )
        #
        faces, index = shapely.get_parts(shapely.polygonize(lines[:, None]), return_index=True)
        x, y = shapely.get_coordinates(shapely.point_on_surface(faces)).T
        rows, cols = np.floor(y).astype(int) - y0, np.floor(x).astype(int) - x0
        inside = codes[rows, cols] == index
        return faces[inside], index[inside]

    def _chunk_footprints(
        self, chunk: np.ndarray, y0: int, x0: int, background: int
    ) -> dict[int, tuple[int, shapely.MultiPolygon | shapely.Polygon]]:
        """Map every label in one raster chunk to its pixel count and exact footprint piece.

        Footprints are in whole-raster pixel-edge space, built from the edges between pixels of
        different labels (:meth:`~._label_edges`) polygonized into the faces inside each label
        (:meth:`~._label_faces`). Kept faces share no edge, so a label with several is a valid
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
        edges, owners = self._label_edges(codes, y0, x0)
        faces, index = self._label_faces(codes, edges, owners, y0, x0)
        #
        pieces = shapely.multipolygons(faces, indices=index)
        single = np.flatnonzero(np.bincount(index, minlength=values.size) == 1)
        pieces[single] = faces[np.searchsorted(index, single)]
        #
        return {
            int(lab): (int(count), piece)
            for lab, count, piece in zip(values, counts, pieces, strict=True)
        }

    def _footprints(
        self,
    ) -> tuple[dict[int, int], dict[int, list[shapely.MultiPolygon | shapely.Polygon]]]:
        """Gather every label's pixel count and footprint pieces across the chunks."""
        counts = defaultdict(int)
        pieces = defaultdict(list)
        #
        for footprints in _map_chunks(
            self._labels, self._chunk_footprints, self._background, batch_size=self._batch_size
        ):
            for lab, (count, piece) in footprints.items():
                counts[lab] += count
                pieces[lab].append(piece)
        #
        return counts, pieces

    def _dissolve(
        self,
        counts: dict[int, int],
        pieces: dict[int, list[shapely.MultiPolygon | shapely.Polygon]],
    ) -> tuple[list[int], list[shapely.MultiPolygon | shapely.Polygon]]:
        """Return the labels reaching ``min_pixels``, sorted, each with its pieces dissolved."""
        # only labels crossing chunk edges have several pieces to dissolve
        kept = sorted(lab for lab, count in counts.items() if count >= self._min_pixels)
        geometries = [
            shapely.union_all(pieces[lab]) if len(pieces[lab]) > 1 else pieces[lab][0]
            for lab in kept
        ]
        return kept, geometries

    def _to_raster_coordinates(
        self, geometries: list[shapely.MultiPolygon | shapely.Polygon]
    ) -> np.ndarray:
        """Map pixel-edge geometries to the raster's coordinates."""
        spacing, corner = _pixel_edge_frame(self._labels)
        return shapely.transform(geometries, lambda xy: xy * spacing + corner)

    def mask_to_geom(self) -> gpd.GeoDataFrame:
        """Convert the labels element into one pixel-footprint geometry per label.

        Returns:
            A frame with a ``label`` column and a ``geometry`` column, sorted by label. Each
            geometry is a polygon with interiors for holes, or a multipolygon for a label whose
            pixels touch only at corners. A raster holding only the background gives an empty
            frame with both columns.
        """
        kept, geometries = self._dissolve(*self._footprints())
        geo_dict = {
            GeoPandasCONST.LABEL: np.array(kept, dtype=self._labels.dtype),
            GeoPandasCONST.GEOMETRY: self._to_raster_coordinates(geometries),
        }
        return gpd.GeoDataFrame(geo_dict, geometry=GeoPandasCONST.GEOMETRY, crs=self._crs)


@_docstring.interpd
def mask_to_geom(
    labels: DataArray,
    *,
    background: int = 0,
    min_pixels: int = 1,
    crs: str | None = None,
    batch_size: int = 8,
) -> gpd.GeoDataFrame:
    """Convert a labels element into one exact pixel-footprint geometry per label.

    Args:
        %{VectorizeLabels:args}s

    Raises:
        ChunkBatchSizeError: If ``batch_size`` is less than one.

    Returns:
        A frame with a ``label`` column and a ``geometry`` column, sorted by label. Each
        geometry is a polygon with interiors for holes, or a multipolygon for a label whose
        pixels touch only at corners. A raster holding only the background gives an empty
        frame with both columns.

    .. seealso::

        :class:`~.VectorizeLabels`:
            The footprint geometry and how chunks convert.
    """
    return VectorizeLabels(
        labels, background=background, min_pixels=min_pixels, crs=crs, batch_size=batch_size
    ).mask_to_geom()
