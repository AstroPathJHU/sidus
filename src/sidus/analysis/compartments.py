"""Count cells in tissue compartments and measure the area of each compartment.

A compartment is the inside or the outside of one annotation layer, such as the tumor, or
a fixed band of distance to it, within an analysis area built from other layers, such as
good tissue. Distances are negative inside a layer. A buffer moves a layer's edge before
its inside or outside is taken: -100 microns keeps the tumor more than 100 microns inside
its drawn edge. Cells are placed from the distance columns of a table, and areas come from
buffering the same layer polygons by the same distances, so counts and areas move together.

A layer counts on a sample only where the sample's annotation shapes hold its polygon: a
sample without the tumor polygon has no tumor compartments, whatever its distance columns
hold, and an analysis-area layer it lacks is left out of its analysis area.

Cells are counted for every phenotype: all cells, the lineage values and markers of the
table, phenotypes combining these and true/false columns with ``&``, ``|``, and ``~``, and
any combination of these that must all hold. :mod:`sidus.analysis.ratios` divides one
count by another count or by an area, sample by sample.
"""

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
import shapely
from anndata import AnnData
from spatialdata import SpatialData
from spatialdata.models import TableModel

from sidus.analysis._phenotypes import BaseName, base_names, parse_phenotype
from sidus.logging._log_constants import WARN
from sidus.logging.exceptions import CompartmentInputError
from sidus.logging.warnings import sidus_warning
from sidus.shared._constants import SIDUSCONST, CompartmentCONST
from sidus.tools._query._expr import Predicate
from sidus.tools.handlers._tables import TablesAnalyzer
from sidus.tools.query_api import query, query_mask
from sidus.utils._tables import get_sidus_keys
from sidus.utils.sdata_utils import sidus_element_label


def phenotype_label(phenotypes: Sequence[str]) -> str:
    """Name a combination of phenotypes, a ``~`` before a name marking one not held.

    One phenotype held keeps its name; otherwise each name is marked ``+`` or ``-``, as in
    ``"CD8+ CXCL13-"``. No phenotype, or only ``all_cells``, is ``all_cells``.
    """
    names = [name for name in phenotypes if name != CompartmentCONST.ALL_CELLS]
    if not names:
        return CompartmentCONST.ALL_CELLS
    if len(names) == 1 and not names[0].startswith(CompartmentCONST.NEGATION):
        return names[0]
    return " ".join(
        name[1:] + CompartmentCONST.NEGATIVE_MARK
        if name.startswith(CompartmentCONST.NEGATION)
        else name + CompartmentCONST.POSITIVE_MARK
        for name in names
    )


@dataclass(frozen=True)
class Compartment:
    """One compartment: the cells at signed distance in (low, high] microns to ``layer``.

    A compartment with a ``side`` is the inside or the outside of ``layer`` once a buffer
    has moved its edge: inside keeps the distances up to the buffer, outside those beyond
    it. A compartment with ``low`` and ``high`` bounds is a fixed band that takes no
    buffer, and one with no layer is the whole analysis area.

    Args:
        name: The compartment name.
        layer: The annotation layer the distance is measured to; ``None`` for the whole
            analysis area.
        side: ``"inside"`` or ``"outside"`` the layer, or ``None`` for a fixed band.
        low: A fixed band's lower bound in microns, excluded; ``None`` leaves it unbounded.
        high: A fixed band's upper bound in microns, included; ``None`` leaves it
            unbounded.
    """

    name: str
    layer: str | None = None
    side: str | None = None
    low: float | None = None
    high: float | None = None

    @classmethod
    def from_config(cls, name: str, config: Mapping[str, Any]) -> "Compartment":
        """Build a compartment from a mapping: ``layer`` and ``side``, or a fixed band.

        A fixed band has ``layer``, ``min``, and ``max``; ``{}`` is the whole analysis area.

        Raises:
            CompartmentInputError: If the mapping has other keys, a side or bounds without
                a layer, a layer without either, both, an unknown side, a bound that is
                not a number, or bounds that keep no distance.
        """
        if unknown := sorted(set(config) - CompartmentCONST.COMPARTMENT_KEYS):
            raise CompartmentInputError(CompartmentInputError.UNKNOWN_KEYS, name, unknown)
        layer, side = config.get(CompartmentCONST.LAYER), config.get(CompartmentCONST.SIDE)
        has_bounds = CompartmentCONST.MIN in config or CompartmentCONST.MAX in config
        if layer is None:
            if side is not None or has_bounds:
                raise CompartmentInputError(CompartmentInputError.BOUND_WITHOUT_LAYER, name)
            return cls(name)
        if side is not None and has_bounds:
            raise CompartmentInputError(CompartmentInputError.SIDE_AND_BOUNDS, name)
        if side is not None:
            if side not in CompartmentCONST.SIDES:
                raise CompartmentInputError(CompartmentInputError.BAD_SIDE, name, side)
            return cls(name, layer, side)
        if not has_bounds:
            raise CompartmentInputError(CompartmentInputError.LAYER_WITHOUT_SIDE, name, layer)
        low = cls._bound(name, CompartmentCONST.MIN, config.get(CompartmentCONST.MIN))
        high = cls._bound(name, CompartmentCONST.MAX, config.get(CompartmentCONST.MAX))
        band = cls(name, layer, low=low, high=high)
        low_um, high_um = band.bounds()
        if low_um >= high_um:
            raise CompartmentInputError(CompartmentInputError.EMPTY_BAND, name, low, high)
        return band

    @staticmethod
    def _bound(name: str, key: str, value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, Real):
            raise CompartmentInputError(CompartmentInputError.BAD_BOUND, name, key, value)
        return float(value)

    @property
    def takes_buffer(self) -> bool:
        """Whether a buffer moves this compartment's edge: only an inside or an outside."""
        return self.side is not None

    def bounds(self, buffer: float = 0.0) -> tuple[float, float]:
        """Return the (low, high) bounds in microns at ``buffer``, unbounded as infinities."""
        if self.side == CompartmentCONST.INSIDE:
            return -math.inf, buffer
        if self.side == CompartmentCONST.OUTSIDE:
            return buffer, math.inf
        low = -math.inf if self.low is None else self.low
        high = math.inf if self.high is None else self.high
        return low, high

    def as_config(self) -> dict[str, Any]:
        """Return the compartment as the mapping it was built from."""
        config = {
            CompartmentCONST.LAYER: self.layer,
            CompartmentCONST.SIDE: self.side,
            CompartmentCONST.MIN: self.low,
            CompartmentCONST.MAX: self.high,
        }
        return {key: value for key, value in config.items() if value is not None}


@dataclass(frozen=True)
class AnalysisArea:
    """The tissue counted: the overlap of the ``include`` layers less the ``exclude`` layers.

    Args:
        include: The layers whose overlap is the analysis area.
        exclude: The layers cut out of it.
    """

    include: tuple[str, ...]
    exclude: tuple[str, ...] = ()

    @classmethod
    def from_config(cls, config: Mapping[str, str | Sequence[str]]) -> "AnalysisArea":
        """Build the area from a mapping with the keys ``include`` and ``exclude``.

        Raises:
            CompartmentInputError: If the mapping has other keys or includes no layer.
        """
        if unknown := sorted(set(config) - CompartmentCONST.AREA_KEYS):
            raise CompartmentInputError(CompartmentInputError.AREA_KEYS, unknown)

        def _layers(key: str) -> tuple[str, ...]:
            layers = config.get(key, ())
            return (layers,) if isinstance(layers, str) else tuple(layers)

        include = _layers(CompartmentCONST.INCLUDE)
        if not include:
            raise CompartmentInputError(CompartmentInputError.NO_INCLUDED_LAYER)
        return cls(include, _layers(CompartmentCONST.EXCLUDE))


class _SampleGeometry:
    """One sample's annotation layers and analysis area, in pixels.

    The buffers cut from each layer are kept, so a distance change only buffers the
    distances it has not seen.
    """

    def __init__(self, layers: Mapping[str, shapely.Geometry], area: AnalysisArea) -> None:
        self.layers = dict(layers)
        self._buffers: dict[tuple[str, float], shapely.Geometry] = {}
        # the analysis area: the included layers this sample holds, less the excluded ones
        included = [self.layers[layer] for layer in area.include if layer in self.layers]
        excluded = [self.layers[layer] for layer in area.exclude if layer in self.layers]
        self.area = shapely.intersection_all(included) if included else None
        if self.area is not None and excluded:
            self.area = self.area.difference(shapely.union_all(excluded))

    def _within(self, layer: str, distance: float) -> shapely.Geometry:
        """The region at signed distance at most ``distance`` pixels from ``layer``."""
        key = (layer, distance)
        if key not in self._buffers:
            self._buffers[key] = self.layers[layer].buffer(distance)
        return self._buffers[key]

    def band(self, layer: str | None, low: float, high: float) -> shapely.Geometry | None:
        """The analysis area at distance in (``low``, ``high``] pixels from ``layer``.

        ``None`` when the sample has no analysis area or lacks ``layer``.
        """
        if self.area is None or (layer is not None and layer not in self.layers):
            return None
        if layer is None:
            return self.area
        region = self.area
        if not math.isinf(high):
            region = region.intersection(self._within(layer, high))
        if not math.isinf(low):
            region = region.difference(self._within(layer, low))
        return region


def signed_distance(geometry: shapely.Geometry, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return each point's distance to the boundary of ``geometry``, negative inside it.

    Args:
        geometry: The polygon or multipolygon to measure to.
        x: The points' x coordinates.
        y: The points' y coordinates, in the units of ``geometry``.

    Returns:
        The signed distances, ``NaN`` where a coordinate is missing.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    shapely.prepare(geometry)
    distance = shapely.distance(geometry.boundary, shapely.points(x, y))
    inside = shapely.contains_xy(geometry, x, y)
    return np.where(inside, -distance, distance)


def default_distance_column(layer: str) -> str:
    """Return the distance column of a layer: ``tdist`` for the tumor, else ``<layer>_dist``.

    Spaces in the layer name become underscores, so ``good tissue`` reads
    ``good_tissue_dist``.
    """
    if layer == CompartmentCONST.TUMOR_LAYER:
        return CompartmentCONST.TUMOR_DISTANCE
    return layer.replace(" ", "_") + CompartmentCONST.DISTANCE_SUFFIX


class CompartmentCounts(TablesAnalyzer):
    """Count the cells of one table in tissue compartments, and measure their areas.

    Every sample of the table is counted. When the instance is made, every phenotype is
    counted, and every compartment measured, at the drawn layer edges (buffer 0);
    :meth:`count` and :meth:`area` give any combination of phenotypes in any compartment at
    any buffer, computed once and kept.

    Args:
        data: The :class:`~spatialdata.SpatialData` holding the cells table and each
            sample's annotation shapes, ``sampleid_<id>_annotations``.
        phenotypes: Phenotypes to count besides all cells and the base names, as a mapping
            of name to expression, or a sequence of expressions each named by itself. An
            expression combines base names with ``&``, ``|``, ``~``, and parentheses, such
            as ``"CD8 & ~MANApos_global"``, or is a predicate built with
            :func:`~sidus.tools.where`. A base name is a value of ``lineage_column``, a
            marker of ``marker_column``, or a true/false column, and is read from the first
            of these that holds it. Lineage values and markers are always counted; a
            true/false column is counted once an expression uses it.
        tables: The cells table to count, such as a merged project table.
        compartments: A mapping of compartment name to its definition:
            ``{"layer": ..., "side": "inside"}`` or ``"outside"`` for the inside or outside
            of a layer, whose edge a buffer moves; ``{"layer": ..., "min": ..., "max":
            ...}`` for the fixed band of cells with ``min < distance <= max`` microns to the
            layer, negative inside it; or ``{}`` for the whole analysis area. A ``{}``
            under the key ``"analysis_area"`` is named after the analysis area's layers that
            some sample holds, such as ``"good tissue"`` or ``"good tissue & outline"``,
            with ``" without <layer>"`` for each excluded layer. ``None`` gives tumor,
            stroma (outside the tumor), regression, outside regression, and the analysis
            area so named.
        analysis_area: A mapping of ``include`` layers, whose overlap is the tissue counted,
            and ``exclude`` layers cut out of it. ``None`` includes good tissue and the
            tissue outline.
        microns_per_pixel: The pixel size of the distance columns and the polygons.
        distance_columns: Distance columns of layers, overriding the defaults, ``tdist``
            for the tumor and ``<layer>_dist`` for others. A missing column is computed from
            the polygons and the cell locations, and written to the table.
        lineage_column: The column of lineage values, such as ``CD8`` and ``Other``.
        marker_column: The integer column whose bits hold the expression markers.
        markers: Marker names to bits, overriding the mapping the table holds in
            ``uns["astropath_keys"]``.
        **kwargs: Further keyword arguments for :class:`.TablesAnalyzer`.

    Raises:
        CompartmentInputError: If a compartment, the analysis area, the pixel size, or a
            phenotype cannot be used, or the selection resolves to no single table.
    """

    def __init__(
        self,
        data: SpatialData | AnnData,
        *,
        phenotypes: Mapping[str, str | Predicate] | Sequence[str] | None = None,
        tables: str | None = None,
        compartments: Mapping[str, Mapping[str, Any]] | None = None,
        analysis_area: Mapping[str, str | Sequence[str]] | None = None,
        microns_per_pixel: float = CompartmentCONST.DEFAULT_MICRONS_PER_PIXEL,
        distance_columns: Mapping[str, str] | None = None,
        lineage_column: str = CompartmentCONST.LINEAGE_COLUMN,
        marker_column: str = CompartmentCONST.MARKER_COLUMN,
        markers: Mapping[str, int] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(data, None, tables=tables, **kwargs)
        if microns_per_pixel <= 0:
            raise CompartmentInputError(CompartmentInputError.PIXEL_SIZE, microns_per_pixel)
        self.microns_per_pixel = float(microns_per_pixel)
        self.table_name = self._single_table()
        self.sampleid_key = get_sidus_keys(self._table)[2]
        # definitions: compartments and the analysis area
        compartments = (
            CompartmentCONST.DEFAULT_COMPARTMENTS if compartments is None else compartments
        )
        self.compartments = {
            name: Compartment.from_config(name, config)
            for name, config in compartments.items()
        }
        self.analysis_area = AnalysisArea.from_config(
            CompartmentCONST.DEFAULT_ANALYSIS_AREA if analysis_area is None else analysis_area
        )
        layers = [c.layer for c in self.compartments.values() if c.layer is not None]
        layers += [*self.analysis_area.include, *self.analysis_area.exclude]
        self.layers = list(dict.fromkeys(layers))
        self.distance_columns = {
            layer: (distance_columns or {}).get(layer, default_distance_column(layer))
            for layer in self.layers
        }
        # cached per-sample geometry and per-cell distances, reused for every buffer
        self.samples = self._table_samples()
        self._geometry = self._load_geometry()
        self._warn_absent_layers()
        self.analysis_area_name = self._area_name()
        self._name_area_compartment()
        self._cells = self._load_cells()
        self._codes = pd.Categorical(
            self._cells[self.sampleid_key].astype(str), categories=self.samples
        ).codes
        self._area_mask = self._in_area()
        # phenotypes: name to description, and the rows each keeps (None for all rows)
        self.base_names: dict[str, BaseName] = base_names(
            self._table,
            lineage_column=lineage_column,
            marker_column=marker_column,
            markers=markers,
        )
        self.phenotypes, self._phenotype_masks = self._resolve_phenotypes(phenotypes)
        # counts by (phenotypes, compartment, buffer) and areas by (compartment, buffer)
        self._count_cache: dict[tuple[tuple[str, ...], str, float], Any] = {}
        self._area_cache: dict[tuple[str, float], np.ndarray] = {}
        self._count_drawn_edges()

    @property
    def _sdata(self) -> SpatialData:
        return self.tables.sdata

    @property
    def _table(self) -> AnnData:
        return self._sdata[self.table_name]

    @property
    def counts(self) -> pd.DataFrame:
        """Every count made so far: one row per sample, compartment, buffer, and phenotype.

        A combination of phenotypes is named as by :func:`phenotype_label`, such as
        ``"CD8+ CXCL13-"``. A count is missing where the sample lacks the compartment's
        layer or any analysis area.
        """
        frames = [
            self._long_frame(name, buffer, CompartmentCONST.COUNT, values, self.label(key))
            for (key, name, buffer), values in self._count_cache.items()
        ]
        return pd.concat(frames, ignore_index=True)

    @property
    def areas(self) -> pd.DataFrame:
        """Every area measured so far: one row per sample, compartment, and buffer, in mm².

        An area is ``NaN`` where the sample lacks the compartment's layer or any analysis
        area.
        """
        frames = [
            self._long_frame(name, buffer, CompartmentCONST.AREA, values)
            for (name, buffer), values in self._area_cache.items()
        ]
        return pd.concat(frames, ignore_index=True)

    @property
    def definitions(self) -> dict[str, Any]:
        """The definitions the counts and areas were built from, to trace any result.

        Holds the table, each phenotype's definition, each compartment's configuration and
        whether a buffer moves it, the analysis area and its name, the pixel size, the
        distance column
        of each layer, and the table's ``processing`` record from
        :attr:`~anndata.AnnData.uns`, if any.
        """
        return {
            "table": self.table_name,
            "phenotypes": dict(self.phenotypes),
            "compartments": {
                name: {**c.as_config(), "takes_buffer": c.takes_buffer}
                for name, c in self.compartments.items()
            },
            "analysis_area": {
                CompartmentCONST.INCLUDE: list(self.analysis_area.include),
                CompartmentCONST.EXCLUDE: list(self.analysis_area.exclude),
                "name": self.analysis_area_name,
            },
            "microns_per_pixel": self.microns_per_pixel,
            "distance_columns": dict(self.distance_columns),
            CompartmentCONST.PROCESSING: self._table.uns.get(CompartmentCONST.PROCESSING),
        }

    @staticmethod
    def label(phenotypes: tuple[str, ...]) -> str:
        """Name a combination of phenotypes, as :func:`phenotype_label` does."""
        return phenotype_label(phenotypes)

    def combination(self, phenotypes: str | Sequence[str]) -> tuple[str, ...]:
        """Return the phenotypes a cell must hold, or not, in the order of :attr:`phenotypes`.

        Args:
            phenotypes: A phenotype name or a sequence of names, each held by the cells
                kept, or not held when it starts with ``~``. ``all_cells``, or an empty
                sequence, is every cell.

        Returns:
            The names, ``~`` before those not held, without ``all_cells`` or repeats; empty
            for every cell.

        Raises:
            CompartmentInputError: If a name is not a counted phenotype, or one is asked to
                be both held and not held.
        """
        names = [phenotypes] if isinstance(phenotypes, str) else list(phenotypes)
        held: dict[str, bool] = {}
        for raw in names:
            negative = raw.startswith(CompartmentCONST.NEGATION)
            name = raw[1:].strip() if negative else raw
            if name not in self.phenotypes or (
                negative and name == CompartmentCONST.ALL_CELLS
            ):
                raise CompartmentInputError(
                    CompartmentInputError.UNKNOWN_PHENOTYPE, raw, list(self.phenotypes)
                )
            if held.get(name, not negative) == negative:
                raise CompartmentInputError(CompartmentInputError.CONTRADICTION, name)
            held[name] = not negative
        held.pop(CompartmentCONST.ALL_CELLS, None)
        return tuple(
            name if held[name] else CompartmentCONST.NEGATION + name
            for name in self.phenotypes
            if name in held
        )

    def resolve(self, compartment: str, buffer: float = 0.0) -> tuple[Compartment, float]:
        """Return a compartment and its buffer in microns, checked.

        Raises:
            CompartmentInputError: If the compartment is unknown, the buffer is not finite,
                or the compartment takes no buffer and it is not zero.
        """
        if compartment not in self.compartments:
            raise CompartmentInputError(
                CompartmentInputError.UNKNOWN_COMPARTMENT, compartment, list(self.compartments)
            )
        chosen = self.compartments[compartment]
        if (
            isinstance(buffer, bool)
            or not isinstance(buffer, Real)
            or not math.isfinite(buffer)
        ):
            raise CompartmentInputError(CompartmentInputError.BAD_BUFFER, buffer)
        buffer = float(buffer) + 0.0  # turns -0.0 into 0.0
        if buffer and not chosen.takes_buffer:
            raise CompartmentInputError(CompartmentInputError.NO_BUFFER, compartment, buffer)
        return chosen, buffer

    def count(
        self, phenotypes: str | Sequence[str], compartment: str, buffer: float = 0.0
    ) -> pd.Series:
        """Return, by sample, the cells holding every phenotype given in a compartment.

        Args:
            phenotypes: A phenotype name, or names that must all hold, a ``~`` before one
                the cells must not hold, such as ``["CD8", "~CXCL13"]``; ``all_cells`` or
                an empty sequence counts every cell.
            compartment: The compartment name.
            buffer: Microns to move the compartment layer's edge, negative inward; only an
                inside or an outside takes one.

        Returns:
            The counts, indexed by sample; missing where the sample lacks the compartment's
            layer or any analysis area.

        Raises:
            CompartmentInputError: If a phenotype or the compartment is unknown, or the
                buffer cannot be used.
        """
        key = self.combination(phenotypes)
        chosen, buffer = self.resolve(compartment, buffer)
        cache_key = (key, chosen.name, buffer)
        if cache_key not in self._count_cache:
            in_band = self._band_mask(chosen, buffer)
            self._count_cache[cache_key] = self._count_in(
                key, in_band, self._area(chosen, buffer)
            )
        return pd.Series(
            self._count_cache[cache_key],
            index=pd.Index(self.samples, name=self.sampleid_key),
            name=self.label(key),
        )

    def area(self, compartment: str, buffer: float = 0.0) -> pd.Series:
        """Return, by sample, a compartment's area in mm² at a buffer.

        Raises:
            CompartmentInputError: If the compartment is unknown or the buffer cannot be
                used.
        """
        chosen, buffer = self.resolve(compartment, buffer)
        return pd.Series(
            self._area(chosen, buffer),
            index=pd.Index(self.samples, name=self.sampleid_key),
            name=CompartmentCONST.AREA,
        )

    def compartment_mask(self, compartment: str, buffer: float = 0.0) -> np.ndarray:
        """Return which rows of the table a compartment keeps at a buffer."""
        chosen, buffer = self.resolve(compartment, buffer)
        return self._band_mask(chosen, buffer)

    def phenotype_mask(self, phenotypes: str | Sequence[str]) -> np.ndarray:
        """Return which rows hold every phenotype given, or lack those marked ``~``."""
        return self._key_mask(self.combination(phenotypes))

    # counting

    def _count_drawn_edges(self) -> None:
        """Count every phenotype, and measure every compartment, at buffer 0."""
        for chosen in self.compartments.values():
            in_band = self._band_mask(chosen, 0.0)
            area = self._area(chosen, 0.0)
            for name in self.phenotypes:
                key = self.combination(name)
                self._count_cache[(key, chosen.name, 0.0)] = self._count_in(key, in_band, area)

    def _count_in(self, key: tuple[str, ...], in_band: np.ndarray, area: np.ndarray) -> Any:
        """Count, by sample, the rows in ``in_band`` holding every phenotype of ``key``."""
        rows = in_band & self._key_mask(key) if key else in_band
        count = pd.array(
            np.bincount(self._codes[rows], minlength=len(self.samples)), dtype="Int64"
        )
        # a sample lacking the layer or the analysis area has no count, not zero
        count[np.isnan(area)] = pd.NA
        return count

    def _key_mask(self, key: tuple[str, ...]) -> np.ndarray:
        """Return which rows hold, or lack where ``~`` marks it, every phenotype of ``key``."""
        mask = np.ones(len(self._cells), dtype=bool)
        for name in key:
            if name.startswith(CompartmentCONST.NEGATION):
                mask &= ~self._phenotype_masks[name[1:]]
            else:
                mask &= self._phenotype_masks[name]
        return mask

    def _area(self, chosen: Compartment, buffer: float) -> np.ndarray:
        """Return each sample's area in mm² at ``buffer``, ``NaN`` where undefined."""
        cache_key = (chosen.name, buffer)
        if cache_key not in self._area_cache:
            low, high = self._bounds_px(chosen, buffer)
            scale = self.microns_per_pixel**2 / CompartmentCONST.UM2_PER_MM2
            areas = np.full(len(self.samples), np.nan)
            for i, sample in enumerate(self.samples):
                region = self._geometry[sample].band(chosen.layer, low, high)
                if region is not None:
                    areas[i] = region.area * scale
            self._area_cache[cache_key] = areas
        return self._area_cache[cache_key]

    def _band_mask(self, chosen: Compartment, buffer: float) -> np.ndarray:
        """Return which rows lie in a compartment at ``buffer`` inside the analysis area."""
        if chosen.layer is None:
            return self._area_mask
        low, high = self._bounds_px(chosen, buffer)
        distance = self._distance(chosen.layer)
        with np.errstate(invalid="ignore"):
            in_band = (distance > low) & (distance <= high)
        return self._area_mask & self._cells_with(chosen.layer) & in_band

    def _bounds_px(self, chosen: Compartment, buffer: float) -> tuple[float, float]:
        low, high = chosen.bounds(buffer)
        return low / self.microns_per_pixel, high / self.microns_per_pixel

    def _long_frame(
        self,
        compartment: str,
        buffer: float,
        column: str,
        values: Any,
        phenotype: str | None = None,
    ) -> pd.DataFrame:
        frame = {
            self.sampleid_key: self.samples,
            CompartmentCONST.COMPARTMENT: compartment,
            CompartmentCONST.BUFFER: buffer,
        }
        if phenotype is not None:
            frame[CompartmentCONST.PHENOTYPE] = phenotype
        frame[column] = values
        return pd.DataFrame(frame)

    def _repeats_base_name(self, name: str, expression: str | Predicate) -> bool:
        """Return whether a phenotype only repeats a base name, such as ``{"CD8": "CD8"}``.

        Raises:
            CompartmentInputError: If the name is reserved, starts with ``~``, or takes a
                base name for another expression.
        """
        if name in CompartmentCONST.RESERVED_PHENOTYPES:
            raise CompartmentInputError(CompartmentInputError.RESERVED_PHENOTYPE, name)
        if name.startswith(CompartmentCONST.NEGATION):
            raise CompartmentInputError(CompartmentInputError.NEGATED_NAME, name)
        if name not in self.base_names:
            return False
        if isinstance(expression, str) and expression.strip() == name:
            return True
        raise CompartmentInputError(
            CompartmentInputError.BASE_NAME_REDEFINED, name, expression
        )

    def _resolve_phenotypes(
        self, phenotypes: Mapping[str, str | Predicate] | Sequence[str] | str | None
    ) -> tuple[dict[str, str], dict[str, np.ndarray | None]]:
        """Return each phenotype's description and the rows it keeps, ``None`` for all.

        All cells come first, then the lineage values and markers, then the true/false
        columns the expressions use, then ``phenotypes``.
        """
        if phenotypes is None:
            phenotypes = {}
        elif isinstance(phenotypes, str):
            phenotypes = {phenotypes: phenotypes}
        elif not isinstance(phenotypes, Mapping):
            phenotypes = {expression: expression for expression in phenotypes}
        used = [name for name, base in self.base_names.items() if base.automatic]
        defined: dict[str, tuple[Predicate, str]] = {}
        for name, expression in phenotypes.items():
            if self._repeats_base_name(name, expression):
                used.append(name)
                continue
            if isinstance(expression, str):
                predicate, names = parse_phenotype(name, expression, self.base_names)
                defined[name] = (predicate, expression.strip())
                used.extend(names)
            else:
                defined[name] = (expression, str(expression))
        predicates: dict[str, Predicate] = {}
        descriptions = {CompartmentCONST.ALL_CELLS: "all cells"}
        for name in dict.fromkeys(used):
            predicates[name] = self.base_names[name].predicate
            descriptions[name] = self.base_names[name].description
        for name, (predicate, description) in defined.items():
            predicates[name] = predicate
            descriptions[name] = description
        masks: dict[str, np.ndarray | None] = {CompartmentCONST.ALL_CELLS: None}
        for name, predicate in predicates.items():
            mask = query_mask(self._sdata, tables=self.table_name, where=predicate)
            masks[name] = np.asarray(mask, dtype=bool)
        return descriptions, masks

    # per-cell lookups

    def _cells_with(self, layer: str) -> np.ndarray:
        """Return which rows belong to a sample holding ``layer``."""
        holds = np.array([layer in self._geometry[s].layers for s in self.samples], dtype=bool)
        return holds[self._codes]

    def _distance(self, layer: str) -> np.ndarray:
        column = self.distance_columns[layer]
        if column not in self._cells:
            return np.full(len(self._cells), np.nan)
        return self._cells[column].to_numpy(dtype=float)

    def _in_area(self) -> np.ndarray:
        """Return which rows lie in their sample's analysis area."""
        has_area = np.array([self._geometry[s].area is not None for s in self.samples])
        in_area = has_area[self._codes]
        with np.errstate(invalid="ignore"):
            for layer in self.analysis_area.include:
                in_area &= ~self._cells_with(layer) | (self._distance(layer) <= 0)
            for layer in self.analysis_area.exclude:
                in_area &= ~self._cells_with(layer) | (self._distance(layer) > 0)
        return in_area

    # loading

    def _single_table(self) -> str:
        table_name = self.tables.table_name or self.tables.project_table_name
        if table_name is None:
            raise CompartmentInputError(
                CompartmentInputError.NO_SINGLE_TABLE, self.tables.get_tables_to_iter()
            )
        return table_name

    def _table_samples(self) -> list[str]:
        """Return the table's samples, in category order when the column is categorical."""
        column = self._table.obs[self.sampleid_key]
        present = set(column.astype(str).unique())
        if isinstance(column.dtype, pd.CategoricalDtype):
            return [str(c) for c in column.cat.categories if str(c) in present]
        return sorted(present)

    def _load_geometry(self) -> dict[str, _SampleGeometry]:
        """Read each sample's annotation polygons, one merged geometry per layer."""
        geometry = {}
        for sample in self.samples:
            label = sidus_element_label(sample, SIDUSCONST.ANNOTATIONS, sample_label=True)
            layers = {}
            if label in self._sdata.shapes:
                shapes = query(self._sdata, shapes=label)
                for layer, group in shapes.groupby(CompartmentCONST.LAYER_KEY, observed=True):
                    if layer in self.layers:
                        valid = shapely.make_valid(group.geometry.to_numpy())
                        layers[str(layer)] = shapely.union_all(valid)
            geometry[sample] = _SampleGeometry(layers, self.analysis_area)
        return geometry

    def _area_name(self) -> str:
        """Name the analysis area after its layers that some sample holds.

        Included layers are joined by ``" & "`` and each excluded layer adds
        ``" without <layer>"``; with no included layer held, the configured ones are named.
        """
        held = {layer for geometry in self._geometry.values() for layer in geometry.layers}
        include = [layer for layer in self.analysis_area.include if layer in held]
        exclude = [layer for layer in self.analysis_area.exclude if layer in held]
        name = CompartmentCONST.AREA_NAME_JOIN.join(include or self.analysis_area.include)
        return name + "".join(CompartmentCONST.AREA_NAME_WITHOUT + layer for layer in exclude)

    def _name_area_compartment(self) -> None:
        """Rename a ``{}`` compartment keyed ``analysis_area`` after the analysis area.

        The key is kept when another compartment already has the name.
        """
        key, name = CompartmentCONST.AREA_COMPARTMENT, self.analysis_area_name
        chosen = self.compartments.get(key)
        if chosen is None or chosen.layer is not None or name in self.compartments:
            return
        self.compartments = {
            (name if k == key else k): (replace(c, name=name) if k == key else c)
            for k, c in self.compartments.items()
        }

    def _warn_absent_layers(self) -> None:
        no_area = [s for s in self.samples if self._geometry[s].area is None]
        for layer in self.analysis_area.include:
            absent = [
                s
                for s in self.samples
                if s not in no_area and layer not in self._geometry[s].layers
            ]
            if absent:
                with sidus_warning():
                    warnings.warn(WARN.AREA_LAYER_ABSENT % (layer, absent), stacklevel=3)
        if no_area:
            with sidus_warning():
                warnings.warn(
                    WARN.NO_ANALYSIS_AREA % (no_area, list(self.analysis_area.include)),
                    stacklevel=3,
                )

    def _load_cells(self) -> pd.DataFrame:
        """Query the sample and distance columns, computing distance columns that are absent.

        Only the layers some sample holds are read; the others never count.
        """
        held = [
            layer
            for layer in self.layers
            if any(layer in self._geometry[s].layers for s in self.samples)
        ]
        for layer in held:
            if self.distance_columns[layer] not in self._table.obs:
                self._compute_distance_column(layer)
        columns = [
            self.sampleid_key,
            *dict.fromkeys(self.distance_columns[layer] for layer in held),
        ]
        cells = query(self._sdata, tables=self.table_name, column=columns)
        return cells.to_frame() if isinstance(cells, pd.Series) else pd.DataFrame(cells)

    def _compute_distance_column(self, layer: str) -> None:
        """Compute a layer's distance column from the cell locations and write it."""
        column = self.distance_columns[layer]
        xy = self._cell_xy(column)
        samples = self._table.obs[self.sampleid_key].astype(str).to_numpy()
        values = np.full(len(samples), np.nan)
        for sample, geometry in self._geometry.items():
            if layer in geometry.layers:
                rows = samples == sample
                values[rows] = signed_distance(geometry.layers[layer], *xy[rows].T)
        self._table.obs[column] = values

    def _cell_xy(self, column: str) -> np.ndarray:
        """Return each row's location, from the points or shapes the table annotates.

        Shapes are located at their centroids.
        """
        attrs = self._table.uns.get(TableModel.ATTRS_KEY, {})
        region_key = attrs.get(TableModel.REGION_KEY_KEY)
        instance_key = attrs.get(TableModel.INSTANCE_KEY)
        if region_key is None or instance_key is None:
            raise CompartmentInputError(
                CompartmentInputError.NO_COORDINATES,
                column,
                self.table_name,
                "the table annotates no element",
            )
        obs = self._table.obs
        regions = obs[region_key].astype(str).to_numpy()
        instances = obs[instance_key].astype(str).to_numpy()
        xy = np.full((len(obs), 2), np.nan)
        for label in pd.unique(regions):
            rows = regions == label
            if label in self._sdata.points:
                frame = query(self._sdata, points=label).compute()
                coords = frame[["x", "y"]].to_numpy(dtype=float)
            elif label in self._sdata.shapes:
                frame = query(self._sdata, shapes=label)
                coords = shapely.get_coordinates(frame.geometry.centroid.to_numpy())
            else:
                raise CompartmentInputError(
                    CompartmentInputError.NO_COORDINATES,
                    column,
                    self.table_name,
                    f"element '{label}' is not in the data",
                )
            ids = frame[instance_key] if instance_key in frame.columns else frame.index
            position = pd.Series(np.arange(len(ids)), index=pd.Index(ids).astype(str))
            found = position.reindex(instances[rows]).to_numpy()
            located = ~np.isnan(found)
            block = np.full((rows.sum(), 2), np.nan)
            block[located] = coords[found[located].astype(int)]
            xy[rows] = block
        return xy


def count_compartments(
    data: SpatialData | AnnData,
    phenotypes: Mapping[str, str | Predicate] | Sequence[str] | None = None,
    **kwargs,
) -> CompartmentCounts:
    """Count each phenotype's cells in each tissue compartment of every sample.

    Args:
        data: The :class:`~spatialdata.SpatialData` holding the cells table and each
            sample's annotation shapes, ``sampleid_<id>_annotations``.
        phenotypes: Phenotypes to count besides all cells and the base names, as a mapping
            of name to expression, such as ``{"MANA": "CD8 & MANApos_global"}``.
        **kwargs: Keyword arguments for :class:`CompartmentCounts`, such as ``tables``,
            ``compartments``, ``analysis_area``, and ``microns_per_pixel``.

    Returns:
        The :class:`CompartmentCounts`. Its :meth:`~CompartmentCounts.count` and
        :meth:`~CompartmentCounts.area` give any phenotypes in any compartment at any
        buffer; its ``counts`` and ``areas`` tables hold every count and area made so far,
        and its ``definitions`` record how they were built.

    Raises:
        CompartmentInputError: If a compartment, the analysis area, the pixel size, or a
            phenotype cannot be used, or the selection resolves to no single table.

    Examples:
        Two samples, each a 100 px square of good tissue around a 50 px square tumor,
        with seven cells on the midline at x = 10, 25, 30, 40, 50, 70, and 90 px. At 0.5
        microns per pixel, a buffer of -2.5 microns keeps the tumor at least 5 px inside
        its edge, with the cells at x = 30, 40, 50, and 70:

        .. code-block:: python

            from sidus.analysis import count_compartments
            from sidus.testing import CompartmentConfig, create_compartment_sdata

            sdata = create_compartment_sdata(
                CompartmentConfig(
                    obs={
                        "phenotype": [
                            "CD8",
                            "Other",
                            "CD8",
                            "CD8",
                            "Other",
                            "Other",
                            "CD8",
                        ],
                        "MANApos_global": [False, False, False, True, True, False, False],
                    }
                )
            )
            result = count_compartments(
                sdata,
                {"MANA": "CD8 & MANApos_global"},
                tables="merged_mIF",
                analysis_area={"include": ["good tissue"]},
            )
            result.count("CD8", "tumor", buffer=-2.5)
            # sampleid
            # s1    2
            # s2    2
            result.count(["CD8", "MANApos_global"], "tumor", buffer=-2.5)
            # sampleid
            # s1    1
            # s2    1
            result.area("tumor", buffer=-2.5)
            # sampleid
            # s1    0.0004
            # s2    0.0004
    """
    return CompartmentCounts(data, phenotypes=phenotypes, **kwargs)
