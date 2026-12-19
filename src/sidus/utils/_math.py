"""Math helpers for binning, grid sizing, clustering, error metrics, and grouped reductions.

:func:`~.reduce_groups` reduces a flat, ragged, dense, or sparse read per group and column from
its rows' group codes, never densifying a sparse block.
"""

from collections.abc import Callable
from math import prod
from typing import Literal

import awkward as ak
import numpy as np
import pandas as pd
from scipy.sparse import csr_array, issparse, sparray, spmatrix

from sidus.logging.exceptions import GroupedReductionError
from sidus.utils._array_utils import (
    _arrow_strings,
    _has_strings,
    _mask_missing,
    factorize_present,
    is_missing,
)


def _scotts_step_size(data: np.ndarray) -> float:
    """Calculate Scott's step size for histogram binning.

    Args:
        data: Input data for which to calculate the step size.

    Returns:
        The calculated step size.
    """
    data = np.asarray(data)
    std = np.std(data)
    _step_size = 3.5 * std / np.cbrt(len(data))
    return _step_size if _step_size > 0 else np.ptp(data) / 10


EMPTY_DATA_N = 2


def _freedman_diaconis_step_size(data: np.ndarray, clip: float = 0.995) -> float:
    """Calculate Freedman-Diaconis step size for histogram binning.

    Args:
        data: Input data for which to calculate the step size.
        clip: Fraction of the data retained after clipping outliers at the
            ``(1 - clip)`` and ``clip`` percentiles.

    Returns:
        The calculated step size.
    """
    data = np.asarray(data)
    if len(data) < EMPTY_DATA_N:
        return 1.0  # fallback for tiny input

    # clip outliers (e.g., top/bottom 0.5%)
    lower, upper = np.percentile(data, [(1 - clip) * 100, clip * 100])
    clipped = data[(data >= lower) & (data <= upper)]
    if len(clipped) < EMPTY_DATA_N:
        clipped = data

    iqr = np.subtract(*np.percentile(clipped, [75, 25]))
    _step_size = 2 * iqr / np.cbrt(len(clipped))
    return _step_size if _step_size > 0 else np.ptp(clipped) / 10


def get_histogram_parameters(
    d: np.ndarray,
    step_size: float = 0,
    bounds: tuple | None = None,
) -> tuple[float, tuple[float, float]]:
    """Get the histogram parameters based on Freedman-Diaconis rule.

    Args:
        d: Input data for which to resolve histogram parameters. Must not
            be empty.
        step_size: Step size for the histogram bins. ``0`` (default)
            triggers automatic selection: Scott's rule, falling back to
            the Freedman-Diaconis rule, then ``1.0`` if both yield zero.
        bounds: Tuple of ``(min, max)`` boundary for the histogram range.
            Defaults to ``(np.min(d), np.max(d))``.

    Returns:
        Tuple of the resolved step size and bounds.

    Raises:
        ValueError: If ``d`` is empty.
    """
    d = np.asarray(d)
    if d.size == 0:
        msg = "Cannot compute histogram parameters: 'd' must not be empty."
        raise ValueError(msg)
    #
    if bounds is None:
        bounds = (np.min(d), np.max(d))
    #
    if step_size > bounds[1] - bounds[0]:
        step_size = 0
    #
    if round(step_size, 5) == 0:
        step_size = _scotts_step_size(d)
    #
    if round(step_size, 5) == 0:
        step_size = _freedman_diaconis_step_size(d)
    #
    if round(step_size, 5) == 0:
        step_size = 1.0
    #
    return step_size, bounds


def get_histogram(
    d: np.ndarray,
    step_size: float = 0,
    bounds: tuple | None = None,
    epsilon: float | None = None,
) -> tuple:
    """Calculate histogram data based on the input data.

    Args:
        d: Input data for which the histogram is calculated. Must not be
            empty.
        step_size: Step size for the histogram bins. ``0`` (default)
            triggers automatic selection; see `get_histogram_parameters`.
        bounds: Tuple of minimum and maximum boundary for the histogram
            range. Default is None, which resolves to
            ``(np.min(d), np.max(d))``.
        epsilon: Padding added to the bin-count numerator before flooring:
            ``bins = floor((max - min + epsilon) / step_size)``. Defaults
            to ``0.0``, so bin width equals `step_size` exactly (appropriate
            for continuous float data). Pass ``epsilon=1`` for integer
            count data, which makes the last bin inclusive.

    Returns:
        A tuple containing midpoints of bins, normalized density values,
        and raw counts.

    Raises:
        ValueError: If ``d`` is empty.
    """
    step_size, bounds = get_histogram_parameters(d, step_size, bounds)
    eps = 0.0 if epsilon is None else float(epsilon)
    #
    limits = np.array([bounds[0], bounds[1]])
    bins = max(1, int(np.floor((limits[1] - limits[0] + eps) / step_size)))
    #
    counts, edges = np.histogram(d, bins=bins, range=limits, density=False)
    ediff = abs(edges[1] - edges[0]) / 2
    new_edges = edges[:-1] + ediff
    return new_edges, counts / counts.sum(), counts


def relative_error(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute the relative error between two arrays.

    Args:
        x: Reference array.
        y: Array to compare against `x`.

    Returns:
        Elementwise relative error, with the denominator floored at
        ``1e-10`` to avoid division by zero near ``x == 0``.
    """
    return np.abs(x - y) / np.maximum(np.abs(x), 1e-10)


def _average_degree(adj: np.ndarray, bandwidth: float) -> float:
    """Compute the average degree of the kernelized adjacency matrix.

    Args:
        adj: Pairwise distance matrix (zero diagonal).
        bandwidth: Bandwidth parameter for the kernel.
    """
    k = np.exp(-0.5 * (adj / bandwidth) ** 2)
    return k.sum(1).mean() - 1.0


def choose_bandwidth(
    adj: np.ndarray,
    k_target: float,
    b_lo: float = 1e-6,
    b_hi: float | None = None,
    tol: float = 1e-2,
    max_iter: int = 60,
) -> float:
    """Choose bandwidth parameter b to achieve target average degree k_target.

    Args:
        adj: Pairwise distance matrix (zero diagonal).
        k_target: Target average degree.
        b_lo: Lower bound for b.
        b_hi: Upper bound for b. If None, set to (norm(adj) / n).
        tol: Tolerance for convergence.
        max_iter: Maximum number of iterations.

    Returns:
        Chosen bandwidth parameter b.
    """
    # Auto-bracket
    lo = float(b_lo)
    hi = (np.linalg.norm(adj) / max(1, adj.shape[0])) if b_hi is None else float(b_hi)

    # Guard against zero hi
    if hi <= lo:
        hi = lo * 2.0

    flo = _average_degree(adj, lo)
    fhi = _average_degree(adj, hi)

    # Expand hi until bracketed or overflow
    expand = 0
    while fhi < k_target and expand < max_iter and np.isfinite(hi):
        hi *= 2.0
        fhi = _average_degree(adj, hi)
        expand += 1

    # If still not bracketed, give up
    if flo > k_target + tol or fhi < k_target - tol:
        msg = "Could not bracket target value with given b_lo and b_hi."
        raise ValueError(msg)

    # Endpoint hits
    if abs(flo - k_target) <= tol:
        return lo
    if abs(fhi - k_target) <= tol:
        return hi

    # Bisection
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = _average_degree(adj, mid)
        if abs(fm - k_target) <= tol:
            return mid
        if fm < k_target:
            lo, flo = mid, fm
        else:
            hi, fhi = mid, fm

    return 0.5 * (lo + hi)


def cluster_means(z: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute per-cluster feature means.

    Args:
        z: Array of shape (N, D) with N samples and D features.
        labels: Array of shape (N,) with integer cluster labels. Labels
            need not be contiguous.

    Returns:
        Array of shape (K, D) with cluster means ordered by
        `np.unique(labels)`, where K is the number of unique labels.
    """
    labels = np.asarray(labels)
    uniq, lab = np.unique(labels, return_inverse=True)
    k, d = uniq.size, z.shape[1]

    sums = np.zeros((k, d), dtype=z.dtype)
    np.add.at(sums, lab, z)
    counts = np.bincount(lab, minlength=k).astype(z.dtype)

    return sums / counts[:, None]


# values cast to the accumulator's dtype per scatter step, bounding the cast copy
_SCATTER_CHUNK = 2**20


class _GroupedValues:
    """A read's present values, scattered by ``index`` into a grid of groups by columns.

    Args:
        index: Where each row of ``values`` lands, as :meth:`~numpy.ufunc.at` takes it over the
            grid, given as a tuple of group codes alone or of group codes and columns. A group
            code ``-1`` reaches no cell.
        values: The values, each missing one masked, ``None``, or ``NaN``.
        shape: The number of groups and of columns.
        present: Whether each value of a 1-D array of values is kept; without it, every one
            that is not missing is.
    """

    def __init__(
        self,
        index: tuple[np.ndarray, ...],
        values: np.ndarray,
        shape: tuple[int, int],
        present: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.index = index
        # a subclass such as an AnnData view would intercept the scatter's ufunc calls
        self.values = np.asarray(np.ma.getdata(values))
        self.live = ~is_missing(values)
        if present is not None:
            kept = present(self.values.ravel())
            self.live &= np.asarray(kept, dtype=bool).reshape(self.values.shape)
        self.shape = shape

    def _cell_counts(self, cells: np.ndarray) -> np.ndarray:
        """Return how many of ``cells``, each ``group * n_cols + col``, fall in each cell."""
        counts = np.bincount(cells, minlength=prod(self.shape))
        return counts.reshape(self.shape).astype(np.int64)

    def _scatter(self, ufunc: np.ufunc, data: np.ndarray, identity: np.generic) -> np.ndarray:
        """Return ``data`` combined under ``ufunc`` in each cell from ``identity``.

        ``data`` is shaped like the values, and each value that is not present is left out.
        """
        # one spare group row takes every value whose group code is -1
        grid = np.full((self.shape[0] + 1, self.shape[1]), identity)
        step = max(1, _SCATTER_CHUNK // max(1, data[:1].size))
        for start in range(0, len(data), step):
            rows = slice(start, start + step)
            # a chunk in the grid's own dtype keeps ufunc.at on its fast path
            chunk = np.where(self.live[rows], data[rows], identity)
            index = tuple(axis[rows] for axis in self.index)
            ufunc.at(grid, index, chunk.astype(grid.dtype, copy=False))
        return grid[:-1]

    def _accumulate(self, dtype: type) -> np.ndarray:
        """Return each cell's sum, accumulated in ``dtype``."""
        return self._scatter(np.add, self.values, dtype(0))

    def counts(self) -> np.ndarray:
        """Return how many present values each cell holds."""
        return self._scatter(np.add, self.live, np.int64(0))

    def distinct(self) -> np.ndarray:
        """Return how many distinct present values, given as integer codes, each cell holds."""
        n_cells = prod(self.shape)
        # each value's cell number, a value in the spare group row numbered past n_cells
        numbers = np.arange(n_cells + self.shape[1]).reshape(self.shape[0] + 1, self.shape[1])
        cells = numbers[self.index]
        kept = self.live & (cells < n_cells)
        cells, values = cells[kept], self.values[kept]
        n_codes = int(values.max(initial=0)) + 1
        pairs = pd.unique(cells * n_codes + values)
        return self._cell_counts(pairs // n_codes)

    def sums(self) -> np.ndarray:
        """Return each cell's sum by the dtype rules :func:`~.reduce_groups` states."""
        if self.values.dtype in (np.dtype(np.uint64), pd.UInt64Dtype()):
            return self._accumulate(np.uint64).astype(np.float64)
        return self._accumulate(np.float64 if self.values.dtype.kind == "f" else np.int64)

    def means(self) -> np.ndarray:
        """Return each cell's mean, ``NaN`` for a cell with no present value."""
        sums, counts = self._accumulate(np.float64), self.counts()
        return np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0)

    def trues(self) -> np.ndarray:
        """Return how many present values in each cell are true."""
        return self._scatter(np.add, self.values.astype(bool), np.int64(0))

    def any_true(self) -> np.ndarray:
        """Return whether any present value in each cell is true."""
        return self.trues() > 0

    def all_true(self) -> np.ndarray:
        """Return whether each cell holds a present value and every one is true."""
        counts = self.counts()
        return (self.trues() == counts) & (counts > 0)

    def extremes(self, ufunc: np.ufunc) -> np.ndarray:
        """Return each cell's extreme under ``ufunc``, ``fmin`` or ``fmax``."""
        return self._scatter(ufunc, self.values, np.float64(np.nan))


class _GroupedEntries(_GroupedValues):
    """A sparse block's stored entries over the rows naming a group, read through a predicate.

    The present values are the stored values neither missing nor rejected by ``present``; a
    cell's implicit zeros are counted apart.

    Args:
        block: The block as stored, one row per record.
        codes: Each row's group code, ``-1`` for a row naming no group.
        n_groups: The number of groups.
        present: Whether each value of a 1-D array of stored values is kept.
    """

    def __init__(
        self,
        block: spmatrix | sparray,
        codes: np.ndarray,
        n_groups: int,
        present: Callable[[np.ndarray], np.ndarray] | None,
    ) -> None:
        self.codes = codes
        self.present = present
        triplets = csr_array(block).tocoo()
        index = (codes[triplets.row], triplets.col)
        super().__init__(index, triplets.data, (n_groups, block.shape[1]), present)

    def implicit_zeros(self) -> np.ndarray:
        """Return each cell's present implicit zeros, its group's rows storing nothing there.

        Every count is ``0`` when ``present`` rejects zero.
        """
        zero = np.zeros(1, dtype=self.values.dtype)
        if self.present is not None and not self.present(zero)[0]:
            return np.zeros(self.shape, dtype=np.int64)
        groups, cols = self.index
        named = groups >= 0
        stored = self._cell_counts(groups[named] * self.shape[1] + cols[named])
        rows = np.bincount(self.codes[self.codes >= 0], minlength=self.shape[0])
        return rows[:, None] - stored

    def counts(self) -> np.ndarray:
        """Return each cell's present entries, its kept stored values and implicit zeros."""
        return super().counts() + self.implicit_zeros()

    def extremes(self, ufunc: np.ufunc) -> np.ndarray:
        """Return each cell's extreme under ``ufunc``, a present implicit zero among them."""
        out = super().extremes(ufunc)
        return np.where(self.implicit_zeros() > 0, ufunc(out, 0.0), out)


_GROUP_REDUCTIONS: dict[str, Callable[[_GroupedValues], np.ndarray]] = {
    "count": lambda grouped: grouped.counts(),
    "nunique": lambda grouped: grouped.distinct(),
    "sum": lambda grouped: grouped.sums(),
    "mean": lambda grouped: grouped.means(),
    "any": lambda grouped: grouped.any_true(),
    "all": lambda grouped: grouped.all_true(),
    "min": lambda grouped: grouped.extremes(np.fmin),
    "max": lambda grouped: grouped.extremes(np.fmax),
}


def _to_codes(
    values: np.ndarray | np.ma.MaskedArray | pd.api.extensions.ExtensionArray | pd.Series,
) -> np.ma.MaskedArray:
    """Return flat or dense ``values`` as non-negative codes, one per distinct value.

    Each missing entry is masked.
    """
    shape = np.shape(values)
    codes, _ = factorize_present(values.ravel() if len(shape) > 1 else values)
    codes = codes.reshape(shape)
    return np.ma.masked_array(codes, mask=codes < 0)


def _to_masked_numeric(
    values: np.ndarray | np.ma.MaskedArray | pd.api.extensions.ExtensionArray | pd.Series,
) -> np.ndarray | np.ma.MaskedArray:
    """Return flat or dense ``values`` as a numeric array, each missing entry masked or ``NaN``.

    A boolean, integer, or float NumPy array is returned as it is, and a pandas one becomes a
    masked array in its NumPy dtype. Any other array, such as strings or categories, becomes
    ``int8`` zeros masked where it is missing, keeping only where it is present.
    """
    if isinstance(values, pd.Series):
        values = values.array
    pandas = isinstance(values, pd.api.extensions.ExtensionArray)
    dtype = getattr(values.dtype, "numpy_dtype", None) if pandas else values.dtype
    if dtype is None or dtype.kind not in "biuf":
        zeros = np.zeros(np.shape(values), dtype=np.int8)
        return np.ma.masked_array(zeros, mask=is_missing(values))
    if not pandas:
        return values
    data = values.to_numpy(dtype=values.dtype.numpy_dtype, na_value=0)
    return _mask_missing(data, is_missing(values), include=True)


def reduce_groups(
    op: Literal["count", "nunique", "sum", "mean", "any", "all", "min", "max"],
    members: (
        np.ndarray
        | np.ma.MaskedArray
        | pd.api.extensions.ExtensionArray
        | pd.Series
        | ak.Array
        | spmatrix
        | sparray
    ),
    codes: np.ndarray,
    n_groups: int,
    *,
    present: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Reduce each group's present members per column with ``op``.

    A member is present unless it is masked, ``None``, ``NaN``, or :data:`~pandas.NA`, or
    ``present`` rejects it. A sparse block's unstored entries are implicit zeros, present when
    ``present`` keeps zero. Except under ``nunique``, a member that is not boolean, integer, or
    float is read only for whether it is present.

    Args:
        op: The reduction's name.
        members: The read, one row per record, as a NumPy or masked array of one or two
            dimensions, a pandas array or series, an awkward array of one value or one list
            per row, or a sparse block.
        codes: As for :class:`~._GroupedEntries`.
        n_groups: As for :class:`~._GroupedEntries`.
        present: As for :class:`~._GroupedEntries`, over member values.

    Returns:
        An array with one row per group and one column per column of the read.
    """
    if issparse(members):
        if op == "nunique":
            raise GroupedReductionError
        return _GROUP_REDUCTIONS[op](_GroupedEntries(members, codes, n_groups, present))
    if isinstance(members, ak.Array) and members.ndim > 1:
        # a ragged read pools each row's records at its group code
        codes = np.repeat(codes, ak.to_numpy(ak.fill_none(ak.num(members, axis=1), 0)))
        e = ak.flatten(members, axis=1)
        members = _arrow_strings(e) if _has_strings(e) else ak.to_numpy(e, allow_missing=True)
    elif isinstance(members, ak.Array):
        members = ak.to_numpy(members, allow_missing=True)
    members = _to_codes(members) if op == "nunique" else _to_masked_numeric(members)
    # each row's members land at its group code, a 1-D read as one column
    columns = members if members.ndim > 1 else members[:, None]
    grouped = _GroupedValues((codes,), columns, (n_groups, columns.shape[1]), present)
    return _GROUP_REDUCTIONS[op](grouped)


def _estimate_points_per_bin(
    n_points: int, method: str, resolution: float, exponent: float
) -> float:
    """Estimate the target number of points per cell based on the method.

    This function provides a flexible way to estimate the number of points per
    cell for spatial binning, allowing for different scaling methods based on
    the total number of points in the dataset.

    Args:
        n_points: Total number of points in the dataset.
        method: Method to use for estimation ('constant', 'power', 'log',
            'sqrt').
        resolution: Base resolution for the estimation.
        exponent: Exponent to use for the 'power' method.
    """
    n = max(int(n_points), 1)

    if method == "constant":
        return resolution

    if method == "power":
        # Mildly increase expected points per cell with n.
        # Small exponent is important when spatial area also changes a lot.
        return resolution * (n**exponent)

    if method == "log":
        # Fully agnostic log version without n_bounds.
        # log10(n) grows slowly and works across broad n ranges.
        return resolution * np.log10(n)

    if method == "sqrt":
        # Usually too aggressive for your case, but included for comparison.
        return resolution * np.sqrt(n)
    msg = "method must be one of {'constant', 'power', 'log', 'sqrt'}."
    raise ValueError(msg)


def estimate_2d_grid_size(
    n_points: int,
    total_bounds: tuple[float, float, float, float],
    method: str = "log",
    resolution: float = 10.0,
    exponent: float = 0.60,
    min_count: int = 1,
    max_count: int = 1000,
    *,
    maintain_aspect: bool = True,
) -> tuple[int, int]:
    """Estimate number of bins in x and y directions for 2D spatial binning.

    This function estimates the optimal number of bins in the x and y
    directions for spatial binning based on the total number of points,
    the spatial extent of the data, and the desired method for estimating
    points per bin. It also allows for maintaining the aspect ratio of the
    bins if desired.

    Args:
        n_points: Total number of points in the dataset.
        total_bounds: Tuple of (x_min, y_min, x_max, y_max) representing
            the spatial extent of the data.
        method: Method to use for estimation ('constant', 'power',
            'log', 'sqrt').
        resolution: Base resolution for the estimation.
        exponent: Exponent to use for the 'power' method.
        min_count: Minimum number of points per bin.
        max_count: Maximum number of points per bin.
        maintain_aspect: Whether to maintain the aspect ratio of the bins.

    Returns:
        Tuple of (nx, ny) representing the number of bins in the x and y
        directions. Returns ``(1, 1)`` when `n_points` or either spatial
        span is non-positive.
    """
    xspan = total_bounds[2] - total_bounds[0]
    yspan = total_bounds[3] - total_bounds[1]
    #
    if n_points <= 0 or xspan <= 0 or yspan <= 0:
        return (1, 1)
    #
    target_count = _estimate_points_per_bin(
        n_points=n_points,
        method=method,
        resolution=resolution,
        exponent=exponent,
    )
    target_count = float(np.clip(target_count, min_count, max_count))
    #
    point_area = (xspan * yspan * target_count) / n_points
    #
    if maintain_aspect:
        x_width = np.sqrt(point_area)
        y_width = np.sqrt(point_area)
    else:
        aspect = xspan / yspan
        y_width = np.sqrt(point_area / aspect)
        x_width = aspect * y_width
    #
    width = np.clip(x_width, 1, max(xspan, 1))
    height = np.clip(y_width, 1, max(yspan, 1))
    #
    nx = int(np.ceil(xspan / width))
    ny = int(np.ceil(yspan / height))
    #
    return nx, ny


def _vector_angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Angle between vectors."""
    u = np.array(u, float)
    v = np.array(v, float)
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return 0.0
    c = np.dot(u / nu, v / nv)
    c = max(-1.0, min(1.0, c))
    return float(np.degrees(np.arccos(c)))


def _deshear_affine(a: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Remove shear and scaling from an affine matrix.

    Uses column-preserving Gram Schmidt.

    Args:
        a: 2x2 affine matrix to deshear.
        eps: Small value to guard against near-zero scales.
        max_angle: Angle to reject the affine.
    """
    # Perform QR decomposition
    q, r = np.linalg.qr(a[:3, :3])
    # Force positive scales on the diagonal of R
    d = np.sign(np.diag(r))  # (avoid reflections / sign flips)
    d[np.abs(np.diag(r)) < eps] = 1.0  # don't flip near-zero
    d = np.diag(d)
    q = q @ d
    r = d @ r
    scales = np.diag(r).copy()
    scales[np.abs(scales) < eps] = 1.0
    out = a.copy()
    out[:3, :3] = q @ np.diag(scales)
    return out


def deshear_affine(a: np.ndarray, vector_angle: float = 0.5) -> np.ndarray:
    """Remove shear and scaling from an affine matrix.

    Args:
        a: 2x2 affine matrix to deshear.
        vector_angle: Maximum allowed angle between the original and desheared
            axes. If the angle exceeds this threshold, a ValueError is raised.
    """
    _affine = _deshear_affine(a)
    angle = max(
        _vector_angle(a[:, 0], _affine[:, 0]),
        _vector_angle(a[:, 1], _affine[:, 1]),
        _vector_angle(a[:, 2], _affine[:, 2]),
    )
    if angle > vector_angle:
        msg = (
            f"High shear measured in affine matrix: {angle}. Rotated or sheared "
            f"affines are not supported:\n{a!r}."
        )
        raise ValueError(msg)
    return _affine
