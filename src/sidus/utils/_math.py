"""Math helpers for binning, grid sizing, clustering, error metrics, and grouped reductions.

The sparse grouped reducers, :func:`~.sparse_group_count` and its siblings, reduce a
sparse block per group and column without densifying it; :func:`~.nest_by_group` nests any
other read by group for a list reduction.
"""

from collections.abc import Callable

import awkward as ak
import numpy as np
from scipy.sparse import csr_array, sparray, spmatrix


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


class _GroupedEntries:
    """A sparse block's stored entries over the rows naming a group, read through a predicate.

    Each entry is held by its group, column, and value; ``kept`` holds the entries whose
    value ``present`` keeps, every entry with no ``present``.

    Args:
        block: The block as stored, one row per record.
        codes: Each row's group code, ``-1`` for a row naming no group.
        n_groups: The number of groups.
        present: Whether each value of a 1-D array of stored values is present.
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
        self.dtype = block.dtype
        self.shape = (n_groups, block.shape[1])
        #
        triplets = csr_array(block).tocoo()
        groups = codes[triplets.row]
        named = groups >= 0
        self.stored = groups[named], triplets.col[named], triplets.data[named]
        self.kept = self.stored
        if present is not None:
            keep = np.asarray(present(self.stored[2]), dtype=bool)
            self.kept = tuple(part[keep] for part in self.stored)

    def _cell_counts(self, groups: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Return how many of the entries at ``groups`` and ``cols`` fall in each cell."""
        n_groups, n_cols = self.shape
        flat = np.bincount(groups * n_cols + cols, minlength=n_groups * n_cols)
        return flat.reshape(self.shape).astype(np.int64)

    def implicit_zeros(self) -> np.ndarray:
        """Return each cell's present implicit zeros, its group's rows storing nothing there.

        Every count is ``0`` when ``present`` rejects zero.
        """
        if self.present is not None and not self.present(np.zeros(1, dtype=self.dtype))[0]:
            return np.zeros(self.shape, dtype=np.int64)
        rows = np.bincount(self.codes[self.codes >= 0], minlength=self.shape[0])
        return rows[:, None] - self._cell_counts(*self.stored[:2])

    def counts(self) -> np.ndarray:
        """Return each cell's present entries, its kept stored values and implicit zeros."""
        return self._cell_counts(*self.kept[:2]) + self.implicit_zeros()

    def sums(self) -> np.ndarray:
        """Return each cell's sum of kept values, in ``float64`` for a floating block."""
        dtype = np.float64 if np.issubdtype(self.dtype, np.floating) else np.int64
        groups, cols, data = self.kept
        sums = np.zeros(self.shape, dtype=dtype)
        np.add.at(sums, (groups, cols), data.astype(dtype))
        return sums

    def trues(self) -> np.ndarray:
        """Return how many kept values in each cell are true."""
        groups, cols, data = self.kept
        truths = data.astype(bool)
        return self._cell_counts(groups[truths], cols[truths])

    def extremes(self, ufunc: np.ufunc) -> np.ndarray:
        """Return each cell's extreme under ``ufunc``, ``np.fmin`` or ``np.fmax``."""
        groups, cols, data = self.kept
        out = np.full(self.shape, np.nan)
        ufunc.at(out, (groups, cols), data.astype(float))
        return np.where(self.implicit_zeros() > 0, ufunc(out, 0.0), out)


def sparse_group_count(
    block: spmatrix | sparray,
    codes: np.ndarray,
    n_groups: int,
    present: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Count each group's present entries in each column of a sparse block.

    The sparse grouped reducers share this signature and never densify ``block``. An entry
    is present when ``present`` keeps its stored value, or keeps zero for an implicit zero;
    with no ``present``, every entry is. A stored value ``present`` rejects is neither a
    value nor a zero.

    Args:
        block: The block as stored, one row per record.
        codes: Each row's group code, ``-1`` for a row naming no group.
        n_groups: The number of groups.
        present: Whether each value of a 1-D array of stored values is present.

    Returns:
        An ``int64`` array with one row per group and one column per block column.
    """
    return _GroupedEntries(block, codes, n_groups, present).counts()


def sparse_group_sum(
    block: spmatrix | sparray,
    codes: np.ndarray,
    n_groups: int,
    present: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Sum each group's present entries per column, read as :func:`~.sparse_group_count` does.

    A floating block sums in ``float64`` and any other in ``int64``. A cell with no present
    entry is ``0``.
    """
    return _GroupedEntries(block, codes, n_groups, present).sums()


def sparse_group_mean(
    block: spmatrix | sparray,
    codes: np.ndarray,
    n_groups: int,
    present: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Average each group's present entries per column.

    Entries are read as :func:`~.sparse_group_count` does. The sum accumulates in
    ``float64``, and a cell with no present entry is ``NaN``.
    """
    entries = _GroupedEntries(block, codes, n_groups, present)
    sums, counts = entries.sums(), entries.counts()
    return np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0)


def sparse_group_any(
    block: spmatrix | sparray,
    codes: np.ndarray,
    n_groups: int,
    present: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Return whether any present entry is true, read as :func:`~.sparse_group_count` does.

    An implicit zero is false, and a cell with no present entry is ``False``.
    """
    return _GroupedEntries(block, codes, n_groups, present).trues() > 0


def sparse_group_all(
    block: spmatrix | sparray,
    codes: np.ndarray,
    n_groups: int,
    present: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Return whether every present entry is true, read as :func:`~.sparse_group_count` does.

    An implicit zero is false, and a cell with no present entry is ``False``.
    """
    entries = _GroupedEntries(block, codes, n_groups, present)
    counts = entries.counts()
    return (entries.trues() == counts) & (counts > 0)


def sparse_group_min(
    block: spmatrix | sparray,
    codes: np.ndarray,
    n_groups: int,
    present: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Return each group's least present entry per column.

    Entries are read as :func:`~.sparse_group_count` does. A present implicit zero is
    among the values, and a cell with no present entry is ``NaN``.
    """
    return _GroupedEntries(block, codes, n_groups, present).extremes(np.fmin)


def sparse_group_max(
    block: spmatrix | sparray,
    codes: np.ndarray,
    n_groups: int,
    present: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Return each group's greatest present entry per column.

    Entries are read as :func:`~.sparse_group_count` does. A present implicit zero is
    among the values, and a cell with no present entry is ``NaN``.
    """
    return _GroupedEntries(block, codes, n_groups, present).extremes(np.fmax)


def nest_by_group(
    members: np.ma.MaskedArray | ak.Array, codes: np.ndarray, n_groups: int
) -> ak.Array:
    """Nest a read's members so axis 0 is the group and axis 1 its members, in code order.

    A row naming no group is dropped, and a group with no member is an empty list. A ragged
    read pools its records as members; any other read contributes one member per row, a
    block's member being its row of columns.

    Args:
        members: The read as members: a masked array of one or two dimensions, masked
            where missing, or a ragged array whose missing records are ``None``.
        codes: Each row's group code, ``-1`` for a row naming no group.
        n_groups: The number of groups.

    Returns:
        A ragged array with one list per group, a missing member ``None``.
    """
    rows = np.flatnonzero(codes >= 0)
    rows = rows[np.argsort(codes[rows], kind="stable")]
    members, weights = members[rows], None
    if isinstance(members, ak.Array):
        weights = ak.to_numpy(ak.num(members, axis=1))
        members = ak.flatten(members, axis=1)
    else:
        members = ak.from_numpy(members)
    counts = np.bincount(codes[rows], weights=weights, minlength=n_groups)
    return ak.unflatten(members, counts.astype(np.int64), axis=0)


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
