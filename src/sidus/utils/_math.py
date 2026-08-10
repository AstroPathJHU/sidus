"""common methods for doing math stuff."""

import numpy as np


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
    """Calculate Freedman-Diaconis step size for histogram binning."""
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
    """Get the histogram parameters based on Freedman-Diaconis rule."""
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
    step_size: float | None = None,
    bounds: tuple | None = None,
) -> tuple:
    """Calculate histogram data based on the input data.

    Args:
        d: Input data for which the histogram is calculated.
        step_size: Step size for the histogram bins. Default is 0.05.
        bounds: tuple of minimum and maximum boundary for the histogram range.
            Default is None.

    Returns:
        A tuple containing midpoints of bins, normalized density values,
        and raw counts.
    """
    step_size, bounds = get_histogram_parameters(d, step_size, bounds)
    #
    limits = np.array([bounds[0], bounds[1]])
    bins = np.floor((limits[1] - limits[0] + 1) / step_size).astype("int32")
    #
    counts, edges = np.histogram(d, bins=bins, range=limits, density=False)
    ediff = abs(edges[1] - edges[0]) / 2
    new_edges = edges[:-1] + ediff
    return new_edges, counts / counts.sum(), counts


def get_transformed_aabb(affine: np.ndarray, bbox: np.ndarray) -> tuple[int, int, int, int]:
    """Calculate the transformed axis-aligned bounding box (AABB).

    Args:
        affine: A 2D numpy array representing the affine transformation matrix.
        bbox: A tuple of four integers representing the bounding box (x0, y0,
            x1, y1).

    Returns:
        A tuple of four integers representing the transformed bounding box
        (min_x, min_y, max_x, max_y).
    """
    (x0, x1), (y0, y1) = bbox
    corners = np.array(
        [
            [x0, y0, 1],
            [x0, y1, 1],
            [x1, y0, 1],
            [x1, y1, 1],
        ]
    )
    transformed = corners @ affine.T  # shape: (4, 2)
    xs, ys = transformed[:, 0], transformed[:, 1]
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def relative_error(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute the relative error between two arrays."""
    return np.abs(x - y) / np.maximum(np.abs(x), 1e-10)


def _average_degree(adj: np.ndarray, bandwidth: float) -> float:
    """Compute the average degree of the kernelized adjacency matrix.

    Args:
        adj: Adjacency matrix.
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
        adj: Adjacency matrix.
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
        msg = "Could not bracket target value with given l_lo and l_hi."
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
    """z: (N, D) features.

    labels: (N,) ints (need not be contiguous)
    returns: (K, D) means ordered by np.unique(labels)
    """
    labels = np.asarray(labels)
    uniq, lab = np.unique(labels, return_inverse=True)
    k, d = uniq.size, z.shape[1]

    sums = np.zeros((k, d), dtype=z.dtype)
    np.add.at(sums, lab, z)
    counts = np.bincount(lab, minlength=k).astype(z.dtype)

    return sums / counts[:, None]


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
        directions.
    """
    xspan = total_bounds[2] - total_bounds[0]
    yspan = total_bounds[3] - total_bounds[1]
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
    width = np.clip(x_width, 1, total_bounds[2])
    height = np.clip(y_width, 1, total_bounds[3])
    if width <= 0 or height <= 0:
        msg = (
            f"Invalid bin width/height: width={width}, height={height}. "
            f"Check {total_bounds=} and {resolution=} settings. You may "
            "need to adjust the resolution or method for estimating points "
            "per bin. Higher resolution will lead to smaller bins, while "
            "lower resolution will lead to larger bins. This error can "
            "also occur if the spatial extent is very small or if the "
            "number of points is xx-large. Consider adjusting the "
            "resolution or method to achieve a valid bin size. Use linear "
            "scaling (method='constant') for very small datasets, and log "
            "scaling (method='log') for very large datasets."
        )
        raise ValueError(msg)
    #
    nx = int(np.ceil(xspan / width))
    ny = int(np.ceil(yspan / height))
    #
    return nx, ny
