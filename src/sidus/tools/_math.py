"""common methods for doing math stuff"""

import numpy as np


def _scotts_step_size(data):
    """
    Calculate Scott's step size for histogram binning.

    Args:
        data: Input data for which to calculate the step size.

    Returns:
        The calculated step size.
    """
    data = np.asarray(data)
    std = np.std(data)
    _step_size = 3.5 * std / np.cbrt(len(data))
    return _step_size if _step_size > 0 else np.ptp(data) / 10


def _freedman_diaconis_step_size(data, clip=0.995):
    """
    Calculate Freedman-Diaconis step size for histogram binning.
    """
    data = np.asarray(data)
    if len(data) < 2:
        return 1.0  # fallback for tiny input

    # clip outliers (e.g., top/bottom 0.5%)
    lower, upper = np.percentile(data, [(1 - clip) * 100, clip * 100])
    clipped = data[(data >= lower) & (data <= upper)]
    if len(clipped) < 2:
        clipped = data

    iqr = np.subtract(*np.percentile(clipped, [75, 25]))
    _step_size = 2 * iqr / np.cbrt(len(clipped))
    return _step_size if _step_size > 0 else np.ptp(clipped) / 10


def get_histogram_parameters(
    d: np.ndarray,
    _step_size: float = 0,
    bounds: tuple = None,
):
    """
    Get the histogram parameters based on Freedman-Diaconis rule
    """
    #
    if bounds is None:
        bounds = (np.min(d), np.max(d))
    #
    if _step_size > bounds[1] - bounds[0]:
        _step_size = 0
    #
    if round(_step_size, 5) == 0:
        _step_size = _scotts_step_size(d)
    #
    if round(_step_size, 5) == 0:
        _step_size = _freedman_diaconis_step_size(d)
    #
    if round(_step_size, 5) == 0:
        _step_size = 1.0
    #
    return _step_size, bounds


def get_histogram(
    d: np.ndarray,
    _step_size: float = None,
    bounds: tuple = None,
) -> tuple:
    """
    Calculate histogram data based on the input data.

    Args:
        d: Input data for which the histogram is calculated.
        _step_size: Step size for the histogram bins. Default is 0.05.
        bounds: tuple of minimum and maximum boundary for the histogram range.
            Default is None.

    Returns:
        A tuple containing midpoints of bins, normalized density values,
        and raw counts.
    """
    _step_size, bounds = get_histogram_parameters(d, _step_size, bounds)
    #
    limits = np.array([bounds[0], bounds[1]])
    bins = np.floor((limits[1] - limits[0] + 1) / _step_size).astype("int32")
    #
    counts, edges = np.histogram(d, bins=bins, range=limits, density=False)
    ediff = abs(edges[1] - edges[0]) / 2
    new_edges = edges[:-1] + ediff
    return new_edges, counts / counts.sum(), counts


def get_transformed_aabb(
    affine: np.ndarray, bbox: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    """
    Calculate the transformed axis-aligned bounding box (AABB).

    Args:
        affine: A 2D numpy array representing the affine transformation matrix.
        bbox: A tuple of four integers representing the bounding box (x0, y0,
            x1, y1).

    Returns:
        A tuple of four integers representing the transformed bounding box
        (min_x, min_y, max_x, max_y).
    """
    x0, y0, x1, y1 = bbox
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


def relative_error(x, y):
    """
    Compute the relative error between two arrays.
    """
    return np.abs(x - y) / np.maximum(np.abs(x), 1e-10)


def _average_degree(adj, bandwidth):
    """
    Compute the average degree of the kernelized adjacency matrix.

    Args:
        adj: Adjacency matrix.
        bandwidth: Bandwidth parameter for the kernel.
    """
    k = np.exp(-0.5 * (adj / bandwidth) ** 2)
    return k.sum(1).mean() - 1.0


def choose_bandwidth(
    adj, k_target, b_lo=1e-6, b_hi=None, tol=1e-2, max_iter=60
):
    """
    Choose bandwidth parameter b to achieve target average degree k_target.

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
    hi = (
        (np.linalg.norm(adj) / max(1, adj.shape[0]))
        if b_hi is None
        else float(b_hi)
    )

    # Guard against zero hi
    if hi <= lo:
        hi = lo * 2.0

    flo = _average_degree(adj, lo)
    fhi = _average_degree(adj, hi)

    # Expand hi until bracketed or overflow
    expand = 0
    while fhi < k_target and expand < 60 and np.isfinite(hi):
        hi *= 2.0
        fhi = _average_degree(adj, hi)
        expand += 1

    # If still not bracketed, give up
    if flo > k_target + tol or fhi < k_target - tol:
        raise ValueError(
            "Could not bracket target value with given l_lo and l_hi."
        )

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
    """
    z: (N, D) features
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
