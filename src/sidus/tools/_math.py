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
