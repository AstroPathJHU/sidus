"""common methods for doing math stuff"""

import numpy as np


def get_histogram_parameters(
    d: np.ndarray,
    _step_size: float = None,
    bounds: tuple = None,
):
    """
    Get the histogram parameters based on Freedman-Diaconis rule
    """
    if _step_size is None:
        q1 = np.quantile(d, 0.25)
        q3 = np.quantile(d, 0.75)
        _step_size = 2 * (q3 - q1) / len(d) ** (1 / 3)
    #
    if bounds is None:
        bounds = (np.min(d), np.max(d))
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
