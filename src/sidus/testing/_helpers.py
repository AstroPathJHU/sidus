"""Reusable assertion helpers and coordinate-system setup for tests.

Contains functions that attach a transform for a named coordinate system
(`translated_cs`, `scaled_cs`), the `refuse_compute` dask scheduler, the `refuse_densify`
sparse guard, the `label_values`, `computed_values`, and `key_values` readers, and the
`assert_fills_match_outlines` plotting assertion.
"""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from scipy import sparse
from spatialdata.transformations import Scale, set_transformation
from spatialdata.transformations._utils import _set_transformations
from spatialdata.transformations.transformations import Affine
from xarray import DataArray

from sidus.utils._utils import _safe_compute


def translated_cs(
    image: DataArray, *, cs: str = "out", tx: float = 10.0, ty: float = -5.0
) -> DataArray:
    """Attach a simple 2D translation transform for a coordinate system."""
    m = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = Affine(m, input_axes=("x", "y"), output_axes=("x", "y"))
    _set_transformations(image, {cs: t})
    return image


def scaled_cs(element: Any, *, cs: str = "scaled", sx: float = 10.0, sy: float = 10.0) -> Any:
    """Attach a Scale transform for a coordinate system, alongside existing transforms."""
    set_transformation(element, Scale([sx, sy], axes=("x", "y")), cs)
    return element


def assert_fills_match_outlines(ax: Axes, n_outlines: int | None = None) -> None:
    """Assert each boundary outline drawn on ``ax`` carries the RGBA of the fill it bounds.

    Every segment of the first ``LineCollection`` on ``ax`` must match the face colour of a
    fill path holding all of its vertices, in whichever fill collection draws that path; a
    backend may draw all fills in one collection or one collection per category.

    Args:
        ax: Axes holding the rendered fills and their outline ``LineCollection``.
        n_outlines: Number of outline segments the render must have drawn.

    Raises:
        AssertionError: An outline matches no fill holding its vertices, or the number of
            outlines differs from ``n_outlines``.
    """
    __tracebackhide__ = True  # pylint: disable=unused-variable
    for collection in ax.collections:
        collection.update_scalarmappable()
    #
    fills = []
    for collection in ax.collections:
        if isinstance(collection, LineCollection):
            continue
        face_colors = collection.get_facecolors()
        fills.extend(
            ({tuple(v) for v in path.vertices}, face_colors[i % len(face_colors)])
            for i, path in enumerate(collection.get_paths())
        )
    #
    outlines = next(c for c in ax.collections if isinstance(c, LineCollection))
    segments, outline_colors = outlines.get_segments(), outlines.get_edgecolors()
    for i, segment in enumerate(segments):
        outline_color = outline_colors[i % len(outline_colors)]
        ring = {tuple(v) for v in segment}
        held_by = [color for vertices, color in fills if ring <= vertices]
        if not any(np.allclose(outline_color, color, rtol=1e-7, atol=0) for color in held_by):
            msg = f"outline {i} drew {outline_color}; the fills holding it drew {held_by}"
            raise AssertionError(msg)
    if n_outlines is not None and len(segments) != n_outlines:
        msg = f"expected {n_outlines} outlines, drew {len(segments)}"
        raise AssertionError(msg)


def refuse_compute(*_: Any, **__: Any) -> None:
    """A dask scheduler that fails the test: nothing run under it may compute.

    Use as ``dask.config.set(scheduler=refuse_compute)`` around code that must stay lazy.
    """
    msg = "a dask collection was computed"
    raise AssertionError(msg)


def _densified(*_: Any, **__: Any) -> None:
    """Fail the test: a sparse matrix or array was densified."""
    msg = "a scipy sparse matrix or array was densified"
    raise AssertionError(msg)


@contextmanager
def refuse_densify() -> Iterator[None]:
    """Make every scipy sparse class's ``toarray`` and ``todense`` fail the test.

    Use as ``with refuse_densify():`` around code that must keep a sparse input sparse.
    """
    formats = [
        cls
        for cls in vars(sparse).values()
        if isinstance(cls, type) and issubclass(cls, (sparse.sparray, sparse.spmatrix))
    ]
    owners = {
        (owner, method)
        for cls in formats
        for owner in cls.__mro__
        for method in ("toarray", "todense")
        if method in vars(owner)
    }
    with ExitStack() as stack:
        for owner, method in owners:
            stack.enter_context(mock.patch.object(owner, method, _densified))
        yield


def label_values(series: pd.Series) -> list:
    """A label column's values as plain objects, missing labels as ``None``."""
    return series.astype(object).where(series.notna(), None).tolist()


def computed_values(out: Any) -> Any:
    """A result's computed values, as a list for a series, whichever frame type produced it."""
    out = _safe_compute(out)
    return out.tolist() if isinstance(out, pd.Series) else out


def key_values(out: Any, key: str) -> list:
    """The values of ``key`` in a computed frame, read from its column or its index level."""
    out = _safe_compute(out)
    values = out[key] if key in out.columns else out.index.get_level_values(key)
    return values.tolist()
