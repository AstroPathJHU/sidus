"""Classes for creating HoloViews elements using the `var` and `obs`.

The classes do not directly take `anndata` objects, but rather a dictionary
with keys corresponding to the `var` or `obs` groups and values corresponding
to the locations for those groups. The `groupby` parameter is used to define a
label or category name for the groups and the `groupby_order` parameter is used
to specify the groups (indices keys) and the order of the groups to be plotted.
"""

import math

import holoviews as hv
import numpy as np
import param

from sidus.plotting._hvplots.hv_base import ParamPlotBase
from sidus.shared._docs import PlotDocs


class ObsVarElementBase(ParamPlotBase):
    """Utility class for custom element creation in HoloViews.

    Base class providing methods to create custom grouped elements using
    the ``var`` and ``obs`` nomenclature used for ``anndata`` objects, where by
    default ``obs`` is the observation axis (x) and ``var`` is the variable axis
    (y). The `element` parameter is used to specify the element as either
    ``obs`` or ``var``, which designates the orientation of the plot, which then
    can be flipped using the `invert_axes` parameter.

    The data to plot is passed as a dictionary with keys corresponding to
    the ``var`` or ``obs`` groups. The `groupby` parameter is used to define
    a label or category name for the groups and the `groupby_order` parameter
    is used to specify the groups (indices keys) and the order of the groups
    to be plotted.
    """

    indices = param.Dict(
        doc="Dictionary of indices for each category, used to determine the "
        "locations of the segments.",
    )
    groupby = param.Selector(default="Group", doc=PlotDocs.GROUPBY)
    groupby_order = param.List(
        default=[],
        doc="List of categories in the order they should be displayed.",
    )
    element = param.Selector(
        default="obs",
        objects=["obs", "var"],
        doc="The element axis to plot the segments on.",
    )
    invert_axes = param.Boolean(
        default=False,
        doc="If True, the axes will be inverted.",
    )

    def __init__(self, **params) -> None:
        super().__init__(**params)
        if not self.indices or not isinstance(self.indices, dict):
            no_indices = (
                "No indices provided. Indices provided are not a dictionary. "
                f"Got type {type(self.indices)}."
            )

            raise TypeError(no_indices)
        if not self.groupby_order:
            self.groupby_order = list(self.indices.keys())

    @property
    def is_horizontal(self) -> bool:
        """Returns `True` if the data should be plotted horizontally."""
        return (self.element == "obs" and not self.invert_axes) or (
            self.element == "var" and self.invert_axes
        )

    @property
    def group_size_order(self) -> np.ndarray:
        """Returns the order of the categories based on their size."""
        return np.argsort([len(self.indices[v]) for v in self.groupby_order])[::-1]


class CategorySegments(ObsVarElementBase):
    """Create category segment labels which can be added to a HoloViews plot."""

    kind = param.Selector(default="category_segments", objects=["category_segments"])
    horizontal_padding = param.Integer(
        default=1,
        doc="Padding between segments when in the horizontal direction.",
    )
    vertical_padding = param.Integer(
        default=1,
        doc="Padding between segments when in the vertical direction.",
    )

    @property
    def _buffer_positions(self) -> tuple[list[str], list[str], list[str]]:
        """Returns the horizontal segment positions for the categories."""
        x, y, c = [], [], []
        for cat_idx in self.group_size_order:
            cat = self.groupby_order[cat_idx]
            for i, ind in enumerate(self.indices[cat]):
                label = f"{cat}-{ind}"
                if i == 0:
                    x.append(label)
                    y.append(self.groupby)
                    c.append(cat)
                else:
                    x.extend([x[-1] if x else label, label])
                    y.extend([self.groupby, self.groupby])
                    c.extend([cat, cat])
        #
        return x, y, c

    @property
    def buffer_positions(self) -> list[tuple[list[str], list[str], list[str]]]:
        """Returns the segment positions based on the direction."""
        x, y, c = self._buffer_positions
        if self.is_horizontal:
            return [(x, y, c)]
        return [(y, x, c)]

    @property
    def positions(self) -> list[np.ndarray]:
        """Returns the segment positions based on the direction."""
        paths = []
        for category_idx in self.group_size_order:
            category = self.groupby_order[category_idx]
            x, y, category = self._get_category_segments(category)
            if self.is_horizontal:
                paths.append(np.column_stack([x, y, category]))
            else:
                paths.append(np.column_stack([y, x, category]))
        return paths

    def _get_category_segments(self, category: str) -> tuple[list[str], list[str], list[str]]:
        x, y, c = [], [], []
        for i, ind in enumerate(self.indices[category]):
            if i not in (0, len(self.indices[category]) - 1):
                continue
            label = f"{category}-{ind}"
            x.append(label)
            y.append(self.groupby)
            c.append(category)
        return x, y, c

    def _render_buffer(self, buffer_label: str = " ") -> hv.Path:
        x, _, _ = self._buffer_positions
        y = [buffer_label] * len(x)
        if self.is_horizontal:
            return hv.Path([(x, y)]).opts(line_width=0, color=None)
        return hv.Path([(y, x)]).opts(line_width=0, color=None)

    def _render_buffers(self) -> tuple[list[hv.Path], list[hv.Path]]:
        """Renders the buffers based on the current parameters.

        Returns:
            The rendered buffers as a tuple of two lists, one for the
            top/left buffer and one for the bottom/right buffer.
        """
        padding = self.horizontal_padding if self.is_horizontal else self.vertical_padding

        return (
            [self._render_buffer("\n" * i) for i in range(padding)],
            [self._render_buffer("\n" * i) for i in range(padding, padding * 2)],
        )

    def render_segments(self) -> hv.Overlay:
        """Renders the segments based on the current parameters.

        Returns:
            The rendered segments.
        """
        segment = hv.Path(self.positions, vdims=["c"]).opts(
            color=hv.dim("c"),
            cmap=self.cmap,
            **self.plot_options,
        )
        buffers = self._render_buffers()
        return hv.Overlay(buffers[0] + [segment] + buffers[1])


class CategoryLabels(ObsVarElementBase):
    """Creates category labels which can be added to a HoloViews plot.

    This class is used to create labels for categories in a heatmap style plot.
    The labels are positioned based on the indices of the categories and the
    groupby order. Note that the label edges are typically cut off by the plot
    category ranges. This is handled in the :class:`~.CategorySegments` class
    which pads empty categories using the newline character as names.
    """

    kind = param.Selector(default="category_labels", objects=["category_labels"])

    @property
    def positions(self) -> list[tuple[str, str, str]]:
        """Returns the segment positions based on the direction."""
        positions = []
        for cat in self.groupby_order:
            inds = self.indices[cat]
            ind_label = inds[int(len(inds) / 2)]
            positions.extend(self._position(cat, ind_label, cat))
        return positions

    def _position(
        self, cat: str, ind_label: str | int, clbl: str
    ) -> list[tuple[str, str, str]]:
        """Returns labels positions for categories."""
        if self.is_horizontal:
            return [(f"{cat}-{ind_label}", self.groupby, clbl)]
        return [(self.groupby, f"{cat}-{ind_label}", clbl)]

    def render_labels(self) -> hv.Labels:
        """Renders the segments based on the current parameters.

        Returns:
            The rendered segments.
        """
        angle = 0 if self.is_horizontal else -90
        popts = self.plot_options.copy()
        popts.setdefault("angle", angle)
        return hv.Labels(self.positions).opts(**popts)


class Dendrogram(ObsVarElementBase):
    """Basic class for building a dendrogram."""

    kind = param.Selector(default="dendrogram", objects=["dendrogram"])
    dendrogram_data = param.Dict(
        default=None,
        doc="Dendrogram data containing the coordinates and categories.",
    )

    def __init__(
        self, *args, dendrogram_data: dict | None = None, indices: dict | None = None, **params
    ) -> None:
        #
        groupby_order, indices = self._on_dendrogram_data_change(dendrogram_data, indices)
        #
        super().__init__(
            *args,
            dendrogram_data=dendrogram_data,
            indices=indices,
            groupby_order=groupby_order,
            **params,
        )
        self._get_category_locations()

    def _on_dendrogram_data_change(
        self, dendrogram_data: dict | None, indices: dict | None
    ) -> tuple[list[str], dict[str, list | None]]:
        """Parse the dendrogram data to extract the necessary information.

        This method sets the ``groupby_order`, ``dcoord``, and ``icoord``
        attributes based on the provided ``dendrogram_data``
        (groupby_order corresponds to ivl). It checks if the data contains
        ``dendrogram_info`` (scanpy format)
        or uses the default structure from scipy to extract the relevant
        information.
        """
        if dendrogram_data is None or not isinstance(dendrogram_data, dict):
            invalid_dendrogram_data = (
                "Invalid dendrogram data provided. Dendrogram data must be a "
                "dictionary containing the necessary coordinates and "
                f"categories. Got type {type(dendrogram_data)}."
            )
            raise TypeError(invalid_dendrogram_data)
        #
        if "dendrogram_info" in dendrogram_data:
            groupby_order = dendrogram_data["categories_ordered"]
            self.dcoord = dendrogram_data["dendrogram_info"]["dcoord"]
            self.icoord = dendrogram_data["dendrogram_info"]["icoord"]
        else:
            groupby_order = dendrogram_data["ivl"]
            self.dcoord = dendrogram_data["dcoord"]
            self.icoord = dendrogram_data["icoord"]
        #
        if not indices:
            indices = dict(zip(groupby_order, [None] * len(groupby_order), strict=True))
        #
        return groupby_order, indices

    def _get_category_locations(self) -> None:
        #
        if self.indices[self.groupby_order[0]] is None:
            self.dendro_locs = None
            return
        #
        locations = []
        mid_points = []
        loc_ind = 0
        old_mid_point = 0
        #
        for cat in self.groupby_order:
            cat_len = len(self.indices[cat])
            mid_point = loc_ind + cat_len / 2
            locations.append(mid_point)
            mid_points.append(mid_point - old_mid_point)
            old_mid_point = mid_point
            loc_ind += cat_len
        #
        mid_points.append(0)
        #
        self.dendro_locs = locations
        self.dendro_mid_points = mid_points

    def _stack_coords(
        self, x: list[float] | np.ndarray, y: list[float] | np.ndarray
    ) -> np.ndarray:
        """Stack the coordinates based on the orientation of the dendrogram.

        Args:
            x: The x-coordinates.
            y: The y-coordinates.

        Returns:
            A tuple of stacked coordinates based on the orientation.
        """
        if self.is_horizontal:
            return np.column_stack([x, y])
        return np.column_stack([y, x])

    def _get_dendrogram_paths(self) -> list[np.ndarray]:
        # leaves branch in the horizontal direction
        if self.dendro_locs is None:
            return [
                self._stack_coords(x, y) for x, y in zip(self.icoord, self.dcoord, strict=True)
            ]
        #
        n_groups = len(self.groupby_order)
        _paths = []
        imax = 10 * math.ceil(np.max(self.icoord) / 10)
        # shift the x-coordinates
        for x, y in zip(self.icoord, self.dcoord, strict=True):
            _shifted = ((np.array(x) - 5) / imax) * n_groups
            x_new = [
                self.dendro_locs[_base] + self.dendro_mid_points[_base + 1] * _offset
                for _base, _offset in zip(_shifted.astype(int), _shifted % 1, strict=True)
            ]
            _paths.append(self._stack_coords(x_new, y))
        #
        return _paths

    def render_dendrogram(self) -> hv.Path:
        """Render the dendrogram."""
        return hv.Path(self._get_dendrogram_paths()).opts(**self.plot_options)
