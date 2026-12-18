"""holds exposed plotting functions for visualization."""

# pylint: disable = too-many-arguments
# pylint: disable = too-many-positional-arguments
# pylint: disable = too-many-locals

import warnings
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import holoviews as hv
import panel as pn
from anndata import AnnData
from spatialdata import SpatialData

from sidus.plotting._hvplots.viz_metric_heatmaps import CompositeHeatmap, PCAHeatmap
from sidus.plotting._hvplots.viz_metrics import MetricsPlot
from sidus.plotting._hvplots.viz_scatter import ScatterPlot
from sidus.shared._docs import _docstring


def ensure_backend(backend: str = "bokeh") -> None:
    """Ensure backend exists."""
    if backend not in hv.Store.renderers:
        hv.extension(backend, logo=False)
        pn.extension()


@_docstring.interpd
def metrics_plot(
    sdata: SpatialData | AnnData,
    table_name: str | list[str] | None = None,
    column: str | Mapping[str, Any] | list[str | Mapping[str, Any]] | None = None,
    basis: str = "obs",
    layer: str | None = None,
    var_column: str | None = None,
    colorby: str | None = None,
    colorby_groups: str | list[str] | None = None,
    groupby: str | None = None,
    groupby_groups: str | list[str] | None = None,
    kind: str | None = "histogram",
    step_size: float | None = 0,
    *,
    kde: bool | None = True,
    dynamic: bool = True,
    debug: bool = False,
    width: int | None = None,
    height: int | None = None,
    **plot_options,
) -> pn.GridSpec | Any:
    """Create a visualization of a table in :class:`~spatialdata.SpatialData`.

    Args:
        %{HVSDataPlotBase:args}s
        column: %{COLUMN}s
        basis: %{BASIS}s
        layer: %{LAYER}s
        var_column: %{VAR_COLUMN}s
        colorby: %{COLORBY}s
        colorby_groups: Groups from the ``colorby`` column to plot. ``None`` plots
            every group.
        groupby: %{GROUPBY}s
        groupby_groups: Groups from the ``groupby`` column to plot. ``None`` plots
            every group.
        kind: %{KIND}s
        step_size: Width of the histogram bins. ``0`` chooses the width from the data.
        kde: %{KDE}s
        dynamic: %{DYNAMIC}s
        debug: Whether to show the plot's log messages in a pane beside the dynamic plot.
        width: Width of each plot in pixels. ``None`` gives 800 for a single plot and
            the HoloViews default for each plot of a layout.
        height: Height of each plot in pixels. ``None`` gives 400 for a single plot and
            the HoloViews default for each plot of a layout.
        **plot_options: Custom HoloViews options for the plot kind.

    Returns:
        The plot with its widgets as a :class:`~panel.layout.GridSpec` when ``dynamic`` is
        ``True``, otherwise the HoloViews plot. Several plots drawn as a layout return as
        a HoloViews layout without widgets.

    Raises:
        TypeError: If ``sdata`` is not a :class:`~spatialdata.SpatialData` or
            :class:`~anndata.AnnData`, or if ``column`` is not a string, a list, or a
            dictionary.
        ValueError: If ``sdata`` has no tables.
        PlotTableNameError: If ``table_name`` names a table ``sdata`` lacks.

    Examples:
        .. code-block:: python

            from sidus import plotting as pl

            pl.metrics_plot(sdata, table_name="table", column="total_counts")
    """
    ensure_backend("bokeh")
    sizes = {"width": width, "height": height}
    plot_options.update({key: size for key, size in sizes.items() if size is not None})
    #
    return MetricsPlot(
        sdata=sdata,
        table_name=table_name,
        column=column,
        basis=basis,
        layer=layer,
        var_column=var_column,
        colorby=colorby,
        colorby_groups=colorby_groups,
        groupby=groupby,
        groupby_groups=groupby_groups,
        kind=kind,
        kde=kde,
        step_size=step_size,
        plot_options=plot_options,
        dynamic=dynamic,
        debug=debug,
    ).render_output()


@_docstring.interpd
def scatter_plot(
    sdata: SpatialData | AnnData,
    table_name: str | list[str] | None = None,
    basis: str | None = None,
    var_column: str | None = None,
    dimensions: list[tuple[str, int]] | tuple[int, str] | None = None,
    colorby: str | list[str] | None = None,
    layer: str | None = None,
    colorby_groups: str | list[str] | None = None,
    *,
    uselog: bool = False,
    dynamic: bool = True,
    debug: bool = False,
    **plot_options,
) -> hv.HoloMap:
    """A scatter plot using HoloViews from a :class:`~spatialdata.SpatialData`.

    Will render single or multiple plots based on the input. If a single plot
    is to be rendered, it will return a ``DynamicMap`` with buttons to change
    the data plotted.

    Args:
        %{HVSDataPlotBase:args}s
        basis: The basis for the plot, either 'var', 'var_columns'
            or a field from ``obsm``. Only one ``basis`` can be provided
            at a time.
        var_column: %{VAR_COLUMN}s
        dimensions: A tuple or list of tuples to plot. If ``basis`` is 'var'
            the ``dimensions`` should indicate ``var_names`` or, if
            ``var_column`` is provided, correspond to categories in the
            ``var_column``. If ``basis`` is 'var_columns' the ``dimensions``
            should indicate the columns from ``var`` to use.  If the ``basis``
            is a field from 'obsm', the ``dimensions`` should be integers
            corresponding to which ``dimensions`` to use. If a list of
            tuples is passed, multiple plots will be rendered.
        colorby: %{COLORBY}s
        layer: %{LAYER}s
        colorby_groups: Groups from the ``colorby`` column to plot (only valid
            if
            the ``colorby`` column is categorical (defined as having ``dtypes``
            of integer or string or having less than 50 elements). ``groups``
            will be cast to all plots.
        uselog: %{USELOG}s
        dynamic: %{DYNAMIC}s
        **plot_options: Custom Holoviews options for the plot kind.

    Returns:
        Either a panel Row, a Panel layout with widgets and an interactive
        scatter plot or a layout with multiple plots (will not render widgets).
    """
    ensure_backend()
    #
    return ScatterPlot(
        sdata=sdata,
        table_name=table_name,
        layer=layer,
        colorby=colorby,
        basis=basis,
        dimensions=dimensions,
        colorby_groups=colorby_groups,
        var_column=var_column,
        uselog=uselog,
        plot_options=plot_options,
        dynamic=dynamic,
        debug=debug,
    ).render_output()


def ranked_heatmap(
    sdata: SpatialData | AnnData,
    table_name: str | list[str] | None = None,
    var_names: list[str] | None = None,
    var_column: str | None = None,
    groupby: str | None = None,
    groupby_groups: str | list[str] | None = None,
    var_groups: str | list[str] | None = None,
    rank_obs_by: str | None = None,
    rank_var_by: str | None = None,
    rank_key: str | None = None,
    dendrogram_key: str | None = None,
    n_obs: int = 500,
    n_var: int = 50,
    layer: str | None = None,
    var_type: str = "Genes",
    horizontal_padding: int = 1,
    vertical_padding: int = 10,
    segments_options: Mapping[str, Any] = MappingProxyType({}),
    category_label_options: Mapping[str, Any] = MappingProxyType({}),
    *,
    uselog: bool = False,
    invert_axes: bool = False,
    dynamic: bool = False,
    **kwargs,
) -> hv.HoloMap:
    """A heatmap plot using HoloViews from a :class:`~spatialdata.SpatialData`.

    Will render single or multiple plots based on the input. If a single plot
    is to be rendered, it will return a ``DynamicMap`` with buttons to change
    the data plotted.

    Args:
        sdata: The :class:`~spatialdata.SpatialData` instance containing tables
            to plot.
        table_name: The table or list of tables from the
            :class:`~spatialdata.SpatialData` object to plot. If multiple table
            names are provided multiple plots will be rendered.
        var_names: A list of ``var_names`` or, if ``var_column`` is provided,
            corresponding categories in ``var_column`` to plot. Is superceded
            by ``rank_by_var``.
        var_column: A column from the ``var`` table to use for the
            ``dimensions``, for example alternative 'gene names'. Similar to
            ``basis`` only one ``var_column`` can be provided at a time.
        groupby: A column in ``obs`` to use to group the observations when
            plotting.
        groupby_groups: Groups from the ``groupby`` column to plot (only valid
            if the ``groupby`` column is categorical (defined as having `dtypes`
            of integer or string or having less than 50 elements)). ``groups``
            will be cast to all plots.
        var_groups: A column in ``var`` to use to group the variables when
            plotting. Groups from the ``var_groups`` column to plot (only valid
            if the ``var_groups`` column is categorical (defined as having
            ``dtypes`` of integer or string or having less than 50 elements)).
            ``var_groups`` will be cast to all plots.
        rank_obs_by: A column in ``obs`` to use for selecting the top
            ``n_obs``. This argument supercedes the ``groupby`` arguement.
        rank_var_by: A column in ``var`` to use for selecting the top
            ``n_var``. This argument supercedes the ``var_names`` and
            ``var_column`` inputs.
        rank_key: A key in uns of the table to use to get the top n var.
        dendrogram_key: A key in the uns of the table to get the dendrogram.
        n_obs: The number of observerations to plot (max of 10,000).
        n_var: The number of variables from ``var`` to plot (max of 1000).
        layer: A layer from the :attr:`~anndata.AnnData.layers` attribute of
            the table to plot. Defaults to use ``X``.
        uselog: Plot as log, option added to allow for natural log plus 1 and
            changing for log in dynamic mode.
        var_type: The type of variable to plot, for example 'Genes' or 'Peaks'.
        invert_axes: Invert the var and obs axes.
        horizontal_padding: The padding in pixels between heatmaps when multiple
            plots are rendered.
        vertical_padding: The padding in pixels between the widgets and the
            heatmap when a single plot is rendered with widgets.
        segments_options: Custom options for the segment elements that indicate
            groupings. Only valid if groupby or var_groups are provided.
        category_label_options: Custom options for the category labels that
            label groupings. Only valid if groupby or var_groups are provided.
        dynamic: Whether or not to return a DynamicMap with button for changing
            plotted elements or the plot element itself (only valid if a single
            plot is to be rendered).
        **kwargs: Custom Holoviews options for the heatmap plot.

    Returns:
        Either a panel Row, a panel layout with widgets and an interactive
        heatmap or a layout with multiple heatmaps (will not render widgets).
    """
    ensure_backend()
    # obs_positions set with group_labels, group_colorbar, dendrogram
    # var_positions set with group_labels, group_colorbar, dendrogram
    var_names = [var_names] if not isinstance(var_names, list) else var_names
    #
    if dynamic:
        warnings.warn(
            "Dynamic heatmap is experimental and may not respond as expected.",
            UserWarning,
            stacklevel=2,
        )
    #
    return CompositeHeatmap(
        sdata=sdata,
        table_name=table_name,
        var_names=var_names,
        var_column=var_column,
        groupby=groupby,
        groupby_groups=groupby_groups,
        var_groups=var_groups,
        rank_obs_by=rank_obs_by,
        rank_var_by=rank_var_by,
        rank_key=rank_key,
        dendrogram_key=dendrogram_key,
        n_obs=n_obs,
        n_var=n_var,
        layer=layer,
        uselog=uselog,
        var_type=var_type,
        invert_axes=invert_axes,
        horizontal_padding=horizontal_padding,
        vertical_padding=vertical_padding,
        segments_options=dict(segments_options),
        category_label_options=dict(category_label_options),
        dynamic=dynamic,
        plot_options=kwargs,
    ).render_output()


def pca_heatmap(
    sdata: SpatialData | AnnData,
    table_name: str | list[str] | None = None,
    dimension: list[int] | int = 0,
    n_obs: int = 500,
    n_var: int = 50,
    layer: str | None = None,
    var_type: str = "Genes",
    *,
    uselog: bool = False,
    dynamic: bool = True,
    **kwargs,
) -> hv.HoloMap:
    """A heatmap plot of var vs obs to view PCA reductions using HoloViews.

    Will render single or multiple plots based on the input. If a single plot
    is to be rendered, it will return a ``DynamicMap`` with buttons to change
    the data plotted.

    Args:
        sdata: The :class:`~spatialdata.SpatialData` instance containing tables
            to plot.
        table_name: The table or list of tables from the
            :class:`~spatialdata.SpatialData` object to plot. If multiple table
            names are provided multiple plots will be rendered.
        dimension: A dimension of the PCA to plot or a list of dimensions.
        n_obs: The number of observerations to plot (max of 10,000).
        n_var: The number of variables from ``var`` to plot (max of 1000).
        layer: A layer from the :attr:`~anndata.AnnData.layers` attribute of
            the table to plot. Defaults to use ``X``.
        uselog: Plot as log, option added to allow for natural log plus 1 and
            changing for log in dynamic mode.
        var_type: The type of variable to plot, for example 'Genes' or 'Peaks'.
        dynamic: Whether or not to return a DynamicMap with button for changing
            plotted elements or the plot element itself (only valid if a single
            plot is to be rendered).
        **kwargs: Custom Holoviews options for the heatmap plot.

    Returns:
        Either a panel Row, a panel layout with widgets and an interactive
        heatmap or a layout with multiple heatmaps (will not render widgets).
    """
    ensure_backend()
    #
    return PCAHeatmap(
        sdata=sdata,
        table_name=table_name,
        dimension=dimension,
        n_obs=n_obs,
        n_var=n_var,
        layer=layer,
        uselog=uselog,
        var_type=var_type,
        dynamic=dynamic,
        plot_options=kwargs,
    ).render_output()
