"""holds exposed plotting functions for visualization."""

# pylint: disable = too-many-arguments
# pylint: disable = too-many-positional-arguments
# pylint: disable = too-many-locals

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Union, Optional

import holoviews as hv
from spatialdata import SpatialData
import panel as pn


from sidus.plotting.viz_metrics import MetricsPlot, ScatterPlot
from sidus.plotting.viz_metric_heatmaps import CompositeHeatmap, PCAHeatmap
from sidus.shared._docs import _docstring


def ensure_backend(backend="bokeh"):
    """ensure backend exists"""
    if backend not in hv.Store.renderers:
        hv.extension(backend, logo=False)
        pn.extension()


@_docstring.interpd
def metrics_plot(
    sdata: SpatialData,
    table_name: Optional[Union[list[str], str]] = None,
    column: Union[str, Mapping[str, Any], list[str, Mapping[str, Any]]] = None,
    basis: Optional[str] = "obs",
    layer: Optional[str] = None,
    var_column: Optional[str] = None,
    colorby: Optional[str] = None,
    colorby_groups: Optional[Union[str, list[str]]] = None,
    groupby: Optional[str] = None,
    groupby_groups: Optional[Union[str, list[str]]] = None,
    kind: Optional[str] = "histogram",
    kde: Optional[bool] = True,
    step_size: Optional[float] = 0,
    dynamic: Optional[bool] = True,
    debug: Optional[bool] = False,
    **plot_options,
):
    """
    Creates a visualization of a table in SpatialData.

    Args:
        %(MetricsPlot:args)s
        dynamic: %(DYNAMIC)s
        **plot_options: Custom Holoviews options for the plot kind.

    Returns:
        Either a pn.Row; a Panel layout with widgets and an interactive
        plot or a layout with multiple plots (will not render widgets).
    """
    ensure_backend("bokeh")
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
    sdata: SpatialData,
    table_name: Optional[Union[list[str], str]] = None,
    basis: Optional[str] = None,
    var_column: Optional[str] = None,
    dimensions: Optional[Union[list[tuple[str, int]], tuple[int, str]]] = None,
    colorby: Optional[Union[list[str], str]] = None,
    layer: Optional[str] = None,
    colorby_groups: Optional[Union[str, list[str]]] = None,
    uselog: Optional[bool] = False,
    dynamic: Optional[bool] = True,
    debug: Optional[bool] = False,
    **plot_options,
):
    """
    A scatter plot using HoloViews from a :class:`~spatialdata.SpatialData`.

    Will render single or multiple plots based on the input. If a single plot
    is to be rendered, it will return a ``DynamicMap`` with buttons to change
    the data plotted.

    Args:
        %(HVSDataPlotBase:args)s
        basis: The basis for the plot, either 'var', 'var_columns'
            or a field from ``obsm``. Only one ``basis`` can be provided
            at a time.
        var_column: %(VAR_COLUMN)s
        dimensions: A tuple or list of tuples to plot. If ``basis`` is 'var'
            the ``dimensions`` should indicate ``var_names`` or, if
            ``var_column`` is provided, correspond to categories in the
            ``var_column``. If ``basis`` is 'var_columns' the ``dimensions``
            should indicate the columns from ``var`` to use.  If the ``basis``
            is a field from 'obsm', the ``dimensions`` should be integers
            corresponding to which ``dimensions`` to use. If a list of
            tuples is passed, multiple plots will be rendered.
        colorby: %(COLORBY)s
        layer: %(LAYER)s
        colorby_groups: Groups from the ``colorby`` column to plot (only valid
            if
            the ``colorby`` column is categorical (defined as having ``dtypes``
            of integer or string or having less than 50 elements). ``groups``
            will be cast to all plots.
        uselog: %(USELOG)s
        dynamic: %(DYNAMIC)s
        **plot_options: Custom Holoviews options for the plot kind.

    Returns:
        Either a pn.Row; a Panel layout with widgets and an interactive scatter
        plot or a layout with multiple plots (will not render widgets).
    """
    ensure_backend()
    #
    # dimensions = [None, None] if dimensions is None else dimensions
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
    sdata: SpatialData,
    table_name: Optional[Union[list[str], str]] = None,
    var_names: Optional[list[str]] = None,
    var_column: Optional[str] = None,
    groupby: Optional[str] = None,
    groupby_groups: Optional[list[str]] = None,
    var_groups: Optional[list[str]] = None,
    rank_obs_by: Optional[str] = None,
    rank_var_by: Optional[str] = None,
    rank_key: Optional[str] = None,
    dendrogram_key: Optional[str] = None,
    n_obs: Optional[int] = 500,
    n_var: Optional[int] = 50,
    layer: Optional[str] = None,
    uselog: Optional[bool] = False,
    var_type: Optional[str] = "Genes",
    invert_axes: Optional[bool] = False,
    horizontal_padding: Optional[int] = 1,
    vertical_padding: Optional[int] = 10,
    segments_options: Mapping[str, Any] = MappingProxyType({}),
    category_label_options: Mapping[str, Any] = MappingProxyType({}),
    dynamic: Optional[bool] = False,
    **kwargs,
):
    """
    A heatmap plot using HoloViews from a :class:`~spatialdata.SpatialData`.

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
        group_order: An ordering for the groups.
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
        invert_axes: Invert the var and obs axes.
        dynamic: Whether or not to return a DynamicMap with button for changing
            plotted elements or the plot element itself (only valid if a single
            plot is to be rendered).
        **kwargs: Custom Holoviews options for the heatmap plot.

    Returns:
        Either a pn.Row (a Panel layout with widgets and an interactive heatmap)
            or a layout with multiple heatmaps (will not render widgets).
    """
    ensure_backend()
    # obs_positions (group_labels, group_colorbar, dendrogram)
    # var_positions (group_labels, group_colorbar, dendrogram)
    # kwargs.setdefault("width", 400)
    # kwargs.setdefault("height", 300)
    var_names = [var_names] if not isinstance(var_names, list) else var_names
    #
    if dynamic:
        print(
            "Dynamic heatmap is experimental and may not respond as expected."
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
    sdata: SpatialData,
    table_name: Optional[Union[list[str], str]] = None,
    dimension: Optional[Union[list[int], int]] = 0,
    n_obs: Optional[int] = 500,
    n_var: Optional[int] = 50,
    layer: Optional[str] = None,
    uselog: Optional[bool] = False,
    var_type: Optional[str] = "Genes",
    dynamic: Optional[bool] = True,
    **kwargs,
):
    """
    A heatmap plot of var vs obs to view PCA reductions using HoloViews.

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
        dynamic: Whether or not to return a DynamicMap with button for changing
            plotted elements or the plot element itself (only valid if a single
            plot is to be rendered).
        **kwargs: Custom Holoviews options for the heatmap plot.

    Returns:
        Either a pn.Row (a Panel layout with widgets and an interactive heatmap)
            or a layout with multiple heatmaps (will not render widgets).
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
