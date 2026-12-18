"""holds exposed plotting functions for visualization."""

# pylint: disable = too-many-arguments
# pylint: disable = too-many-positional-arguments
# pylint: disable = too-many-locals

import warnings
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import holoviews as hv
import pandas as pd
import panel as pn
from anndata import AnnData
from spatialdata import SpatialData

from sidus.analysis.compartments import CompartmentCounts
from sidus.logging.exceptions import RatioPlotInputError
from sidus.plotting._hvplots.viz_metric_heatmaps import CompositeHeatmap, PCAHeatmap
from sidus.plotting._hvplots.viz_metrics import MetricsPlot
from sidus.plotting._hvplots.viz_ratios import RatioPlot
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
) -> hv.HoloMap:
    """Creates a visualization of a table in SpatialData.

    Args:
        %{MetricsPlot:args}s
        dynamic: %{DYNAMIC}s
        width: Width of each plot in pixels. ``None`` gives 800 for a single plot and the
            HoloViews default for each plot of a layout.
        height: Height of each plot in pixels. ``None`` gives 400 for a single plot and the
            HoloViews default for each plot of a layout.
        **plot_options: Custom Holoviews options for the plot kind.

    Returns:
        Either a panel Row, a Panel layout with widgets and an interactive
        plot or a layout with multiple plots (will not render widgets).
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


def ratio_plot(
    counts: CompartmentCounts,
    numerator: tuple[Any, ...] | None = None,
    denominator: tuple[Any, ...] | None = None,
    *,
    clinical: pd.DataFrame | None = None,
    endpoints: Mapping[str, tuple[str, str]] | None = None,
    endpoint: str | None = None,
    odds: bool = False,
    dynamic: bool = True,
    debug: bool = False,
    width: int | None = None,
    height: int | None = None,
    **plot_options,
) -> pn.GridSpec | hv.Overlay | hv.Layout:
    """Plot a ratio of compartment counts per sample, and survival split at its median.

    The interactive plot, ``ratio_plot(counts)``, chooses everything with its widgets.
    Each term has a toggle per phenotype, any, + (held), or minus (not held), all ANDed
    and all "any" counting every cell; a compartment; and a buffer in microns that moves
    the compartment layer's edge, negative inward. The denominator can be the
    compartment's area instead, and one buffer can be synced across both terms. Further
    widgets set the linear or log scale, percent or odds, the count below which a
    denominator is flagged low, and the pseudocount. A static plot, with
    ``dynamic=False``, takes the ratio from ``numerator`` and ``denominator``.

    A ratio whose numerator's cells are all among the denominator's, such as MANA over CD8,
    can show as odds, the numerator's cells over the rest, instead of a percent; the order
    of the samples, and so the survival split and ROC curve, stays the same.

    Samples flagged ``low_count`` are hollow; samples without a value are hollow and grey
    on a strip below the others. Hovering a point shows its counts, ratio, and flag.

    With ``clinical`` and ``endpoints``, a Kaplan-Meier graph below compares the samples
    above the ratio's median with those at or below it, titled with the log-rank p-value,
    and a dashed line marks the median on the ratio graph. Samples with a low count or no
    value, or without the endpoint's time or event, are left out of the split and listed
    under the graph. Points are diamonds where the sample had the endpoint's event, and a
    third graph gives the ratio's ROC curve for that event, time ignored, titled with its
    area, the Mann-Whitney p-value, and Harrell's C, which uses the times. The interactive
    plot picks the endpoint with a selector.

    Args:
        counts: The counts from :func:`~sidus.analysis.count_compartments`.
        numerator: For a static plot, the term counted above the line, ``(phenotypes,
            compartment)`` or ``(phenotypes, compartment, buffer)``, such as
            ``(["CD8", "~CXCL13"], "tumor", -100)``, a ``~`` marking a phenotype not held;
            ``None`` takes the last
            phenotype in the first compartment.
        denominator: For a static plot, the term counted below the line, or ``("area",
            compartment[, buffer])`` for a density; ``None`` takes all cells where the
            numerator is counted.
        clinical: One row per sample, indexed by sample, holding the endpoints' columns;
            samples are matched by their labels as text.
        endpoints: Each endpoint's name and its (time column, event column) in
            ``clinical``, such as ``{"OS": ("OverallSurvival", "died")}``; an event
            column holds true/false or 1/0.
        endpoint: The endpoint shown first; ``None`` takes the first.
        odds: Whether to show the ratio as odds rather than a percent. The interactive plot
            starts with odds chosen, and disables the choice while a ratio has none.
        dynamic: Whether to return the interactive panel rather than a static graph.
        debug: Whether to show a pane of debug messages beside the interactive graph.
        width: Width of the graph in pixels; ``None`` gives 700.
        height: Height of the graph in pixels; ``None`` gives 450.
        **plot_options: Custom HoloViews options for the points or the overlay.

    Returns:
        The interactive panel, or when not ``dynamic`` the HoloViews overlay, or the
        layout of it above the survival and ROC graphs.

    Raises:
        RatioPlotInputError: If ``numerator`` or ``denominator`` is given to the
            interactive plot, only one of ``clinical`` and ``endpoints`` is given, an
            endpoint is not a pair of columns, or ``endpoint`` names none of them.
        CompartmentInputError: If a term cannot be counted, or a static plot asks for
            odds of a ratio whose numerator's cells are not among the denominator's.
        SurvivalInputError: If an endpoint's column is absent from ``clinical``, a sample
            is in it twice, or a time or event cannot be read.
    """
    if dynamic and (numerator is not None or denominator is not None):
        terms = {"numerator": numerator, "denominator": denominator}
        raise RatioPlotInputError(
            RatioPlotInputError.STATIC_TERMS,
            {name: term for name, term in terms.items() if term is not None},
        )
    ensure_backend("bokeh")
    sizes = {"width": width, "height": height}
    plot_options.update({key: size for key, size in sizes.items() if size is not None})
    return RatioPlot(
        counts,
        numerator,
        denominator,
        clinical=clinical,
        endpoints=endpoints,
        endpoint=endpoint,
        show_as="odds" if odds else "percent",
        plot_options=plot_options,
        dynamic=dynamic,
        debug=debug,
    ).render_output()
