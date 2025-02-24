"""
Methods and functions for plotting the PCA in an :class:`~anndata.AnnData`.
"""

from typing import Optional, Union

from bokeh.models.formatters import CustomJSTickFormatter
import holoviews as hv
import numpy as np
import panel as pn
import param
from spatialdata import SpatialData

from .dendrogram import Dendrogram
from .metric_plots import ensure_backend, MetricsPlotBase


class HeatmapBase(MetricsPlotBase):
    """
    base class for heatmapping
    """

    var_names = param.ListSelector(default=[None])
    groupby = param.Selector(default=None, objects=[])
    n_obs = param.Integer(default=500, bounds=(0, 10000))
    n_var = param.Integer(default=10, bounds=(0, 1000))
    uselog = param.Selector(default=False, objects=[True, False])
    kind = param.Selector(default="heatmap", objects=["heatmap"])
    rank_obs_by = param.Selector(default=None, objects=[])
    rank_var_by = param.Selector(default=None, objects=[])
    rank_key = param.Selector(default=None, objects=[])
    invert_axes = param.Boolean(default=False)

    def __init__(
        self,
        *args,
        group_order: Optional[list[str]] = None,
        dendrogram_key=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.__init_axes = {
            "xaxis": self.plot_options.pop("xaxis"),
            "yaxis": self.plot_options.pop("yaxis", "left"),
            "xrotation": self.plot_options.pop("xrotation", None),
            "yrotation": self.plot_options.pop("yrotation", None),
        }
        self.group_order = group_order
        self.dendrogram_key = dendrogram_key

    @property
    def groups(self):
        """the groups from groupby"""
        if self.dendrogram_key is not None:
            return self.adata.uns[self.dendrogram_key]["categories_ordered"]
        # should check if all ordered are in groups
        # should also either try to make this an option
        if self.group_order is not None:
            return self.group_order
        return list(self.adata.obs[self.groupby].unique())

    def update_n_field_options(self):
        """
        update the n fields variables
        """
        self._update_param("n_obs", (0, min(self.adata.n_obs, 10000)))
        self._update_param("n_var", (0, min(self.adata.n_vars, 1000)))

    def update_var_options(self):
        """
        update the var options for the plots
        """
        if self.var_column not in (None, "None"):
            var_opts = self.adata.var.loc[:, self.var_column].unique().tolist()
        else:
            var_opts = self.adata.var_names.tolist()
        #
        self._update_param("var_names", ["None"] + var_opts)

    def update_groupby_options(self):
        """
        update groupby options
        """
        obs_cols_cat = self.adata.obs.columns[
            (self._adata_nunique["obs"] < 50) & (self._adata_nunique["obs"] > 1)
        ].tolist()
        self._update_param("groupby", ["None"] + obs_cols_cat)

    def update_rank_options(self):
        """
        update the rank variables
        """
        rank_var_by_opts = self.adata.var.select_dtypes(
            include=np.number
        ).columns.tolist()
        #
        self._update_param("rank_var_by", ["None"] + rank_var_by_opts)
        #
        rank_obs_by_opts = self.adata.obs.select_dtypes(
            include=np.number
        ).columns.tolist()
        #
        self._update_param("rank_obs_by", ["None"] + rank_obs_by_opts)
        #
        self._update_param("rank_key", ["None"] + list(self.adata.uns.keys()))

    @param.depends("table_name", watch=True)
    def _on_table_change(self):
        super()._on_table_change()
        self.update_n_field_options()
        self.update_groupby_options()
        self.update_rank_options()

    @param.depends("var_column", watch=True)
    def _on_var_column_change(self):
        self.update_var_options()

    def _select_var_indices_rank_key(self):
        # if rank key is passed then get top n names for each group
        n_vals = int(np.floor(self.n_var / len(self.groups)))
        #
        return {
            cat: self.adata.uns[self.rank_key]["names"][:n_vals][cat]
            for cat in self.groups
        }

    def _select_var_indices_var_name(self):
        #
        # if a list of var names are passed for each group in groupby
        #
        if isinstance(self.var_names[0], list):
            return dict(zip(self.groups, self.var_names))

        return self.var_names

    def _select_var_indices_rank_by_var(self):
        #
        sorted_adata = self.adata.var.sort_values(
            self.rank_var_by, ascending=False
        )
        if self.var_column not in (None, "None"):
            return sorted_adata.var[self.var_column].iloc[: self.n_var].tolist()
        return sorted_adata.var.index[: self.n_var].tolist()

    def _select_var_indices_groupby(self):
        # by default get top n in each group
        var_names = {}
        n_vals = int(np.floor(self.n_var / len(self.groups)))
        #
        for cat in self.groups:
            #
            groups = ["obs", self.groupby, [cat]]
            adata = self._filter_adata_on_groups(groups)
            _x = self._layer(adata, ravel=False)
            idx = np.argsort(_x.mean(axis=0))[-n_vals:]
            #
            if self.var_column not in (None, "None"):
                var_names[cat] = adata.var[self.var_column].iloc[idx].tolist()
            else:
                var_names[cat] = adata.var.index[idx].tolist()
        return var_names

    def _select_var_indices_top_n(self):
        # top genes in layer
        idxs = np.argsort(self._layer(self.adata, ravel=False).mean(axis=0))[
            -self.n_var :
        ]
        #
        if self.var_column not in (None, "None"):
            return self.adata.var[self.var_column].iloc[idxs].tolist()
        #
        return self.adata.var.index[idxs].tolist()

    def _select_var_indices(self):
        """select the var values to plot"""
        if self.rank_key != "None":
            return self._select_var_indices_rank_key()
        if self.var_names[0] not in (None, "None"):
            return self._select_var_indices_var_name()
        if self.rank_var_by != "None":
            return self._select_var_indices_rank_by_var()
        if self.groupby != "None":
            return self._select_var_indices_groupby()
        return self._select_var_indices_top_n()

    def _select_obs_indices_rank_obs_by_groupby(self):
        n_vals = int(np.floor(self.n_obs / len(self.groups)))
        obs_indices = {}
        #
        for cat in self.groups:
            groups = ["obs", self.groupby, [cat]]
            adata = self._filter_adata_on_groups(groups)
            # self.adata[self.adata.obs[self.groupby] == cat, :]
            _x = self._layer(adata, ravel=False)
            idx = np.argsort(_x.mean(axis=1))[-n_vals:]
            obs_indices[cat] = adata.obs.index[idx].tolist()
        return obs_indices

    def _select_obs_indices_rank_obs_by(self):
        sorted_adata = self.adata.obs.sort_values(
            self.rank_obs_by, ascending=False
        )
        return sorted_adata.obs.index[: self.n_obs].tolist()

    def _select_obs_indices_random_groupby(self):
        frac = self.n_obs / self.adata.n_obs
        sampled = (
            self.adata.obs.groupby(self.groupby, observed=True)[self.groupby]
            .apply(lambda x: x.sample(frac=frac))
            .sort_values()
        )
        return {cat: sampled[cat].index.tolist() for cat in self.groups}
        # return self.adata.obs.index.get_indexer(indices.index)

    def _select_obs_indices_random_n(self):
        return np.random.choice(
            self.adata.obs_names, self.n_obs, replace=False
        ).tolist()
        # return np.flatnonzero(self.adata.obs.index.isin(indices))

    def _select_obs_indices(self):
        if self.rank_obs_by != "None" and self.groupby != "None":
            return self._select_obs_indices_rank_obs_by_groupby()
        if self.rank_obs_by != "None" and self.groupby == "None":
            return self._select_obs_indices_rank_obs_by()
        if self.rank_obs_by == "None" and self.groupby != "None":
            return self._select_obs_indices_random_groupby()
        return self._select_obs_indices_random_n()

    def _prepare_indices(self, indices, adata_element="var"):
        #
        categories = None
        #
        if isinstance(indices, dict):
            categories = np.ravel(
                [cat for cat in self.groups for _ in indices[cat]]
            )
            indices = np.ravel(
                [ind for cat in self.groups for ind in indices[cat]]
            )
        #
        elif isinstance(indices, (np.ndarray, tuple)):
            indices = np.ravel(indices)
        #
        if isinstance(indices[0], str):
            if adata_element == "var":
                return indices, None, categories
            return (
                indices,
                self.adata.obs.index.get_indexer(indices),
                categories,
            )
        #
        if adata_element == "var":
            return self.adata.var_names[indices].tolist(), None, categories
        #
        return self.adata.obs_names[indices].tolist(), indices, categories

    def _invert_options(self, obs_names, var_names, _hmap_data):
        #
        if not self.invert_axes:
            self.plot_options.update(self.__init_axes.copy())
            return (obs_names, var_names, _hmap_data.T)
        #
        axes_translation = {"left": "bottom", "right": "top", "bare": "bare"}
        x = axes_translation[self.__init_axes.get("yaxis")]
        axes_translation = {
            value: key for key, value in axes_translation.items()
        }
        y = axes_translation[self.__init_axes.get("xaxis")]
        #
        self.plot_options.update(
            {
                "xaxis": x,
                "yaxis": y,
                "xrotation": 90,
                "yrotation": self.__init_axes.get("xrotation"),
            }
        )
        return (var_names, obs_names, _hmap_data)

    def _render_heatmap(self, var_indices, obs_indices):
        """
        Create a heatmap based on the var and obs indices passed
        """
        var_names, _, var_cats = self._prepare_indices(var_indices)
        obs_names, obs_indices, obs_cats = self._prepare_indices(
            obs_indices, adata_element="obs"
        )
        #
        _hmap_data = self._get_var_data(
            self.adata, column=var_names, ravel=False
        )
        _hmap_data = np.array(_hmap_data[obs_indices])
        #
        if self.uselog and np.min(_hmap_data) >= -1:
            _hmap_data = np.log1p(_hmap_data)
        #
        if var_cats is not None:
            var_names = [f"{a}-{b}" for a, b in zip(var_cats, var_names)]
        if obs_cats is not None:
            obs_names = [f"{a}-{b}" for a, b in zip(obs_cats, obs_names)]
        # add vmin and vmax args
        rng = tuple(np.percentile(_hmap_data[2], [1, 99]))
        #
        hmap_data = self._invert_options(obs_names, var_names, _hmap_data)
        #
        return hv.HeatMap(hmap_data, vdims=hv.Dimension("z", range=rng)).opts(
            cmap=self._init_cmap, **self.plot_options
        )

    def _category_segments(self, indices, adata_element="obs"):
        #
        if (adata_element == "obs" and not self.invert_axes) or (
            adata_element == "var" and self.invert_axes
        ):
            positions = [
                (f"{cat}-{ind}", "", f"{cat}-{ind}", self.groupby, cat)
                for cat in self.groups
                for ind in indices[cat]
            ]
        else:
            positions = [
                ("", f"{cat}-{ind}", self.groupby, f"{cat}-{ind}", cat)
                for cat in self.groups
                for ind in indices[cat]
            ]
        #
        return hv.Segments(positions, vdims=["c"]).opts(
            color=hv.dim("c"), cmap=self.cmap, line_width=10, show_legend=False
        )

    def _category_labels(self, indices, adata_element="obs"):
        #
        positions = []
        for cat in self.groups:
            #
            inds = indices[cat]
            ind = int(len(inds) / 2)
            #
            if adata_element == "obs" and self.invert_axes:
                positions.append((" ", f"{cat}-{inds[ind]}", cat))
                # positions.append((" \n", f"{cat}-{inds[ind]}", ""))
            elif adata_element == "obs" and not self.invert_axes:
                positions.append((f"{cat}-{inds[ind]}", " ", cat))
                positions.append((f"{cat}-{inds[ind]}", " \n", ""))
            elif adata_element == "var" and self.invert_axes:
                for i in range(0, 10):
                    positions.append((f"{cat}-{inds[ind]}", "\n" * i, ""))
                positions.append((f"{cat}-{inds[ind]}", " ", cat))
                for i in range(10, 20):
                    positions.append((f"{cat}-{inds[ind]}", "\n" * i, ""))
            else:
                positions.append((" ", f"{cat}-{inds[ind]}", f"   {cat}"))
                for i in range(1, 13):
                    positions.append(("\n" * i, f"{cat}-{inds[ind]}", ""))
        #
        return hv.Labels(positions).opts(
            text_font_size="10pt", text_color="black"
        )

    def _dendrograms(self, var_indices, obs_indices):
        if self.invert_axes:
            return (
                Dendrogram(
                    self.sdata,
                    table_name=self.table_name,
                    dendrogram_key=self.dendrogram_key,
                    direction="vertical",
                    indices=var_indices,
                ).render_dendrogram(),
                self.n_var + 3,
                Dendrogram(
                    self.sdata,
                    table_name=self.table_name,
                    dendrogram_key=self.dendrogram_key,
                    indices=obs_indices,
                ).render_dendrogram(),
                self.n_obs + 22,
            )
        return (
            Dendrogram(
                self.sdata,
                table_name=self.table_name,
                dendrogram_key=self.dendrogram_key,
                direction="vertical",
                indices=obs_indices,
            ).render_dendrogram(),
            self.n_obs + 15,
            Dendrogram(
                self.sdata,
                table_name=self.table_name,
                dendrogram_key=self.dendrogram_key,
                indices=var_indices,
            ).render_dendrogram(),
            self.n_var + 4,
        )

    @param.depends(
        "table_name",
        "var_names",
        "var_column",
        "groupby",
        "rank_obs_by",
        "rank_var_by",
        "rank_key",
        "n_obs",
        "n_var",
        "layer",
        "uselog",
        "invert_axes",
    )
    def render_heatmap(self):
        """
        collect the data and render the heatmap when any settings change.
        """
        #
        var_indices = self._select_var_indices()
        obs_indices = self._select_obs_indices()
        #
        hmap = self._render_heatmap(var_indices, obs_indices)
        #
        formatter = CustomJSTickFormatter(
            code="""
            var parts = tick.split('-');
            return parts.length > 1 ? parts.slice(1).join('-') : tick;
        """
        )
        #
        if self.groupby == "None":
            return hmap.opts(yformatter=formatter, xformatter=formatter)
        #
        self._update_cmap(self.adata.obs.loc[:, self.groupby], use_init=False)
        #
        obs_segments = self._category_segments(obs_indices)
        var_segments = self._category_segments(var_indices, adata_element="var")
        #
        obs_labels = self._category_labels(obs_indices)
        var_labels = self._category_labels(var_indices, adata_element="var")
        #
        group_hmap = hv.Overlay(
            [hmap, obs_segments, var_segments, obs_labels, var_labels],
        ).opts(yformatter=formatter, xformatter=formatter)
        #
        if self.dendrogram_key is None:
            return group_hmap
        #
        group_hmap.opts(hv.opts.HeatMap(colorbar_position="left"))
        #
        dendrograms = self._dendrograms(var_indices, obs_indices)
        #
        gspec = pn.GridSpec(
            styles={"background": "White", "border": "0px"},
            margin=0,
            sizing_mode="fixed",
        )
        gspec[0, :16] = dendrograms[0].opts(
            height=50,
            width=self.plot_options["width"],
            padding=(0, (0, 1)),
            xlim=(0, dendrograms[1]),
        )
        gspec[0, 16] = pn.Spacer(width=50, height=50)
        gspec[1:8, :16] = group_hmap.opts(
            toolbar="left", border=0, show_frame=False
        )
        gspec[1:8, 16] = dendrograms[2].opts(
            height=self.plot_options["height"],
            width=50,
            padding=((0, 1), 0),
            ylim=(0, dendrograms[3]),
        )
        return gspec


class HeatmapLayout(HeatmapBase):
    """
    Class for plotting the Metrics as a HoloViews layout.
    """

    def __init__(self, *args, table_names, **params):
        super().__init__(*args, **params)
        self.table_names = (
            [table_names] if isinstance(table_names, str) else table_names
        )

    def render_layout(self):
        """
        render a layout with multiple columns or groups
        """
        cols = min(len(self.table_names), 4)
        #
        layouts = []
        for self.table_name in self.table_names:
            layouts.append(self.render_heatmap())
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


# pylint: disable = too-many-arguments
# pylint: disable = too-many-positional-arguments
def ranked_heatmap(
    sdata: SpatialData,
    table_name: Optional[Union[list[str], str]] = None,
    var_names: Optional[list[str]] = None,
    var_column: Optional[str] = None,
    groupby: Optional[str] = None,
    group_order: Optional[list[str]] = None,
    rank_obs_by: Optional[str] = None,
    rank_var_by: Optional[str] = None,
    rank_key: Optional[str] = None,
    dendrogram_key: Optional[str] = None,
    n_obs: Optional[int] = 500,
    n_var: Optional[int] = 10,
    layer: Optional[str] = None,
    uselog: Optional[bool] = False,
    var_type: Optional[str] = "Genes",
    # obs_positions (group_labels, group_colorbar, dendrogram)
    # var_positions (group_labels, group_colorbar, dendrogram)
    invert_axes: Optional[bool] = False,
    dynamic: Optional[bool] = True,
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
        Either a pn.Row; a Panel layout with widgets and an interactive heatmap
            or a layout with multiple heatmaps (will not render widgets).
    """
    ensure_backend()
    #
    var_names = [var_names] if not isinstance(var_names, list) else var_names
    #
    if isinstance(table_name, list):
        #
        kwargs.setdefault("width", 400)
        kwargs.setdefault("height", 300)
        #
        return HeatmapLayout(
            sdata=sdata,
            table_names=table_name,
            var_names=var_names,
            var_column=var_column,
            groupby=groupby,
            group_order=group_order,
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
            plot_options=kwargs,
        ).render_layout()
    #
    _hmap = HeatmapBase(
        sdata=sdata,
        table_name=table_name,
        var_names=var_names,
        var_column=var_column,
        groupby=groupby,
        group_order=group_order,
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
        plot_options=kwargs,
    )
    #
    if (group_order is not None or dendrogram_key is not None) and dynamic:
        dynamic = False
        # print("group order will not work with dynamic map")
        # print("setting dynamic map to false")
    #
    if not dynamic:
        return _hmap.render_heatmap()
    #
    widgets = pn.WidgetBox(
        pn.Param(
            _hmap,
            name="Ranked Heatmap Settings",
            parameters=[
                "table_name",
                "var_names",
                "var_column",
                "groupby",
                "rank_obs_by",
                "rank_var_by",
                "rank_key",
                "n_obs",
                "n_var",
                "layer",
                "uselog",
                "invert_axes",
            ],
        )
    )

    return pn.Row(hv.DynamicMap(_hmap.render_heatmap), widgets)


class PCAHeatmap(HeatmapBase):
    """
    Class for plotting the PCA Heatmap as a HoloViews panel.
    """

    dimension = param.Integer(default=0, bounds=(0, 49))

    def update_dimension_options(self):
        """
        Update ``dimension`` options based on the selected ``table_name``.
        """
        #
        if "PCs" not in self.adata.varm:
            raise ValueError(
                f"table {self.table_name} does not have a 'PCs' field in varsm"
            )
        #
        max_dim = self.adata.varm["PCs"].shape[1] - 1
        self._update_param("dimension", (0, max_dim))

    @param.depends("table_name", watch=True)
    def _on_table_change(self):
        super()._on_table_change()
        self.update_dimension_options()

    @param.depends(
        "table_name", "dimension", "n_obs", "n_var", "layer", "uselog"
    )
    def render_heatmap(self):
        """
        collect the data and render the heatmap when any settings change.
        """
        #
        sorted_var_indices = np.argsort(
            self.adata.varm["PCs"][:, self.dimension]
        )
        var_indices = (
            sorted_var_indices[: self.n_var],
            sorted_var_indices[-self.n_var :],
        )
        #
        sorted_obs_indices = np.argsort(
            self.adata.obsm["X_pca"][:, self.dimension]
        )
        obs_indices = (
            sorted_obs_indices[: self.n_obs],
            sorted_obs_indices[-self.n_obs :],
        )
        #
        return self._render_heatmap(var_indices, obs_indices).opts(
            title=f"Top and Bottom {self.var_type} in PC: {self.dimension}",
            ylabel=self.var_type,
        )


class PCAHeatmapLayout(PCAHeatmap):
    """
    Class for plotting the Metrics as a HoloViews layout.
    """

    def __init__(self, *args, dimensions, table_names, **params):
        super().__init__(*args, **params)
        if isinstance(dimensions, range):
            dimensions = list(dimensions)
        self.dimensions = (
            [dimensions] if not isinstance(dimensions, list) else dimensions
        )
        self.table_names = (
            [table_names] if not isinstance(table_names, list) else table_names
        )

    def render_layout(self):
        """
        render a layout with multiple columns or groups
        """
        n_dims = len(self.dimensions)
        cols = min(len(self.table_names) if n_dims == 1 else n_dims, 4)
        #
        layouts = []
        for table_name in self.table_names:
            if table_name is not None:
                self.table_name = table_name
            for dimension in self.dimensions:
                if dimension is not None:
                    self.dimension = dimension
                layouts.append(self.render_heatmap())
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


def pca_heatmap(
    sdata: SpatialData,
    table_name: Optional[Union[list[str], str]] = None,
    dimension: Optional[Union[list[int], int]] = 0,
    n_obs: Optional[int] = 500,
    n_var: Optional[int] = 10,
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
        Either a pn.Row; a Panel layout with widgets and an interactive heatmap
            or a layout with multiple heatmaps (will not render widgets).
    """
    ensure_backend()
    #
    if isinstance(dimension, (range, list)) or isinstance(table_name, list):
        #
        kwargs.setdefault("width", 400)
        kwargs.setdefault("height", 300)
        #
        return PCAHeatmapLayout(
            sdata=sdata,
            table_names=table_name,
            dimensions=dimension,
            n_obs=n_obs,
            n_var=n_var,
            layer=layer,
            uselog=uselog,
            var_type=var_type,
            plot_options=kwargs,
        ).render_layout()
    #
    _hmap = PCAHeatmap(
        sdata=sdata,
        table_name=table_name,
        dimension=dimension,
        n_obs=n_obs,
        n_var=n_var,
        layer=layer,
        uselog=uselog,
        var_type=var_type,
        plot_options=kwargs,
    )
    #
    if not dynamic:
        return _hmap.render_heatmap()

    widgets = pn.WidgetBox(
        pn.Param(
            _hmap,
            name="PCA Heatmap Settings",
            parameters=[
                "table_name",
                "dimension",
                "n_obs",
                "n_var",
                "layer",
                "uselog",
            ],
        )
    )

    dmap = hv.DynamicMap(_hmap.render_heatmap)

    return pn.Row(dmap, widgets)
