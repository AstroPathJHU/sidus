"""Methods and functions for plotting heatmaps."""

import holoviews as hv
import numpy as np
import panel as pn
import param
from bokeh.models.formatters import CustomJSTickFormatter

from sidus.plotting.hv_base import HVRenderBase, HVSDataPlotBase
from sidus.plotting.hv_utils import CategoryLabels, CategorySegments, Dendrogram
from sidus.shared._constants import (
    HeatmapWidgets,
    PCAHeatmapWidgets,
    PlotOptions,
)
from sidus.shared._docs import _docstring
from sidus.shared.utils._utils import StratifiedSampler, _column_to_category
from sidus.tools.handlers._tables import _select_adata_elements_by_nunique


@_docstring.interpd
class HeatmapBase(HVSDataPlotBase, HVRenderBase):
    """base class for heatmapping.

    Args:
        %(HVSDataPlotBase:args)s
        **kwargs: Additional keyword arguments for the heatmap.
    """

    kind = param.Selector(default="heatmap", objects=["heatmap"])
    var_names = param.ListSelector(default=[None])
    rank_obs_by = param.Selector(default=None, objects=[])
    rank_var_by = param.Selector(default=None, objects=[])
    groupby_groups = param.List(
        default=[],
        doc="List of categories in the order they should be displayed.",
    )
    var_groups = param.List(
        default=[],
        doc="List of categories in the order they should be displayed.",
    )
    n_obs = param.Integer(default=500, bounds=(0, 100000))
    n_var = param.Integer(default=50, bounds=(0, 1000))
    uselog = param.Selector(default=False, objects=[True, False])
    invert_axes = param.Boolean(default=False)

    def __init__(self, *args, var_groups=None, **kwargs):
        super().__init__(
            *args, var_groups=self._init_grouping_input(var_groups), **kwargs
        )
        self.__init_axes = {
            "xaxis": self.plot_options.pop("xaxis"),
            "yaxis": self.plot_options.pop("yaxis", "left"),
            "xrotation": self.plot_options.pop("xrotation", None),
            "yrotation": self.plot_options.pop("yrotation", None),
        }
        self._indices = {"var": [], "obs": []}

    @property
    def as_layout(self):
        """Determines when plotting should be returned as a layout."""
        return len(self.table_names) > 1

    @property
    def widgets(self):
        """The widgets to display for the heatmap."""
        return pn.Column(
            self._build_widgets_row(
                HeatmapWidgets.TOP_LEFT,
                HeatmapWidgets.TOP_RIGHT,
            ),
            self._build_widgets_row(
                HeatmapWidgets.BOTTOM_LEFT,
                HeatmapWidgets.BOTTOM_RIGHT,
            ),
        )

    @property
    def formatter(self):
        """Custom formatter for the heatmap ticks."""
        code = """
            var parts = tick.split('-');
            return parts.length > 1 ? parts.slice(1).join('-') : tick;
        """
        return CustomJSTickFormatter(code=code)

    def _rank_options(self, element):
        """Returns the rank obs or var options for the heatmap."""
        options = (
            getattr(self.adata, element)
            .select_dtypes(include=np.number)
            .columns.tolist()
        )
        return ["None", *options]

    def _on_table_name_change(self):
        #
        super()._on_table_name_change()
        #
        self._update_param(
            "n_obs", (0, min(self.adata.n_obs, PlotOptions.HEATMAP_OBS_MAX))
        )
        self._update_param(
            "n_var", (0, min(self.adata.n_vars, PlotOptions.HEATMAP_VAR_MAX))
        )
        self._update_param("rank_var_by", self._rank_options("var"))
        self._update_param("rank_obs_by", self._rank_options("obs"))

    def _initialize_params(self):
        self._on_table_name_change()

    def _on_var_column_change(self):
        self._update_param(
            "var_names", ["None", *self._update_var_column_options()]
        )

    def _select_var_indices_var_name(self):
        #
        # if a list of var names are passed for each group in groupby
        #
        if isinstance(self.var_names[0], list):
            return dict(zip(self.var_groups, self.var_names, strict=True))

        return self.var_names

    def _select_var_indices_rank_var_by(self):
        #
        sorted_var = self.adata.var.sort_values(
            self.rank_var_by, ascending=False, inplace=False
        )
        if self.var_column not in (None, "None"):
            return sorted_var[self.var_column].iloc[: self.n_var].tolist()
        return sorted_var.index[: self.n_var].tolist()

    def _select_var_indices_top_n(self):
        # top genes in layer
        idxs = np.argsort(np.ravel(self._layer().mean(axis=0)))[-self.n_var :]
        #
        if self.var_column not in (None, "None"):
            return self.adata.var[self.var_column].iloc[idxs].tolist()
        #
        return self.adata.var.index[idxs].tolist()

    def _select_var_indices(self):
        if self.var_names[0] not in (None, "None"):
            return self._select_var_indices_var_name()
        if self.rank_var_by != "None":
            return self._select_var_indices_rank_var_by()
        return self._select_var_indices_top_n()

    def _select_obs_indices_rank_obs_by(self):
        sorted_adata = self.adata.obs.sort_values(
            self.rank_obs_by, ascending=False, inplace=False
        )
        return sorted_adata.index[: self.n_obs].tolist()

    def _select_obs_indices_random_n(self):
        """Select random observations from the dataset."""
        return np.random.choice(  # noqa: NPY002
            self.adata.obs_names, self.n_obs, replace=False
        ).tolist()

    def _select_obs_indices(self):
        if self.rank_obs_by != "None":
            return self._select_obs_indices_rank_obs_by()
        return self._select_obs_indices_random_n()

    def _groupby_order(self, adata_element="var"):
        """Returns the groupby order for the heatmap."""
        if adata_element == "var":
            return self.var_groups
        return self.groupby_groups  # [str(g) for g in self.groupby_groups]

    def _prepare_indices(self, indices, adata_element="var"):
        #
        categories = None
        group_order = self._groupby_order(adata_element)
        #
        if isinstance(indices, dict):
            categories = np.ravel(
                [cat for cat in group_order for _ in indices[cat]]
            )
            indices = np.ravel(
                [ind for cat in group_order for ind in indices[cat]]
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
                "xrotation": self.__init_axes.get("xrotation"),
                "yrotation": self.__init_axes.get("yrotation"),
            }
        )
        return (var_names, obs_names, _hmap_data)

    def _get_data_df(self):
        """Create a heatmap based on the var and obs indices passed."""
        var_names, _, var_cats = self._prepare_indices(self._indices["var"])
        obs_names, obs_indices, obs_cats = self._prepare_indices(
            self._indices["obs"], adata_element="obs"
        )
        #
        _hmap_data = self._get_var_data(column=var_names)
        _hmap_data = np.array(_hmap_data[obs_indices])
        #
        if self.uselog and np.min(_hmap_data) >= -1:
            _hmap_data = np.log1p(_hmap_data)
        #
        if var_cats is not None:
            var_names = [
                f"{a}-{b}" for a, b in zip(var_cats, var_names, strict=True)
            ]
        if obs_cats is not None:
            obs_names = [
                f"{a}-{b}" for a, b in zip(obs_cats, obs_names, strict=True)
            ]
        #
        # add vmin and vmax args
        rng = tuple(np.percentile(_hmap_data[2], [1, 99]))
        #
        hmap_data = self._invert_options(obs_names, var_names, _hmap_data)
        #
        return hmap_data, rng

    def _render_heatmap(self):
        """Create a heatmap based on the var and obs indices passed."""
        hmap_data, rng = self._get_data_df()
        return hv.HeatMap(hmap_data, vdims=hv.Dimension("z", range=rng)).opts(
            cmap=self._init_cmap, **self.plot_options
        )

    @param.depends("_nrenders", watch=False)
    def render_graph(self):
        """Collect the data and render the heatmap when any settings change."""
        #
        self._indices = {
            "var": self._select_var_indices(),
            "obs": self._select_obs_indices(),
        }
        #
        return self._render_heatmap().opts(
            yformatter=self.formatter, xformatter=self.formatter
        )

    def render_layout(self):
        """Render a layout with multiple columns or groups."""
        cols = min(len(self.table_names), 4)
        #
        layouts = []
        for table_name in self.table_names:
            if table_name is not None:
                self.table_name = table_name
            layouts.append(self.render_graph())
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


@_docstring.interpd
class CompositeHeatmap(HeatmapBase):
    """Class for plotting heatmap with segments, labels, and dendrograms.

    Args:
        %(HeatmapBase:args)s
        **kwargs: Additional keyword arguments for the heatmap.
    """

    rank_key = param.Selector(
        default=None, objects=[], doc="Key for ranking variables in adata.uns."
    )
    dendrogram_key = param.Selector(
        default=None,
        doc="Key for the dendrogram data in the adata.uns.",
    )
    horizontal_padding = param.Integer(
        default=1,
        doc="Padding between segments when in the horizontal direction.",
    )
    vertical_padding = param.Integer(
        default=10,
        doc="Padding between segments when in the vertical direction.",
    )
    segments_options = param.Dict(
        default={}, doc="Holoviews options for segments."
    )
    category_label_options = param.Dict(
        default={}, doc="Holoviews options for category labels."
    )

    @property
    def groupby_opts(self):
        """Returns the groupby options for the heatmap."""
        return [
            "None",
            *_select_adata_elements_by_nunique(self.adata, "obs", 1, 50),
        ]

    @property
    def rank_opts(self):
        """Returns the rank options for the heatmap."""
        rank_opts = []
        for key, value in self.adata.uns.items():
            if (
                isinstance(value, dict)
                and "names" in value
                and isinstance(value["names"], np.recarray)
            ):
                rank_opts.append(key)
        return ["None", *rank_opts]

    def _validate_dendrogram_input(self):
        """Validates the group order input parameters."""
        if self.dendrogram_key is None:
            return
        #
        if self.dendrogram_key not in self.adata.uns:
            dendrogram_key_error = (
                f"dendrogram_key '{self.dendrogram_key}' not found in "
                "adata.uns. "
            )
            raise ValueError(dendrogram_key_error)
        if self.groupby != "None":
            if self.adata.uns[self.dendrogram_key]["groupby"] != [self.groupby]:
                dendrogram_key_error = (
                    f"dendrogram_key '{self.dendrogram_key}' does not"
                    f" match groupby '{self.groupby}'"
                )
                raise ValueError(dendrogram_key_error)
        else:
            self.groupby = self.adata.uns[self.dendrogram_key]["groupby"][0]
        if (
            self.groupby_groups != ["All"]
            or self.var_groups != ["All"]
            or self.var_names[0] is not None
            or self.rank_var_by != "None"
        ):
            dendrogram_key_error = (
                f"dendrogram_key '{self.dendrogram_key}' requires "
                "groupby_groups, var_groups, var_names, and rank_var_by"
                " to be empty"
            )
            raise ValueError(dendrogram_key_error)
        self.groupby_groups = self.adata.uns[self.dendrogram_key][
            "categories_ordered"
        ]
        self.var_groups = self.groupby_groups

    def _validate_rank_key_input(self):
        """Validates the rank key input parameters."""
        if self.rank_key == "None":
            return
        # Get the variable groups from the rank key
        var_groups = list(self.adata.uns[self.rank_key]["names"].dtype.names)
        #
        if self.var_groups != ["All"]:
            if not set(self.var_groups).issubset(set(var_groups)):
                var_groups_error = (
                    f"var_groups '{self.var_groups}' must be a subset of "
                    f"the keys in rank_key '{self.rank_key}'"
                )
                raise ValueError(var_groups_error)
        else:
            self.var_groups = var_groups
        #
        if self.rank_var_by != "None" or self.var_names[0] is not None:
            rank_key_error = (
                f"rank_key '{self.rank_key}' cannot be used with "
                "rank_var_by or var_names. Please set rank_var_by to "
                "'None' and var_names to 'None'."
            )
            raise ValueError(rank_key_error)

    def _validate_rank_var_by_input(self):
        """Validates the rank_var_by input parameters."""
        if self.rank_var_by == "None":
            return
        if self.var_names[0] is not None or self.var_groups != ["All"]:
            rank_key_error = (
                f"rank_var_by '{self.rank_var_by}' cannot be used with "
                "var_names or var_groups. "
            )
            raise ValueError(rank_key_error)

    def _validate_var_names_input(self):
        """Validates the var_names input parameters."""
        if (
            self.var_groups != ["All"]
            and self.var_names[0] is not None
            and not isinstance(self.var_names[0], list)
        ):
            self.var_names = [self.var_names]
        #
        if (
            self.var_names[0] is not None
            and isinstance(self.var_names[0], list)
            and (
                self.var_groups == ["All"]
                or len(self.var_groups) != len(self.var_names)
            )
        ):
            var_groups_error = (
                "When var_names is provided as a list of lists, "
                "var_groups must be provided and have the same "
                "length as var_names."
            )
            raise ValueError(var_groups_error)
        #
        if (
            self.var_groups != ["All"]
            and (
                self.var_names[0] is None
                or not isinstance(self.var_names[0], list)
            )
            and self.groupby == "None"
            and self.rank_key == "None"
        ):
            var_groups_error = (
                "var_groups provided without groupby, rank_key, or var_names."
            )
            raise ValueError(var_groups_error)

    def _validate_groupby_input(self):
        """Validates the groupby input parameters."""
        if self.groupby == "None":
            return
        group_options = list(self.adata.obs[self.groupby].unique())
        if self.groupby_groups == ["All"]:
            self.groupby_groups = group_options
        elif not set(self.groupby_groups).issubset(group_options):
            groupby_groups_error = (
                f"groupby_groups '{self.groupby_groups}' must be a subset"
                f" of the unique values in '{self.groupby}'"
            )
            raise ValueError(groupby_groups_error)
        if (
            self.var_names[0] is not None
            or self.rank_var_by != "None"
            or self.rank_key != "None"
        ):
            return
        if self.var_groups == ["All"]:
            self.var_groups = self.groupby_groups
        elif self.var_names[0] is None and not set(self.var_groups).issubset(
            group_options
        ):
            var_groups_error = (
                f"var_groups '{self.var_groups}' must be a subset of "
                f" of the unique values in '{self.groupby}'"
            )
            raise ValueError(var_groups_error)

    def _on_var_groups_change(self):
        """Update the n_var parameter based number of var_groups."""
        if self.var_groups == ["All"]:
            self.param.n_var.step = 1
            if self.var_names[0] is not None:
                self.n_var = len(self.var_names)
        else:
            self.param.n_var.step = len(self.var_groups)
            if self.var_names[0] is not None:
                self.n_var = sum(len(v) for v in self.var_names)
            else:
                self.n_var = int(
                    len(self.var_groups)
                    * np.floor(self.n_var / len(self.var_groups))
                )

    def _on_groupby_groups_change(self):
        """Update the n_var parameter based number of groupby_groups."""
        if not self.groupby_groups:
            self.param.n_obs.step = 1
        else:
            self.param.n_obs.step = len(self.groupby_groups)
            self.n_obs = int(
                len(self.groupby_groups)
                * np.floor(self.n_obs / len(self.groupby_groups))
            )

    def _on_table_name_change(self):
        #
        super()._on_table_name_change()
        #
        self._update_param("groupby", self.groupby_opts)
        self._update_param("rank_key", self.rank_opts)
        #
        self._validate_dendrogram_input()
        self._validate_rank_key_input()
        self._validate_rank_var_by_input()
        self._validate_var_names_input()
        self._validate_groupby_input()
        #
        self._on_var_groups_change()
        self._on_groupby_groups_change()

    def _select_var_indices_rank_key(self):
        """If rank key is passed then get top n names for each group."""
        n_vals = int(np.floor(self.n_var / len(self.var_groups)))
        #
        return {
            cat: self.adata.uns[self.rank_key]["names"][:n_vals][cat]
            for cat in self.var_groups
        }

    def _select_var_indices_groupby(self):
        """By default get top n in each group."""
        var_names = {}
        n_vals = int(np.floor(self.n_var / len(self.var_groups)))
        #
        for cat in self.var_groups:
            #
            groups = ["obs", self.groupby, [cat]]
            adata = self._filter_adata_on_groups(groups)
            _x = self._layer(adata)
            idx = np.argsort(np.ravel(_x.mean(axis=0)))[-n_vals:]
            #
            if self.var_column not in (None, "None"):
                var_names[cat] = adata.var[self.var_column].iloc[idx].tolist()
            else:
                var_names[cat] = adata.var.index[idx].tolist()
        return var_names

    def _select_var_indices(self):
        """Select variable indices based on the provided parameters."""
        if self.rank_key != "None":
            return self._select_var_indices_rank_key()
        if self.var_names[0] not in (None, "None"):
            return self._select_var_indices_var_name()
        if self.rank_var_by != "None":
            return self._select_var_indices_rank_var_by()
        if self.groupby != "None":
            return self._select_var_indices_groupby()
        return self._select_var_indices_top_n()

    def _select_obs_indices(self):
        """Select observation indices based on the provided parameters."""
        if self.groupby != "None":
            if self.rank_obs_by != "None":
                obs_cols = [self.rank_obs_by, self.groupby]
            else:
                obs_cols = [self.groupby]
            return StratifiedSampler(
                df=self.adata.obs.loc[:, obs_cols],
                groups=self.groupby,
                n_rows=self.n_obs,
                rank_by=self.rank_obs_by,
                groupby_groups=self.groupby_groups,
            ).select_indices()
        if self.rank_obs_by != "None" and self.groupby == "None":
            return self._select_obs_indices_rank_obs_by()
        return self._select_obs_indices_random_n()

    def _groupby_label(self, adata_element="var"):
        """Returns the groupby label for the heatmap."""
        if adata_element == "var" and (
            (self.rank_key != "None" and self.dendrogram_key is None)
            or self.var_names[0] is not None
        ):
            return "var groups"
        return self.groupby

    def _category_segments(self, sopts, adata_element="var"):
        """Create category segments based on provided indices and groupby."""
        return CategorySegments(
            indices=self._indices[adata_element],
            invert_axes=self.invert_axes,
            groupby=self._groupby_label(adata_element),
            groupby_order=self._groupby_order(adata_element),
            plot_options=sopts,
            horizontal_padding=self.horizontal_padding,
            vertical_padding=self.vertical_padding,
            element=adata_element,
        ).render_segments()

    def _category_labels(self, adata_element="var"):
        """Create cat labels based on provided indices and groupby."""
        return CategoryLabels(
            indices=self._indices[adata_element],
            invert_axes=self.invert_axes,
            groupby=self._groupby_label(adata_element),
            groupby_order=self._groupby_order(adata_element),
            element=adata_element,
            plot_options=self.category_label_options,
        ).render_labels()

    def _dendrograms(self, adata_element="var"):
        """Create dendrograms based on provided dendrogram key and indices."""
        return Dendrogram(
            dendrogram_data=self.adata.uns[self.dendrogram_key],
            indices=self._indices[adata_element],
            invert_axes=self.invert_axes,
            groupby=self.groupby,
            element=adata_element,
        ).render_dendrogram()

    def _render_heatmap_with_categories(self):
        """Collect the data and render the heatmap with category labels."""
        hmap = self._render_heatmap()
        #
        segments, labels = [], []
        #
        if isinstance(self._indices["obs"], dict):
            #
            _column_to_category(self.adata.obs, self.groupby)
            cmap = self._get_cmap(
                self.adata.obs.loc[:, self.groupby],
                use_init=False,
                uns=self.adata.uns,
                colorby=self.groupby,
                categories=self.groupby_groups,
            )
            sopts = self.segments_options.copy()
            sopts.setdefault("cmap", cmap)
            #
            segments.append(self._category_segments(sopts, adata_element="obs"))
            labels.append(self._category_labels(adata_element="obs"))
        #
        if isinstance(self._indices["var"], dict):
            if isinstance(cmap, str) or not set(self.var_groups).issubset(
                set(cmap.keys())
            ):
                cmap = "Set1"
            #
            sopts = self.segments_options.copy()
            sopts.setdefault("cmap", cmap)
            #
            segments.append(self._category_segments(sopts, adata_element="var"))
            labels.append(self._category_labels(adata_element="var"))
        #
        return hv.Overlay(
            [hmap, *segments, *labels],
        ).opts(yformatter=self.formatter, xformatter=self.formatter)

    def _render_heatmap_with_dendrograms(self):
        """Collect the data and render the heatmap with dendrograms."""
        group_hmap = self._render_heatmap_with_categories()
        #
        group_hmap.opts(hv.opts.HeatMap(colorbar_position="left"))
        #
        var_dendrogram = self._dendrograms(adata_element="var")
        obs_dendrogram = self._dendrograms(adata_element="obs")
        #
        if self.invert_axes:
            dendrograms = (var_dendrogram, obs_dendrogram)
            positions = (self.n_var, self.n_obs)
        else:
            dendrograms = (obs_dendrogram, var_dendrogram)
            positions = (self.n_obs, self.n_var)
        #
        gspec = pn.GridSpec(
            styles={"background": "White", "border": "0px"}, margin=0
        )
        gspec[0, :16] = dendrograms[0].opts(
            height=50,
            width=self.plot_options["width"],
            padding=(0, (0, 1)),
            xlim=(0, positions[0] + 2 * self.vertical_padding + 1),
        )
        gspec[0, 16] = pn.Spacer(width=50, height=50)
        gspec[1:8, :16] = group_hmap.opts(
            toolbar="left", border=0, show_frame=False
        )
        gspec[1:8, 16] = dendrograms[1].opts(
            height=self.plot_options["height"],
            width=50,
            padding=((0, 1), 0),
            ylim=(0, positions[1] + 2 * self.horizontal_padding + 1),
        )
        return gspec

    def render_graph(self):
        """Collect the data and render the heatmap when any settings change."""
        self._indices = {
            "var": self._select_var_indices(),
            "obs": self._select_obs_indices(),
        }
        #
        if self.groupby == "None" and self.var_groups == ["All"]:
            return self._render_heatmap().opts(
                yformatter=self.formatter, xformatter=self.formatter
            )
        #
        if self.dendrogram_key is None:
            return self._render_heatmap_with_categories()
        #
        return self._render_heatmap_with_dendrograms()


@_docstring.interpd
class PCAHeatmap(HeatmapBase):
    """Class for plotting the PCA Heatmap as a HoloViews panel.

    Args:
        %(HeatmapBase:args)s
    """

    dimension = param.Integer(default=0, bounds=(0, 49))

    def __init__(self, *args, dimension=None, **params):
        self.dimensions = [None]
        super().__init__(
            *args,
            dimension=self._init_iterable_param("dimensions", dimension),
            **params,
        )

    @property
    def as_layout(self):
        """Determines when plotting should be returned as a layout."""
        return len(self.table_names) > 1 or len(self.dimensions) > 1

    @property
    def widgets(self):
        """The widgets to display for the PCA heatmap."""
        return pn.Column(
            self._build_widgets_row(
                PCAHeatmapWidgets.TOP_LEFT,
                PCAHeatmapWidgets.TOP_RIGHT,
            ),
            self._build_widgets_row(
                PCAHeatmapWidgets.BOTTOM_LEFT,
                PCAHeatmapWidgets.BOTTOM_RIGHT,
            ),
        )

    def update_dimension_options(self):
        """Update ``dimension`` options based on the selected ``table_name``."""
        if "PCs" not in self.adata.varm:
            dims_error = (
                f"Selected table '{self.table_name}' does not have 'PCs' in "
                "varsm. Please select a table with PCA results in varm['PCs']."
            )
            raise ValueError(dims_error)
        #
        max_dim = self.adata.varm["PCs"].shape[1] - 1
        self._update_param("dimension", (0, max_dim))

    def _on_table_name_change(self):
        super()._on_table_name_change()
        self.update_dimension_options()

    def render_heatmap(self):
        """Collect the data and render the heatmap when any settings change."""
        sorted_var_indices = np.argsort(
            self.adata.varm["PCs"][:, self.dimension]
        )
        self._indices["var"] = (
            sorted_var_indices[: self.n_var],
            sorted_var_indices[-self.n_var :],
        )
        #
        sorted_obs_indices = np.argsort(
            self.adata.obsm["X_pca"][:, self.dimension]
        )
        self._indices["obs"] = (
            sorted_obs_indices[: self.n_obs],
            sorted_obs_indices[-self.n_obs :],
        )
        #
        return self._render_heatmap().opts(
            title=f"Top and Bottom {self.var_type} in PC: {self.dimension}",
            ylabel=self.var_type,
        )

    def render_layout(self):
        """Render a layout with multiple columns or groups."""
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
