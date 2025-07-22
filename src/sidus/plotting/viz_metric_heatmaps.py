"""
Methods and functions for plotting the PCA in an :class:`~anndata.AnnData`.
"""

from bokeh.models.formatters import CustomJSTickFormatter
import holoviews as hv
import numpy as np
import panel as pn
import param

from .hv_base import HVSDataPlotBase, HVRenderBase
from .hv_utils import CategorySegments, CategoryLabels, Dendrogram
from ..shared._constants import HeatmapWidgets, PCAHeatmapWidgets


class HeatmapBase(HVSDataPlotBase, HVRenderBase):
    """
    base class for heatmapping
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
    n_obs = param.Integer(default=500, bounds=(0, 10000))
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
        """
        Logical which determines when plotting should be returned as a layout.
        """
        return len(self.table_names) > 1

    @property
    def widgets(self):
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
        """
        Custom formatter for the heatmap ticks.
        """
        return CustomJSTickFormatter(
            code="""
            var parts = tick.split('-');
            return parts.length > 1 ? parts.slice(1).join('-') : tick;
        """
        )

    def _rank_options(self, element):
        """
        Returns the rank obs or var options for the heatmap.
        """
        return ["None"] + getattr(self.adata, element).select_dtypes(
            include=np.number
        ).columns.tolist()

    def _on_table_name_change(self):
        #
        super()._on_table_name_change()
        #
        self._update_param("n_obs", (0, min(self.adata.n_obs, 10000)))
        self._update_param("n_var", (0, min(self.adata.n_vars, 1000)))
        self._update_param("rank_var_by", self._rank_options("var"))
        self._update_param("rank_obs_by", self._rank_options("obs"))

    def _initialize_params(self):
        self._on_table_name_change()

    def _on_var_column_change(self):
        self._update_param(
            "var_names", ["None"] + self._update_var_column_options()
        )

    def _select_var_indices_var_name(self):
        #
        # if a list of var names are passed for each group in groupby
        #
        if isinstance(self.var_names[0], list):
            return dict(zip(self.var_groups, self.var_names))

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
        idxs = np.argsort(
            np.ravel(self._layer(self.adata, ravel=False).mean(axis=0))
        )[-self.n_var :]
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
        """
        Select random observations from the dataset.
        """
        return np.random.choice(
            self.adata.obs_names, self.n_obs, replace=False
        ).tolist()

    def _select_obs_indices(self):
        if self.rank_obs_by != "None":
            return self._select_obs_indices_rank_obs_by()
        return self._select_obs_indices_random_n()

    def _prepare_indices(self, indices, adata_element="var"):
        #
        categories = None
        group_order = (
            self.groupby_groups if adata_element == "obs" else self.var_groups
        )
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
                "xrotation": 90,
                "yrotation": self.__init_axes.get("xrotation"),
            }
        )
        return (var_names, obs_names, _hmap_data)

    def _get_data_df(self):
        """
        Create a heatmap based on the var and obs indices passed
        """
        var_names, _, var_cats = self._prepare_indices(self._indices["var"])
        obs_names, obs_indices, obs_cats = self._prepare_indices(
            self._indices["obs"], adata_element="obs"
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
        #
        # add vmin and vmax args
        rng = tuple(np.percentile(_hmap_data[2], [1, 99]))
        #
        hmap_data = self._invert_options(obs_names, var_names, _hmap_data)
        #
        return hmap_data, rng

    def _render_heatmap(self):
        """
        Create a heatmap based on the var and obs indices passed
        """
        hmap_data, rng = self._get_data_df()
        return hv.HeatMap(hmap_data, vdims=hv.Dimension("z", range=rng)).opts(
            cmap=self._init_cmap, **self.plot_options
        )

    @param.depends("_nrenders", watch=False)
    def render_graph(self):
        """
        collect the data and render the heatmap when any settings change.
        """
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
        """
        render a layout with multiple columns or groups
        """
        cols = min(len(self.table_names), 4)
        #
        layouts = []
        for table_name in self.table_names:
            if table_name is not None:
                self.table_name = table_name
            layouts.append(self.render_graph())
        #
        return hv.Layout(layouts).opts(shared_axes=False).cols(cols)


class CompositeHeatmap(HeatmapBase):
    """
    Class for plotting composite heatmap with segments, labels, and dendrograms.

    if self.dendrogram_key is not None:
            return self.adata.uns[self.dendrogram_key]["categories_ordered"]

    """

    rank_key = param.Selector(default=None, objects=[])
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
    segment_line_width = param.Integer(default=20, doc="Width of the segments.")

    @property
    def groupby_opts(self):
        """
        Returns the groupby options for the heatmap.
        """
        return ["None"] + self.adata.obs.columns[
            (self._adata_nunique["obs"] < 50) & (self._adata_nunique["obs"] > 1)
        ].tolist()

    @property
    def rank_opts(self):
        """
        Returns the rank options for the heatmap.
        """
        rank_opts = []
        for key, value in self.adata.uns.items():
            if (
                isinstance(value, dict)
                and "names" in value
                and isinstance(value["names"], np.recarray)
            ):
                rank_opts.append(key)
        return ["None"] + rank_opts

    def _validate_dendrogram_input(self):
        """
        Validates the group order input parameters.
        """
        if self.dendrogram_key is None:
            return
        #
        if self.dendrogram_key not in self.adata.uns:
            raise ValueError(
                f"dendrogram_key '{self.dendrogram_key}' not found in "
                "adata.uns"
            )
        if self.groupby != "None":
            if self.adata.uns[self.dendrogram_key]["groupby"] != [self.groupby]:
                raise ValueError(
                    f"dendrogram_key '{self.dendrogram_key}' does not"
                    f" match groupby '{self.groupby}'"
                )
        else:
            self.groupby = self.adata.uns[self.dendrogram_key]["groupby"][0]
        if (
            self.groupby_groups != ["All"]
            or self.var_groups != ["All"]
            or self.var_names[0] is not None
            or self.rank_var_by != "None"
        ):
            raise ValueError(
                f"dendrogram_key '{self.dendrogram_key}' requires "
                "groupby_groups, var_groups, var_names, and rank_var_by"
                " to be empty"
            )
        self.groupby_groups = self.adata.uns[self.dendrogram_key][
            "categories_ordered"
        ]
        self.var_groups = self.groupby_groups

    def _validate_rank_key_input(self):
        """
        Validates the rank key input parameters.
        """
        #
        if self.rank_key == "None":
            return
        # Get the variable groups from the rank key
        var_groups = list(self.adata.uns[self.rank_key]["names"].dtype.names)
        #
        if self.var_groups != ["All"]:
            if not set(self.var_groups).issubset(set(var_groups)):
                raise ValueError(
                    f"var_groups '{self.var_groups}' must be a subset of "
                    f"the keys in rank_key '{self.rank_key}'"
                )
        else:
            self.var_groups = var_groups
        #
        if self.rank_var_by != "None" or self.var_names[0] is not None:
            raise ValueError(
                "when rank_key is provided, neither rank_var_by nor"
                " var_names can be provided."
            )

    def _validate_rank_var_by_input(self):
        """
        Validates the rank_var_by input parameters.
        """
        if self.rank_var_by == "None":
            return
        if self.var_names[0] is not None or self.var_groups != ["All"]:
            raise ValueError(
                "when rank_var_by is provided neither var_names "
                "nor var_groups can be set"
            )

    def _validate_var_names_input(self):
        """Validates the var_names input parameters."""
        #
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
            raise ValueError(
                "var_groups must be provided and have the same length as "
                "var_names when var_names is provided, found "
                f"{self.var_groups}."
            )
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
            raise ValueError(
                "var_groups provided but no groupby, rank_key, or var_names "
                "provided."
            )

    def _validate_groupby_input(self):
        """Validates the groupby input parameters."""
        if self.groupby == "None":
            return
        group_options = list(self.adata.obs[self.groupby].unique())
        if self.groupby_groups == ["All"]:
            self.groupby_groups = group_options
        elif not set(self.groupby_groups).issubset(group_options):
            raise ValueError(
                f"groupby_groups '{self.groupby_groups}' must be a subset"
                f" of the unique values in '{self.groupby}'"
            )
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
            raise ValueError(
                f"var_groups '{self.var_groups}' must be a subset of "
                f" of the unique values in '{self.groupby}'"
            )

    def _on_var_groups_change(self):
        """
        Update the n_var parameter based number of var_groups.
        """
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
        """
        Update the n_var parameter based number of groupby_groups.
        """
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
        # if rank key is passed then get top n names for each group
        n_vals = int(np.floor(self.n_var / len(self.var_groups)))
        #
        return {
            cat: self.adata.uns[self.rank_key]["names"][:n_vals][cat]
            for cat in self.var_groups
        }

    def _select_var_indices_groupby(self):
        # by default get top n in each group
        var_names = {}
        n_vals = int(np.floor(self.n_var / len(self.var_groups)))
        #
        for cat in self.var_groups:
            #
            groups = ["obs", self.groupby, [cat]]
            adata = self._filter_adata_on_groups(groups)
            _x = self._layer(adata, ravel=False)
            idx = np.argsort(np.ravel(_x.mean(axis=0)))[-n_vals:]
            #
            if self.var_column not in (None, "None"):
                var_names[cat] = adata.var[self.var_column].iloc[idx].tolist()
            else:
                var_names[cat] = adata.var.index[idx].tolist()
        return var_names

    def _select_var_indices(self):
        if self.rank_key != "None":
            return self._select_var_indices_rank_key()
        if self.var_names[0] not in (None, "None"):
            return self._select_var_indices_var_name()
        if self.rank_var_by != "None":
            return self._select_var_indices_rank_var_by()
        if self.groupby != "None":
            return self._select_var_indices_groupby()
        return self._select_var_indices_top_n()

    def _group_and_summarize_obs(self):
        """
        Group the observations by the groupby column and summarize the data.
        """
        group_indices = self.adata.obs.groupby(self.groupby, observed=False)[
            self.groupby
        ].apply(lambda g: g.index.to_numpy())
        group_indices = group_indices[self.groupby_groups]
        group_counts = group_indices.apply(len)
        #
        return group_indices, group_counts, group_counts.sum()

    def _allocate_obs_group_sizes(self, group_counts, total_n):
        """
        Allocate observations group sizes.
        """
        # Floor-based proportional targets
        raw_props = group_counts / total_n * self.n_obs
        floor_targets = np.floor(raw_props).astype(int)
        remainders = raw_props - floor_targets

        # Distribute leftover samples to groups with largest remainder
        allocated = floor_targets.copy()
        to_distribute = self.n_obs - allocated.sum()
        if to_distribute > 0:
            top_up_groups = remainders.nlargest(to_distribute).index
            allocated[top_up_groups] += 1
        return allocated

    def _ranked_obs_indices(self, indices, size):
        """
        Selects observation indices based on ranking by a column.
        """
        return (
            self.adata.obs[self.rank_obs_by][indices]
            .nlargest(size)
            .index.to_numpy()
        )

    def _allocate_obs_indices(self, group_indices, residual_n, allocated):
        #
        result = {}
        eligible = []
        # Initial allocation
        for group in allocated.index:
            idx = group_indices[group]
            target = allocated[group]
            available = len(idx)

            if available <= target:
                result[group] = idx
                residual_n -= available
            else:
                if self.rank_obs_by == "None":
                    sampled = np.random.choice(idx, size=target, replace=False)
                else:
                    sampled = self._ranked_obs_indices(idx, target)
                result[group] = sampled
                residual_n -= target
                leftover = np.setdiff1d(idx, sampled, assume_unique=True)
                eligible.append((group, leftover, len(leftover)))

        # Distribute any remaining
        if residual_n > 0 and eligible:
            total_remaining = sum(extra for _, _, extra in eligible)
            for group, leftover, extra in eligible:
                n_extra = min(
                    round(residual_n * extra / total_remaining),
                    len(leftover),
                    residual_n,
                )
                if self.rank_obs_by == "None":
                    sampled_extra = np.random.choice(
                        leftover, size=n_extra, replace=False
                    )
                else:
                    sampled_extra = self._ranked_obs_indices(leftover, n_extra)
                result[group] = np.concatenate([result[group], sampled_extra])
                residual_n -= n_extra
                if residual_n <= 0:
                    break

        # Return the result
        return result

    def _select_obs_indices_groupby(self):
        """
        Select observations from each group in the groupby.

        Either selects randomly or ranked by rank_obs_by column.

        Returns:
            dict: A dictionary mapping each category in groupby_groups to a
                list of random observation indices.
        """
        group_indices, group_counts, total_n = self._group_and_summarize_obs()
        if self.n_obs >= total_n:
            return group_indices.to_dict()
        allocated = self._allocate_obs_group_sizes(group_counts, total_n)
        return self._allocate_obs_indices(group_indices, self.n_obs, allocated)

    def _select_obs_indices(self):
        if self.groupby != "None":
            return self._select_obs_indices_groupby()
        if self.rank_obs_by != "None" and self.groupby == "None":
            return self._select_obs_indices_rank_obs_by()
        return self._select_obs_indices_random_n()

    def _groupby_label(self, adata_element="var"):
        """
        Returns the groupby label for the heatmap.
        """
        if adata_element == "var" and (
            (self.rank_key != "None" and self.dendrogram_key is None)
            or self.var_names[0] is not None
        ):
            return "var groups"
        return self.groupby

    def _groupby_order(self, adata_element="var"):
        """
        Returns the groupby order for the heatmap.
        """
        if adata_element == "var":
            return self.var_groups
        return self.groupby_groups

    def _category_segments(self, adata_element="var"):
        #
        return CategorySegments(
            indices=self._indices[adata_element],
            invert_axes=self.invert_axes,
            groupby=self._groupby_label(adata_element),
            groupby_order=self._groupby_order(adata_element),
            plot_options={"cmap": self.cmap},
            horizontal_padding=self.horizontal_padding,
            vertical_padding=self.vertical_padding,
            line_width=self.segment_line_width,
            element=adata_element,
        ).render_segments()

    def _category_labels(self, adata_element="var"):
        #
        return CategoryLabels(
            indices=self._indices[adata_element],
            invert_axes=self.invert_axes,
            groupby=self._groupby_label(adata_element),
            groupby_order=self._groupby_order(adata_element),
            element=adata_element,
        ).render_labels()

    def _dendrograms(self, adata_element="var"):
        return Dendrogram(
            dendrogram_data=self.adata.uns[self.dendrogram_key],
            indices=self._indices[adata_element],
            invert_axes=self.invert_axes,
            groupby=self.groupby,
            element=adata_element,
        ).render_dendrogram()

    def _render_heatmap_with_categories(self):
        """
        collect the data and render the heatmap with category labels.
        """
        #
        hmap = self._render_heatmap()
        #
        segments, labels = [], []
        #
        if isinstance(self._indices["obs"], dict):
            #
            self._update_cmap(
                self.adata.obs.loc[:, self.groupby],
                use_init=False,
                uns=self.adata.uns,
            )
            #
            segments.append(self._category_segments(adata_element="obs"))
            labels.append(self._category_labels(adata_element="obs"))
        #
        if isinstance(self._indices["var"], dict):
            if isinstance(self.cmap, str) or not set(self.var_groups).issubset(
                set(self.cmap.keys())
            ):
                self.cmap = "Set1"
            segments.append(self._category_segments(adata_element="var"))
            labels.append(self._category_labels(adata_element="var"))
        #
        return hv.Overlay(
            [hmap, *segments, *labels],
        ).opts(yformatter=self.formatter, xformatter=self.formatter)

    def _render_heatmap_with_dendrograms(self):
        """
        collect the data and render the heatmap with dendrograms.
        """
        #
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
        """
        collect the data and render the heatmap when any settings change.
        """
        #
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


class PCAHeatmap(HeatmapBase):
    """
    Class for plotting the PCA Heatmap as a HoloViews panel.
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
        """
        Logical which determines when plotting should be returned as a layout.
        """
        return len(self.table_names) > 1 or len(self.dimensions) > 1

    @property
    def widgets(self):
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

    def _on_table_name_change(self):
        super()._on_table_name_change()
        self.update_dimension_options()

    def render_heatmap(self):
        """
        collect the data and render the heatmap when any settings change.
        """
        #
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
