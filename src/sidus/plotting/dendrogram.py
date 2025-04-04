"""Build a basic dendrogram with HoloViews"""

import math
from typing import Optional

import holoviews as hv
import numpy as np
import param
from .vizbase import MetricsPlotBase


class Dendrogram(MetricsPlotBase):
    """basic class for building a dendrogram"""

    dendrogram_key = param.Selector(default=None, objects=[])
    kind = param.Selector(default="dendrogram", objects=["dendrogram"])

    def __init__(
        self,
        *args,
        indices: Optional[dict] = None,
        direction: Optional[str] = "horizontal",
        **kwargs,
    ):

        self.categories = self.dcoord = self.icoord = None
        self.direction = direction
        super().__init__(*args, **kwargs)
        self._get_category_locations(indices)

    def _get_category_locations(self, indices):
        #
        if indices is None:
            self.dendro_locs = None
            return
        #
        locations = []
        loc_ind = 1
        #
        for cat in self.categories:
            cat_len = len(indices[cat])
            locations.append([loc_ind, cat_len])
            loc_ind += cat_len
        #
        self.dendro_locs = locations

    def update_dendrogram_key_options(self):
        """update options for the dendrogram key"""
        uns_keys = list(self.adata.uns.keys())
        dendrogram_keys = [
            k
            for k in uns_keys
            if "dendrogram_info" in self.adata.uns[k]
            or "ivl" in self.adata.uns[k]
        ]
        self._update_param("dendrogram_key", dendrogram_keys)
        self._on_dendrogram_key_change()

    @param.depends("table_name", watch=True)
    def _on_table_change(self):
        super()._on_table_change()
        self.update_dendrogram_key_options()

    @param.depends("dendrogram_key", watch=True)
    def _on_dendrogram_key_change(self):
        #
        if self.dendrogram_key is None:
            return
        #
        dendrogram_info = self.adata.uns[self.dendrogram_key]
        #
        if "dendrogram_info" in dendrogram_info:
            self.categories = dendrogram_info["categories_ordered"]
            self.dcoord = dendrogram_info["dendrogram_info"]["dcoord"]
            self.icoord = dendrogram_info["dendrogram_info"]["icoord"]
        else:
            self.categories = dendrogram_info["ivl"]
            self.dcoord = dendrogram_info["dcoord"]
            self.icoord = dendrogram_info["icoord"]

    def _get_dendrogram_paths(self):
        # leaves branch in the horizontal direction
        if self.dendro_locs is None:
            if self.direction == "horizontal":
                return [
                    np.column_stack([x, y])
                    for x, y in zip(self.dcoord, self.icoord)
                ]
            return [
                np.column_stack([y, x])
                for x, y in zip(self.dcoord, self.icoord)
            ]
        #
        n_groups = len(self.categories)
        _paths = []
        imax = 10 * math.ceil(np.max(self.icoord) / 10)
        #
        for x, y in zip(self.dcoord, self.icoord):
            _shifted = (np.array(y) / imax) * n_groups
            y_new = [
                self.dendro_locs[_base][0]
                + self.dendro_locs[_base][1] * _offset
                for _base, _offset in zip(_shifted.astype(int), _shifted % 1)
            ]
            if self.direction == "horizontal":
                _paths.append(np.column_stack([x, y_new]))
            else:
                _paths.append(np.column_stack([y_new, x]))
        #
        return _paths

    def render_dendrogram(self):
        """render the dendrogram"""
        return hv.Path(self._get_dendrogram_paths()).opts(**self.plot_options)
