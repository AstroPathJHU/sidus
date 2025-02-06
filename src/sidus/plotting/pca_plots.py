"""
Methods and functions for plotting the PCA in an :class:`~anndata.AnnData`.
"""

from dataclasses import dataclass

import holoviews as hv
import numpy as np
import panel as pn
import param
from spatialdata import SpatialData
from scipy.sparse import issparse

hv.extension("bokeh")


def get_top_bottom_indicies(dim_array, idx, n):
    """
    Gets the top and bottom indicies of an array.

    Args:
        dim_array: The array to get the indicies from.
        idx: The index for the second dimension when accessing.
        n: The number of indicies to return.

    Returns:
        A tuple of the bottom n and top n indicies
    """

    # sct_adata2.varm['PCs']
    d = dim_array[:, idx]
    #
    sorted_indices = np.argsort(d)
    bottom_n_indices = sorted_indices[:n]
    # Reverse the indices to get the indices in descending order
    top_n_indices = sorted_indices[::-1][:n]
    return bottom_n_indices, top_n_indices[::-1]


def get_layer_data(
    adata,
    var_indicies,
    obs_indicies,
    layer=None,
    uselog=False,
    invert_axes=True,
):
    """
    Get the data from a layer in anndata, using the var and obs.

    Args:
        adata: The anndata to get the data from
        var_indicies: The var indicies to collect the data from
        obs_indicies: The obs indicies to collect the data from
        layer: The layer to use for the plot, defaults to 'X'
        invert_axes: Switch to return the transpose of the data.
    """
    #
    if layer is not None and layer != "X":
        _x = adata.layers[layer]
    else:
        _x = adata.X
    #
    var_indicies = np.concatenate(var_indicies)
    obs_indicies = np.concatenate(obs_indicies)
    var_names = adata.var_names[var_indicies].tolist()
    obs_names = adata.obs_names[obs_indicies].tolist()
    #
    if _x.shape[0] < _x.shape[1]:
        hmap_data = _x[:, var_indicies]
        hmap_data = hmap_data[obs_indicies]
    else:
        hmap_data = _x[obs_indicies]
        hmap_data = hmap_data[:, var_indicies]
    #
    if issparse(hmap_data):
        hmap_data = np.array(hmap_data.todense())
    if uselog and np.min(hmap_data) >= 0:
        hmap_data = np.log1p(hmap_data)
    #
    if invert_axes:
        return obs_names, var_names, hmap_data.T
    return var_names, obs_names, hmap_data


@dataclass
class PCAHeatmapOptions:
    """
    dataclass for the PCA Heatmap defaults
    """

    cmap: str = "Viridis"
    ylabel: str = "Genes"
    title: str = "Heatmap of Genes"
    xaxis: str = "bare"
    width: int = 800
    height: int = 400
    colorbar: bool = True


class PCAHeatmap(param.Parameterized):
    """
    Class for plotting the PCA Heatmap as a HoloViews panel.
    """

    sample = param.ClassSelector(class_=SpatialData, doc="SpatialData object")
    table_name = param.ObjectSelector(default=None, objects=[])
    pc = param.Integer(default=0, bounds=(0, 49))
    layer = param.ObjectSelector(default=None, objects=[])
    uselog = param.ObjectSelector(default=False, objects=[True, False])

    def __init__(self, sample: SpatialData, plot_options=None, **params):
        #
        if not sample.tables:
            raise ValueError(
                "SpatialData object must contain at least one table."
            )
        #
        super().__init__(sample=sample, **params)
        self.plot_options = PCAHeatmapOptions(**(plot_options or {}))
        self.update_sample(sample)

    @property
    def adata(self):
        """Returns the AnnData object for the currently selected table."""
        return self.sample.tables[self.table_name]

    def update_sample(self, new_sample: SpatialData):
        """
        Dynamically update the SpatialData object and refresh table options.
        """
        self.sample = new_sample
        self.param.table_name.objects = list(new_sample.tables.keys())
        self.table_name = self.param.table_name.objects[0]
        self.update_layer_options()
        self.update_pcs_options()

    def update_layer_options(self):
        """Update `layer` options based on the selected `table_name`."""
        layers = list(self.adata.layers.keys())
        if "X" not in layers:
            layers.insert(0, "X")
        #
        self.param.layer.objects = layers
        # this needs updating
        self.layer = layers[0] if layers else None

    def update_pcs_options(self):
        """Update `pc` options based on the selected `table_name`."""
        if "pca" not in self.adata.uns:
            raise ValueError(
                f"table {self.table_name} does not have a 'pca' field in uns"
            )
        #
        max_pc = self.adata.uns["pca"]["variance"].shape[0] - 1
        self.param.pc.bounds = (0, max_pc)
        self.pc = max(min(self.pc, max_pc), 0)

    @param.depends("table_name", watch=True)
    def _on_table_change(self):
        self.update_layer_options()
        self.update_pcs_options()

    @param.depends("table_name", "pc", "layer", "uselog")
    def render_heatmap(self):
        """
        collect the data and render the heatmap when any settings change.
        """
        if not self.adata:
            return hv.Text(0, 0, "No valid table selected.").opts(
                width=400, height=300
            )
        #
        adata = self.sample[self.table_name]
        var_indices = get_top_bottom_indicies(adata.varm["PCs"], self.pc, 10)
        obs_indices = get_top_bottom_indicies(adata.obsm["X_pca"], self.pc, 500)
        hmap_data = get_layer_data(
            adata,
            var_indices,
            obs_indices,
            layer=self.layer,
            uselog=self.uselog,
        )
        #
        rng = tuple(np.percentile(hmap_data[2], [5, 95]))
        #
        return hv.HeatMap(hmap_data, vdims=hv.Dimension("z", range=rng)).opts(
            **vars(self.plot_options)
        )


def pca_heatmap(sample, **opts):
    """
    Creates an interactive heatmap visualization using SpatialData.

    Parameters:
        sample (SpatialData): The SpatialData object containing tables.
        opts (dict, optional): Custom Holoviews options.

    Returns:
        pn.Row: A Panel layout with widgets and the interactive heatmap.
    """
    _hmap = PCAHeatmap(sample, plot_options=opts)

    widgets = pn.WidgetBox(
        pn.Param(
            _hmap,
            name="PCA Heatmap Settings",
            parameters=["table_name", "pc", "layer", "uselog"],
        )
    )

    dmap = hv.DynamicMap(_hmap.render_heatmap)

    return pn.Row(dmap, widgets)
