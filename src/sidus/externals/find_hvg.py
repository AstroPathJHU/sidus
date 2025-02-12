"""
Default pipelines to transform data and find highly variable genes.

Two pipelines exist, one for basic workflow in `scanpy` and one using
`sctransform` with an R extension (R must be installed).
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Union, Optional

from anndata import AnnData
import numpy as np
import scanpy as sc
from spatialdata import SpatialData

from ..shared._constants import DCONST
from ..shared._docs import _docstring
from ..tools.sdata_utils.accessors import TablesUtil
from ..tools._utils import RUtils


@_docstring.interpd
class FindHVGScanpy(TablesUtil):
    """
    `scanpy` method to normalize data and find hvg iterating on samples.

    Runs the normalize, log1p, and highly variable genes preprocessing
    steps from `scanpy`.

    Args:
        %(TablesUtil:args)s
        **kwargs: Keyword arguments for :class:`.TablesUtil`.
    """

    sc_hvg = {
        "normalize": sc.pp.normalize_total,
        "log1p": sc.pp.log1p,
        "find_hvg": sc.pp.highly_variable_genes,
    }

    def _normalize_set_defaults(self, **kwargs) -> dict:
        #
        kwargs.setdefault("inplace", True)
        kwargs.setdefault("layer", self.dtview.layer_name)
        kwargs.setdefault("exclude_highly_expressed", False)
        #
        return kwargs

    def _log1p_set_defaults(self, **kwargs) -> dict:
        #
        kwargs.setdefault("layer", self.dtview.layer_name)
        #
        return kwargs

    def _find_hvg_set_defaults(self, **kwargs) -> dict:
        #
        kwargs.setdefault("layer", self.dtview.layer_name)
        kwargs.setdefault("flavor", "seurat")
        kwargs.setdefault("n_top_genes", 2000)
        #
        return kwargs

    def basic_scanpy(
        self,
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
        normalize: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
        log1p: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
        find_hvg: Union[bool, Mapping[str, Any]] = MappingProxyType({}),
    ):
        """
        Run basic scanpy hvg pipeline

        Args:
            on_project: Perform only on the :term:`merged_key`
                of the :term:`datatype_key` group.
            on_samples: Perform only on the separate sample tables
                defined by having the same :term:`datatype_key`.
            normalize: Keyword argument mapping for
                :func:`scanpy.pp.normalize_total`.
            log1p: Keyword argument mapping for
                :func:`scanpy.pp.log1p`.
            find_hvg: Keyword argument mapping for
                :func:`scanpy.pp.highly_variable_genes`.
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            self._apply_method(
                self.sc_hvg, "normalize", normalize, c_table_name
            )
            self._apply_method(self.sc_hvg, "log1p", log1p, c_table_name)
            self._apply_method(self.sc_hvg, "find_hvg", find_hvg, c_table_name)


@_docstring.interpd
def basic_scanpy(
    *args,
    on_project: Optional[bool] = True,
    on_samples: Optional[bool] = True,
    normalize: Mapping[str, Any] = MappingProxyType({}),
    log1p: Mapping[str, Any] = MappingProxyType({}),
    find_hvg: Mapping[str, Any] = MappingProxyType({}),
    **kwargs,
):
    """
    `scanpy` method to normalize data and find hvg iterating on samples.

    Runs the normalize, log1p, and highly variable genes preprocessing
    steps from `scanpy`.

    Args:
        %(TablesUtil:args)s
        on_project: Perform only on the :term:`merged_key`
                of the :term:`datatype_key` group.
        on_samples: Perform only on the separate sample tables
            defined by having the same :term:`datatype_key`.
        normalize: Keyword argument mapping for
            :func:`scanpy.pp.normalize_total`.
        log1p: Keyword argument mapping for
            :func:`scanpy.pp.log1p`.
        find_hvg: Keyword argument mapping for
            :func:`scanpy.pp.highly_variable_genes`.
        **kwargs: Keyword arguments for :class:`.TablesUtil`.
    """
    FindHVGScanpy(*args, **kwargs).basic_scanpy(
        on_project=on_project,
        on_samples=on_samples,
        normalize=normalize,
        log1p=log1p,
        find_hvg=find_hvg,
    )


@_docstring.interpd
class FindHVGSCTransform(TablesUtil):
    """
    `SCTransform` method to normalize data and find hvg iterating on samples.

    Contains methods to run `SCTransform` from R on the input samples. Sets
    up R and checks for `Seurat` installation on `init`.

    Args:
        %(TablesUtil:args)s
        use_x: Put `SCTransform` scaled.data into :attr:`~anndata.AnnData.X`
            and store the data in :attr:`~anndata.AnnData.X` with a new
            :attr:`~anndata.AnnData.layers` indicated by this variable
            (Defaults to "raw"). Will not overwrite data if this layer
            already exists as a :attr:`~anndata.AnnData.layers`.
        key_added: This is used a a name to prepend output with. For example,
            the pipeline adds counts as a new layer named `{key_added}_counts`
            (Defaults to "sct").
        mimic_seurat_v3: A switch that will name the output feature variables
            according to the output variables from
            :func:`~scanpy.pp.highly_variable_genes` when run with "seurat_v3"
            flavor and add an "hvg" field in :attr:`~anndata.AnnData.uns` with
            the flavor set to "seurat_v3". This allows downstream plotting
            operability with scanpy's plotting hvg method. If set to `False`,
            the `key_added` will be appended to the names in
            :attr:`~anndata.AnnData.var` and the flavor will be denoted as
            "sctransform" instead.
        r_path: A path to the directory with R installed. (Defaults to
            "C:/Program Files/R").
        r_version: The version of R to run, by default the highest version
            of R installed on the computer will be used.
        **kwargs: Keyword arguments for :class:`.TablesUtil`.

    .. seealso:

        :func:`.sctransform` and :meth:`.FindHVGSCTranform.run_sctransform` for
        details on the actual implementation.
    """

    ASSAY = "sobj@assays$SCT"
    FEATURE_ATTRS = f"{ASSAY}@SCTModel.list$counts@feature.attributes"

    def __init__(
        self,
        *args,
        use_x: Union[bool, str] = "raw",
        key_added: Union[bool, str] = False,
        mimic_seurat_v3: bool = True,
        r_path: Optional[str] = None,
        r_version: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        RUtils.setup_r_home(r_path, r_version)
        RUtils.install_seurat()
        self._use_x = use_x
        self._key_added = (
            f"{key_added}{DCONST.LABEL_SPACER}" if key_added else ""
        )
        self._mimic_seurat_v3 = mimic_seurat_v3

    def _handle_kwargs(self, **kwargs):
        """
        Sets default kwargs and create an argument string that can be passed.

        Sets `verbose` and `return_only_var_genes` to `False`. Will replace
        any input '_' to '.'.
        """
        kwargs.setdefault("return_only_var_genes", "FALSE")
        kwargs.setdefault("verbose", "FALSE")
        # kwargs.setdefault("vars_to_regress", "'percent.mt'")
        #
        kwargs_str = RUtils.r_string_from_kwargs(**kwargs)
        vtr = kwargs.get("vars_to_regress", None)
        vtr = [vtr] if isinstance(vtr, str) else vtr
        return kwargs_str, vtr

    def run_sctransform(self, layer, cell_names, gene_names, obs, **kwargs):
        """
        Run SCTransform on a matrix of genes x cells.

        work flow adapted from
        https://github.com/scverse/scanpy/issues/1643#issuecomment-1564578200

        Will return a tuple with the names of the genes in the output data,
        a tuple of (scaled data, log1p counts, and counts data),
        and a tuple of (highly variable genes, gmeans, variances, residual
        variances).

        Args:
            layer: The data matrix (i.e :attr:`~anndata.AnnData.X` of the
                :class:`~anndata.AnnData`).
            cell_names: A list of the names of the cells in data matrix.
            gene_names: A list of the names of the genes in data matrix.
            obs: A :class:`~pandas.DataFrame` of observations with columns
                for the `vars_to_regress` if they were appended.
            **kwargs: Keyword arguments passed to `SCTransform`. For the arg
                names, use '_' instead of '.'.
        """
        # pylint: disable=import-outside-toplevel
        import anndata2ri
        from rpy2.robjects import r, pandas2ri
        import rpy2.robjects.packages as rpackages
        from rpy2.robjects.conversion import localconverter

        kwargs = self._handle_kwargs(**kwargs)
        with localconverter(anndata2ri.converter + pandas2ri.converter):
            # setup vars
            r.assign("mat", layer.T)
            r.assign("cell_names", cell_names)
            r.assign("gene_names", gene_names)
            r("colnames(mat) <- cell_names")
            r("rownames(mat) <- gene_names")
            # import Seurat and create object
            _ = rpackages.importr("Seurat")
            r("sobj <- CreateSeuratObject(mat)")
            # add vars to regress if they were input
            if kwargs[1]:
                for v in kwargs[1]:
                    r.assign(f"{v}data", obs[v])
                    r(f"sobj@meta.data['{v}'] <- {v}data")
            # run sctransform on data with provided inputs
            r(f"sobj <- SCTransform(sobj, {kwargs[0]})")
            # get updated genes b/c sct drops min < 5
            sct_gene_names = list(r("rownames(sobj)"))
            # Extract the SCT data
            sct_data = (
                np.asarray(r["as.matrix"](r(f"{self.ASSAY}@scale.data"))),
                np.asarray(r["as.matrix"](r(f"{self.ASSAY}@counts"))),
                np.asarray(r["as.matrix"](r(f"{self.ASSAY}@data"))),
            )
            #
            # highly variable genes, geometric mean, variance,
            # residual variance
            var_features = (
                list((r(f"{self.ASSAY}@var.features"))),
                r(f"{self.FEATURE_ATTRS}$gmean"),
                r(f"{self.FEATURE_ATTRS}$variance"),
                r(f"{self.FEATURE_ATTRS}$residual_variance"),
            )
        #
        return sct_gene_names, sct_data, var_features

    @staticmethod
    def _filter_adata_on_sct(
        adata: AnnData, gene_names: list[str], sct_gene_names: list[str]
    ) -> AnnData:
        #
        filtout_genes = list(set(gene_names) - set(sct_gene_names))
        filtout_indicator = np.in1d(gene_names, filtout_genes)
        return adata[:, ~filtout_indicator].copy()

    def _add_sct_layers(self, adata: AnnData, sct_data: tuple):
        #
        if not self._use_x:
            adata.layers[f"{self._key_added}scale_data"] = sct_data[0].T
        else:
            adata.X = sct_data[0].T
        #
        adata.layers[f"{self._key_added}counts"] = sct_data[1].T
        adata.layers[f"{self._key_added}data"] = sct_data[2].T

    def _add_sct_features(self, adata: AnnData, var_features: tuple):
        #
        suffix = f"{self._key_added}" if not self._mimic_seurat_v3 else ""
        #
        adata.var[f"{suffix}highly_variable"] = False
        adata.var.loc[var_features[0], f"{suffix}highly_variable"] = True
        #
        feature_names = ["means", "variances", "variances_norm"]
        for idx, var_feature in enumerate(feature_names):
            adata.var[f"{suffix}{var_feature}"] = var_features[idx + 1]
        #
        if self._mimic_seurat_v3:
            adata.uns["hvg"] = {"flavor": "seurat_v3"}
        else:
            adata.uns["hvg"] = {"flavor": "sctransform"}

    def _check_for_default_vars_to_regress(self, adata: AnnData, kwargs):
        #
        cols = adata.obs.columns
        vars_to_regress = []
        #
        for var_id in ["mt", "ribo", "hb"]:
            vars_to_regress += cols[
                cols.str.contains(f"^pct.*{var_id}$")
            ].tolist()
        #
        kwargs.setdefault("vars_to_regress", vars_to_regress)
        return kwargs

    def _sctransform(self, table_name: str, **kwargs):
        #
        layer = self.dtview.layer(table_name=table_name)
        adata = self.dtview.table(table_name)
        #
        if self._use_x and self._use_x not in adata.layers:
            adata.layers[self._use_x] = layer.copy()
        #
        cell_names = adata.obs_names
        gene_names = adata.var_names
        kwargs = self._check_for_default_vars_to_regress(adata, kwargs)
        #
        sct_gene_names, sct_data, var_features = self.run_sctransform(
            layer, cell_names, gene_names, adata.obs, **kwargs
        )
        #
        adata = self._filter_adata_on_sct(adata, gene_names, sct_gene_names)
        self._add_sct_layers(adata, sct_data)
        self._add_sct_features(adata, var_features)
        #
        if self._key_added == "":
            del self.dtview.sdata[table_name]
            self.dtview.sdata[table_name] = adata
        else:
            new_table_key = f"{table_name}_{self._key_added[:-1]}"
            self.dtview.sdata[new_table_key] = adata

    def sctransform(
        self,
        on_project: Optional[bool] = True,
        on_samples: Optional[bool] = True,
        **kwargs,
    ):
        """
        Runs SCTransform on a set of samples and adds the result as new tables.

        Will add the corrected counts data and log transformed data as new
        :attr:`~anndata.AnnData.layers`, naming them as `{key_added}_counts`
        and `{key_added}_data`. Will optionally add the scaled data to
        :attr:`~anndata.AnnData.X` or a new :attr:`~anndata.AnnData.layers`
        named `{key_added}_scaled_data`. Will also add columns for
        highly variable genes, means, variances, and variances norm (using the
        variance residuals for the last) in :attr:`~anndata.AnnData.var`.

        For `vars_to_regress`, pass the columns as a list and be sure that they
        exist in :attr:`~anndata.AnnData.obs`.

        Args:
            on_project: Perform only on the :term:`merged_key`
                of the :term:`datatype_key` group.
            on_samples: Perform only on the separate sample tables
                defined by having the same :term:`datatype_key`.
            **kwargs: Keyword arguments passed to `SCTransform`. For the arg
                names, use '_' instead of '.'.
        """
        table_names = self._get_tables_to_iter(on_project, on_samples)
        #
        for c_table_name in table_names:
            self._sctransform(c_table_name, **kwargs)


@_docstring.interpd
def sctransform(
    sdata: SpatialData,
    table_name: Optional[str] = None,
    dtype: Optional[str] = None,
    layer: Optional[str] = None,
    use_x: Union[bool, str] = "raw",
    key_added: Union[bool, str] = False,
    mimic_seurat_v3: bool = True,
    r_path: Optional[str] = None,
    r_version: Optional[str] = None,
    **kwargs,
):
    """
    Runs SCTransform on a set of samples and adds the result as new tables.

    Will add the corrected counts data and log transformed data as new
    :attr:`~anndata.AnnData.layers`, naming them as `{key_added}_counts`
    and `{key_added}_data`. Will optionally add the scaled data to
    :attr:`~anndata.AnnData.X` or a new :attr:`~anndata.AnnData.layers`
    named `{key_added}_scaled_data`. Will also add columns for
    highly variable genes, means, variances, and variances norm (using the
    variance residuals for the last) in :attr:`~anndata.AnnData.var`.

    For `vars_to_regress`, pass the columns as a list and be sure that they
    exist in :attr:`~anndata.AnnData.obs`.

    Args:
        %(FindHVGSCTransform:args)s
        on_project: Perform metrics only on the :term:`merged_key`
            of the :term:`datatype_key` group.
        on_samples: Perform metrics only on the separate sample tables
            defined by having the same :term:`datatype_key`.
        **kwargs: Keyword arguments passed to `SCTransform`. For the arg
                names, use '_' instead of '.'.
    """
    FindHVGSCTransform(
        sdata=sdata,
        table_name=table_name,
        dtype=dtype,
        layer=layer,
        use_x=use_x,
        key_added=key_added,
        mimic_seurat_v3=mimic_seurat_v3,
        r_path=r_path,
        r_version=r_version,
    ).sctransform(**kwargs)
