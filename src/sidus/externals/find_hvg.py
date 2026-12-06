"""Default pipelines to transform data and find highly variable genes.

Two pipelines exist, one for basic workflow in `scanpy` and one using
`sctransform` with an R extension (R must be installed).
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from sidus.logging.exceptions import HVGWorkingLayerError
from sidus.shared._constants import DCONST
from sidus.shared._docs import _docstring
from sidus.tools.handlers._tables import TablesAnalyzer
from sidus.utils._utils import RUtils


@_docstring.interpd
class FindHVGScanpy(TablesAnalyzer):
    """`scanpy` method to normalize data and find hvg iterating on samples.

    Runs the normalize, log1p, and highly variable genes preprocessing
    steps from `scanpy`.

    Args:
        %{TablesAnalyzer:args}s
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.
    """

    methods: ClassVar[dict[str, Any]] = {
        "normalize": {
            "name": sc.pp.normalize_total,
            "inplace": True,
            "layer": "<layer_name>",
            "exclude_highly_expressed": False,
        },
        "log1p": {"name": sc.pp.log1p, "layer": "<layer_name>"},
        "find_hvg": {
            "name": sc.pp.highly_variable_genes,
            "flavor": "seurat_v3",
            "n_top_genes": 2000,
            "layer": "counts",
        },
    }

    @_docstring.interpd
    def basic_scanpy(
        self,
        *,
        on_project: bool = True,
        on_samples: bool = True,
        normalize: bool | Mapping[str, Any] = True,
        log1p: bool | Mapping[str, Any] = True,
        find_hvg: bool | Mapping[str, Any] = True,
    ) -> None:
        """Run basic scanpy hvg pipeline.

        The steps work on each table's ``layer_name`` layer, or :attr:`~anndata.AnnData.X`
        when it has none. A table's first run copies that matrix to the ``counts`` layer, and
        each later run restores the matrix from ``counts`` first, so every run starts from the
        same values. ``find_hvg`` reads ``counts`` by default.

        Args:
            %{on_project}s
            %{on_samples}s
            normalize: The :func:`scanpy.pp.normalize_total` step. ``True`` runs a step with its
                default keyword arguments, ``False`` or an empty mapping skips it, and a
                mapping runs it with its keyword arguments merged over the defaults. The step
                works on each table's ``layer_name``, so the mapping takes no ``layer``.
            log1p: The :func:`scanpy.pp.log1p` step, in the forms ``normalize`` takes.
            find_hvg: The :func:`scanpy.pp.highly_variable_genes` step, in the forms
                ``normalize`` takes.

        Raises:
            HVGWorkingLayerError: If a table's ``layer_name`` is ``"counts"``, or if
                ``normalize`` or ``log1p`` names a ``layer``.
        """
        for step_name, step in (("normalize", normalize), ("log1p", log1p)):
            if isinstance(step, Mapping) and "layer" in step:
                raise HVGWorkingLayerError(HVGWorkingLayerError.STEP_LAYER, step_name)
        #
        table_names = self.tables.get_tables_to_iter(
            on_project=on_project, on_samples=on_samples
        )
        layer_names = {
            name: self.tables.get_attr("layer_name", element_id=name) for name in table_names
        }
        if "counts" in layer_names.values():
            raise HVGWorkingLayerError(HVGWorkingLayerError.COUNTS_LAYER)
        #
        for c_table_name, layer_name in layer_names.items():
            adata = self.tables.table(c_table_name)
            if "counts" not in adata.layers:
                adata.layers["counts"] = self.tables.query(c_table_name).copy()
            elif layer_name is None:
                adata.X = adata.layers["counts"].copy()
            else:
                adata.layers[layer_name] = adata.layers["counts"].copy()
            #
            self.tables.apply_method_to_tables_from_dict(
                self.methods.get("normalize"), normalize, c_table_name
            )
            self.tables.apply_method_to_tables_from_dict(
                self.methods.get("log1p"), log1p, c_table_name
            )
            self.tables.apply_method_to_tables_from_dict(
                self.methods.get("find_hvg"), find_hvg, c_table_name
            )


@_docstring.interpd
def basic_scanpy(
    *args,
    on_project: bool = True,
    on_samples: bool = True,
    normalize: bool | Mapping[str, Any] = True,
    log1p: bool | Mapping[str, Any] = True,
    find_hvg: bool | Mapping[str, Any] = True,
    **kwargs,
) -> None:
    """`scanpy` method to normalize data and find hvg iterating on samples.

    Runs the normalize, log1p, and highly variable genes preprocessing steps from `scanpy` on
    the matrix, and with the ``counts`` backup, that :meth:`~.FindHVGScanpy.basic_scanpy`
    describes.

    Args:
        %{TablesAnalyzer:args}s
        %{FindHVGScanpy.basic_scanpy:args}s
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.

    Raises:
        HVGWorkingLayerError: If a table's ``layer_name`` is ``"counts"``, or if ``normalize``
            or ``log1p`` names a ``layer``.
    """
    FindHVGScanpy(*args, **kwargs).basic_scanpy(
        on_project=on_project,
        on_samples=on_samples,
        normalize=normalize,
        log1p=log1p,
        find_hvg=find_hvg,
    )


@_docstring.interpd
class FindHVGSCTransform(TablesAnalyzer):
    """`SCTransform` method to normalize data and find hvg iterating on samples.

    Contains methods to run `SCTransform` from R on the input samples. Sets
    up R and checks for `Seurat` installation on `init`.

    Args:
        %{TablesAnalyzer:args}s
        use_x: Put the `SCTransform` scaled data into :attr:`~anndata.AnnData.X` and keep the
            prior :attr:`~anndata.AnnData.X` in the :attr:`~anndata.AnnData.layers` entry this
            names, leaving an existing entry of that name unchanged. ``None`` does not put the
            scaled data in :attr:`~anndata.AnnData.X`; it goes to a layer instead.
        key_added: A prefix for the output names. When set, the output layers are named
            `{key_added}_counts`, `{key_added}_data`, and `{key_added}_scale_data`, and the
            results are added as a new table named `{table}_{key_added}`. Otherwise the layers
            are named `counts`, `data`, and `scale_data`, replacing any layers of those names,
            and the results replace the input table.
        mimic_seurat_v3: Name the :attr:`~anndata.AnnData.var` columns as
            :func:`~scanpy.pp.highly_variable_genes` does with the "seurat_v3" flavor and
            record that flavor in the "hvg" entry of :attr:`~anndata.AnnData.uns`, so scanpy's
            hvg plot reads the results. When `False`, `key_added` prefixes the column names
            and the flavor is recorded as "sctransform".
        r_path: A path to the directory with R installed. (Defaults to
            "C:/Program Files/R").
        r_version: The version of R to run, by default the highest version
            of R installed on the computer will be used.
        **kwargs: Keyword arguments for :class:`.TablesAnalyzer`.

    .. seealso::

        :meth:`~.FindHVGSCTransform.sctransform` for the results and
        :meth:`~.FindHVGSCTransform.run_sctransform` for the `SCTransform` workflow.
    """

    ASSAY = "sobj@assays$SCT"
    MODEL_LIST = f"{ASSAY}@SCTModel.list"
    FEATURE_ATTRS = "feature.attributes"

    def __init__(
        self,
        *args,
        use_x: str | None = "raw",
        key_added: str | bool = False,
        mimic_seurat_v3: bool = True,
        r_path: str | None = None,
        r_version: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        RUtils.setup_r_home(r_path, r_version)
        RUtils.install_seurat()
        self._use_x = use_x
        self._key_added = f"{key_added}{DCONST.LABEL_SPACER}" if key_added else ""
        self._mimic_seurat_v3 = mimic_seurat_v3

    def _handle_kwargs(self, **kwargs) -> tuple[str, list[str] | None]:
        """Sets default kwargs and create an argument string that can be passed.

        Sets `verbose` and `return_only_var_genes` to `False`. Will replace
        any input '_' to '.'.
        """
        kwargs.setdefault("return_only_var_genes", "FALSE")
        kwargs.setdefault("verbose", "FALSE")
        # "vars_to_regress", "'percent.mt'"
        #
        kwargs_str = RUtils.r_string_from_kwargs(**kwargs)
        vtr = kwargs.get("vars_to_regress")
        vtr = [vtr] if isinstance(vtr, str) else vtr
        return kwargs_str, vtr

    def run_sctransform(
        self,
        layer: np.ndarray,
        cell_names: list[str],
        gene_names: list[str],
        obs: pd.DataFrame,
        **kwargs,
    ) -> tuple[list[str], tuple[np.ndarray, np.ndarray, np.ndarray], tuple]:
        """Run SCTransform on a cells by genes matrix.

        Workflow adapted from
        https://github.com/scverse/scanpy/issues/1643#issuecomment-1564578200

        Args:
            layer: The cells by genes data matrix, such as :attr:`~anndata.AnnData.X`.
            cell_names: A list of the names of the cells in data matrix.
            gene_names: A list of the names of the genes in data matrix.
            obs: A :class:`~pandas.DataFrame` of observations with columns
                for the `vars_to_regress` if they were appended.
            **kwargs: Keyword arguments passed to `SCTransform`. For the arg
                names, use '_' instead of '.'.

        Returns:
            The names of the genes `SCTransform` keeps; the genes by cells scaled data,
            corrected counts, and log1p corrected counts; and the highly variable gene names
            with the geometric means, variances, and residual variances of the kept genes.
        """
        # pylint: disable=import-outside-toplevel
        import anndata2ri  # noqa: PLC0415
        import rpy2.robjects.packages as rpackages  # noqa: PLC0415
        from rpy2.robjects import pandas2ri, r  # noqa: PLC0415
        from rpy2.robjects.conversion import localconverter  # noqa: PLC0415

        kwargs_str, vars_to_regress = self._handle_kwargs(**kwargs)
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
            if vars_to_regress:
                for v in vars_to_regress:
                    r.assign(f"{v}data", obs[v])
                    r(f"sobj@meta.data['{v}'] <- {v}data")
            # run sctransform on data with provided inputs
            r(f"sobj <- SCTransform(sobj, {kwargs_str})")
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
            a = list(r(f"names({self.MODEL_LIST})"))
            feature_attrs = f"{self.MODEL_LIST}${a[0]}@{self.FEATURE_ATTRS}"
            #
            var_features = (
                list(r(f"{self.ASSAY}@var.features")),
                r(f"{feature_attrs}$gmean"),
                r(f"{feature_attrs}$variance"),
                r(f"{feature_attrs}$residual_variance"),
            )
        #
        return sct_gene_names, sct_data, var_features

    @staticmethod
    def _filter_adata_on_sct(
        adata: AnnData, gene_names: list[str], sct_gene_names: list[str]
    ) -> AnnData:
        #
        filtout_genes = list(set(gene_names) - set(sct_gene_names))
        filtout_indicator = np.isin(gene_names, filtout_genes)
        return adata[:, ~filtout_indicator].copy()

    def _add_sct_layers(self, adata: AnnData, sct_data: tuple) -> None:
        #
        if not self._use_x:
            adata.layers[f"{self._key_added}scale_data"] = sct_data[0].T
        else:
            adata.X = sct_data[0].T
        #
        adata.layers[f"{self._key_added}counts"] = sct_data[1].T
        adata.layers[f"{self._key_added}data"] = sct_data[2].T

    def _add_sct_features(self, adata: AnnData, var_features: tuple) -> None:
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

    def _check_for_default_vars_to_regress(
        self, adata: AnnData, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        #
        cols = adata.obs.columns
        vars_to_regress = []
        #
        for var_id in ["mt", "ribo", "hb"]:
            vars_to_regress += cols[cols.str.contains(f"^pct.*{var_id}$")].tolist()
        #
        if len(vars_to_regress) > 0:
            kwargs.setdefault("vars_to_regress", vars_to_regress)
        return kwargs

    def _sctransform(self, table_name: str, **kwargs) -> None:
        #
        adata = self.tables.table(table_name)
        matrix = self.tables.query(table_name)
        #
        if self._use_x and self._use_x not in adata.layers:
            adata.layers[self._use_x] = adata.X.copy()
        #
        cell_names = adata.obs_names
        gene_names = adata.var_names
        kwargs = self._check_for_default_vars_to_regress(adata, kwargs)
        #
        sct_gene_names, sct_data, var_features = self.run_sctransform(
            matrix, cell_names, gene_names, adata.obs, **kwargs
        )
        #
        adata = self._filter_adata_on_sct(adata, gene_names, sct_gene_names)
        self._add_sct_layers(adata, sct_data)
        self._add_sct_features(adata, var_features)
        #
        if self._key_added == "":
            del self.tables.sdata[table_name]
            self.tables.sdata[table_name] = adata
        else:
            new_table_key = f"{table_name}_{self._key_added[:-1]}"
            self.tables.sdata[new_table_key] = adata

    @_docstring.interpd
    def sctransform(
        self,
        *,
        on_project: bool = True,
        on_samples: bool = True,
        **kwargs,
    ) -> None:
        """Runs SCTransform on the selected tables.

        Adds the corrected counts and log1p corrected counts as
        :attr:`~anndata.AnnData.layers` named ``counts`` and ``data``, and the scaled data to
        :attr:`~anndata.AnnData.X` or a layer named ``scale_data`` as ``use_x`` directs, each
        name prefixed by ``key_added`` when it is set. Adds columns for highly variable genes,
        means, variances, and normalized variances (the residual variances) to
        :attr:`~anndata.AnnData.var`, and drops the genes `SCTransform` excludes. With
        ``key_added`` the results are added as a new table; otherwise they replace the input
        table.

        For ``vars_to_regress``, pass the columns as a list and be sure that they exist in
        :attr:`~anndata.AnnData.obs`.

        Args:
            %{on_project}s
            %{on_samples}s
            **kwargs: Keyword arguments passed to `SCTransform`. For the arg
                names, use '_' instead of '.'.
        """
        table_names = self.tables.get_tables_to_iter(
            on_project=on_project, on_samples=on_samples
        )
        #
        for c_table_name in table_names:
            self._sctransform(c_table_name, **kwargs)


@_docstring.interpd
def sctransform(
    *args,
    on_project: bool = True,
    on_samples: bool = True,
    sctransform_kwargs: Mapping[str, Any] = MappingProxyType({}),
    **kwargs,
) -> None:
    """Runs SCTransform from R on the selected tables.

    Adds the results :meth:`~.FindHVGSCTransform.sctransform` describes.

    Args:
        %{FindHVGSCTransform:args}s
        %{FindHVGSCTransform.sctransform:args}s
        sctransform_kwargs: Keyword arguments passed to `SCTransform`. For the arg names, use
            '_' instead of '.'.
        **kwargs: Keyword arguments for :class:`~.FindHVGSCTransform`.
    """
    FindHVGSCTransform(*args, **kwargs).sctransform(
        on_project=on_project, on_samples=on_samples, **sctransform_kwargs
    )
