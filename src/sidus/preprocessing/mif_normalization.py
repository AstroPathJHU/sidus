"""
normalizations methods for mIF datasets
"""

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.preprocessing import StandardScaler


def normalize_and_scale_mif(sdata, table_name, epsilon=0.01):
    """
    Preprocess the mIF data by applying log transformation and scaling.

    """
    adata = sdata[table_name]
    sc.pp.filter_cells(adata, min_counts=0)
    adata.layers["counts"] = adata.X.copy()
    adata.X = np.log10(adata.X + epsilon)
    adata.layers["log10"] = adata.X.copy()
    # np.isnan(adata.X).any()
    adata.X = StandardScaler().fit_transform(adata.X)


def map_phenotypes_to_columns(sdata, table_name=None):
    """
    Map phenotypes to columns in the adata object.

    Args:
        adata: AnnData object containing the data.
        phenotype_col: Column name in adata.obs containing phenotypes.
        prefix: Prefix for the new columns.
    """
    adata = sdata[table_name]
    if "ptype" not in adata.obs.columns and "phenotype" in adata.obs.columns:
        adata.obs["ptype"] = adata.obs["phenotype"].map(
            adata.uns["astropath_keys"]["ptype_values"]
        )
    elif "ptype" in adata.obs.columns and "phenotype" not in adata.obs.columns:
        inverted_keys = {
            v: k for k, v in adata.uns["astropath_keys"]["ptype_values"].items()
        }
        adata.obs["phenotype"] = adata.obs["ptype"].map(inverted_keys)
    else:
        raise ValueError(
            "Neither 'ptype' nor 'phenotype' columns found in adata.obs."
        )
    #
    adata.obs = adata.obs.join(
        pd.get_dummies(adata.obs["phenotype"]).astype(int)
    )
    #
    adata.obs["exprphenotype"] = adata.obs["exprphenotype"].astype(int)
    for key, val in adata.uns["astropath_keys"]["expr_bitvalues"].items():
        adata.obs[key] = ((adata.obs["exprphenotype"] & val) == val).astype(int)
