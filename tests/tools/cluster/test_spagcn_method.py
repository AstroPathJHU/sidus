"""Tests for `sidus.tools.spagcn`."""

import numpy as np
import pandas as pd

from sidus import tools as tl


def test_pred_and_refined_pred_recover_domains_when_run(domain_sdata):
    """Each sample's table gains categorical `pred` and `refined_pred` matching its domains."""
    tl.spagcn(domain_sdata, n_clusters=2)

    planted = np.repeat([0, 1], 15)
    for table in domain_sdata.tables.values():
        for key in ("pred", "refined_pred"):
            labels = table.obs[key]
            assert isinstance(labels.dtype, pd.CategoricalDtype)
            assert len(set(zip(planted, labels, strict=True))) == labels.nunique() == 2
