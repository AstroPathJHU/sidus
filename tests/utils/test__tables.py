"""Test table utility functions."""

import pandas as pd
import pytest
from anndata import AnnData
from anndata.acc import A
from pandas import CategoricalDtype
from spatialdata import SpatialData

from sidus.shared._constants import SIDUSCONST
from sidus.utils._tables import (
    _get_one_table_value_key,
    _get_table_value_keys,
    concat_tables,
    get_sidus_keys,
    update_sidus_attrs,
)


class TestUpdateSidusAttrs:
    """Tests for `update_sidus_attrs`."""

    def test_update_sidus_attrs_raises_for_spatialdata_without_table_key(self):
        """Passing a SpatialData without a table_key should raise."""
        sdata = SpatialData()
        with pytest.raises(TypeError, match="a SpatialData instance"):
            update_sidus_attrs(sdata)

    def test_update_sidus_attrs_anndata(self, mock_sdata_param):
        """Calling with an AnnData should set sidus attrs and add sampleid."""
        sdata, params = mock_sdata_param
        with_attrs = params["with_attrs"]
        sampleid = params["sampleid"]
        #
        table = sdata[f"{sampleid}_rna"]
        updated = update_sidus_attrs(table, datatype_key="rna", modality_key="visium")

        # returns the same AnnData and sets attrs
        assert updated is table
        assert SIDUSCONST.ATTRS_KEY in table.uns
        attrs = table.uns[SIDUSCONST.ATTRS_KEY]
        assert attrs[SIDUSCONST.DATATYPE_KEY] == "rna"
        assert attrs[SIDUSCONST.MODALITY_KEY] == "visium"

        # sampleid column should be present in obs
        # (may be filled with None/table_key)
        sample_col = attrs[SIDUSCONST.SAMPLEID_KEY]
        assert sample_col == SIDUSCONST.SAMPLE_LABEL
        assert sample_col in table.obs.columns
        assert isinstance(table.obs[sample_col].dtype, CategoricalDtype)
        sample_vals = {sampleid} if with_attrs else {"unknown"}
        assert set(table.obs[sample_col].astype(str).unique()) == sample_vals

    def test_update_sidus_attrs_new_key(self, mock_sdata):
        """If table_key differs from sampleid label, the table is renamed."""
        # create a table under a generic key so rename logic is exercised
        mock_sdata["rna"] = mock_sdata["test_rna"].copy()
        assert "rna" in mock_sdata

        # call update to rename "rna" -> "pt16_rna"
        mock_sdata = update_sidus_attrs(
            mock_sdata, table_key="rna", datatype_key="rna", sampleid=["pt1"]
        )
        assert "rna" not in mock_sdata
        assert "pt1_rna" in mock_sdata

        returned_table = mock_sdata["pt1_rna"]
        attrs = returned_table.uns[SIDUSCONST.ATTRS_KEY]
        sample_col = attrs[SIDUSCONST.SAMPLEID_KEY]
        assert sample_col in returned_table.obs.columns
        assert isinstance(returned_table.obs[sample_col].dtype, CategoricalDtype)
        assert set(returned_table.obs[sample_col].astype(str).unique()) == {"pt1"}


class TestGetSidusKeys:
    """Tests for `get_sidus_keys`."""

    def test_get_sidus_keys_raises_for_non_anndata(self):
        """Passing a non-AnnData object should raise TypeError."""
        with pytest.raises(TypeError, match="input must be a AnnData instance to get keys"):
            get_sidus_keys("not_anndata")

        with pytest.raises(TypeError, match="input must be a AnnData instance to get keys"):
            get_sidus_keys({"dict": "object"})

    def test_get_sidus_keys_initializes_missing_attrs(self):
        """When attrs are missing, get_sidus_keys should initialize them."""
        df = pd.DataFrame({"cell_id": range(10)})
        df.index = df.index.astype(str)
        table = AnnData(obs=df)

        datatype_key, merged_key, sampleid_key, modality_key = get_sidus_keys(table)
        assert SIDUSCONST.ATTRS_KEY in table.uns
        assert datatype_key == "unknown"
        assert modality_key == "unknown"
        assert merged_key == SIDUSCONST.MERGED_KEY_ID
        assert sampleid_key == SIDUSCONST.SAMPLE_LABEL

    def test_get_sidus_keys_return_order(self):
        """Verify get_sidus_keys returns tuple in correct order."""
        df = pd.DataFrame({"cell_id": range(10)})
        df.index = df.index.astype(str)
        table = AnnData(obs=df)
        update_sidus_attrs(
            table, datatype_key="protein", modality_key="imaging", merged_key="batch_A"
        )

        result = get_sidus_keys(table)
        assert result[0] == "protein"  # datatype_key
        assert result[1] == "batch_A"  # merged_key
        assert isinstance(result[2], str)  # sampleid_key
        assert result[3] == "imaging"  # modality_key


class TestConcatTables:
    """Tests for `concat_tables`."""

    def test_concat_samples(self, mock_sdata):
        """Test concat_tables method works."""
        mock_sdata["pt14_rna"] = mock_sdata["test_rna"].copy()
        mock_sdata["pt14_rna"].obs["sampleid"] = "pt14"
        update_sidus_attrs(mock_sdata, table_key="pt14_rna", sampleid=["pt14"])
        concat_tables(mock_sdata, datatype="rna")
        assert len(mock_sdata.tables) == 4


class TestGetOneTableValueKey:
    """Tests for `_get_one_table_value_key`."""

    @pytest.mark.parametrize(
        ("column", "expected"),
        [
            ("group", A.obs),
            ("feature_type", A.var),
            ("normalized", A.layers),
            ("embedding", A.obsm),
            ("loadings", A.varm),
            ("obsp_matrix", A.obsp),
            ("varp_matrix", A.varp),
            ("var1", A.var),
        ],
    )
    def test_returns_accessor_when_source_is_unambiguous(self, mock_adata, column, expected):
        """An unambiguous source should resolve to its accessor."""
        result = _get_one_table_value_key(mock_adata, column)

        assert result == expected

    @pytest.mark.parametrize(
        ("config", "expected"),
        [  # column, var_column, layer, table_key
            pytest.param(("shared", None, None, "var"), A.var, id="table key"),
            pytest.param(("ENSG1", "gene_id", "normalized", None), A.var, id="feature layer"),
            pytest.param(("missing", None, None, None), None, id="missing optional"),
            pytest.param(("shared", None, None, None), None, id="shared ambiguous"),
            pytest.param((None, None, "normalized", None), A.layers, id="from layer only"),
            pytest.param((None, None, None, None), A.layers, id="from none only"),
            pytest.param((None, None, "embedding", None), A.obsm, id="layer to obsm"),
            pytest.param((None, None, None, A.layers), A.layers, id="layer from Acc"),
        ],
    )
    def test_get_one_table_value_key_resolves_configured_value_source(
        self, mock_adata, config, expected
    ):
        """Configured table sources resolve through the table's real accessors."""
        assert _get_one_table_value_key(mock_adata, *config, required=False) == expected

    def test_duplicate_obs_names_returns_one_accessor(self, mock_adata):
        """A duplicate obs names should resolve to one accessor."""
        names = mock_adata.obs_names
        mock_adata.obs_names = [names[1], *names[1:]]
        result = _get_one_table_value_key(mock_adata, names[1])
        assert result == A.obs
        # alternative path to validation
        result = _get_one_table_value_key(mock_adata, names[1], table_key=A.obs)
        assert result == A.obs

    @pytest.mark.parametrize(
        ("field", "error"),
        [
            ("missing", "could not be resolved to a valid location"),
            ("shared", "was resolved to multiple locations"),
        ],
    )
    def test_get_one_table_value_key_raises_when_strict_source_is_unresolved(
        self, mock_adata, field, error
    ):
        """Strict query execution reports missing and ambiguous sources."""
        with pytest.raises(KeyError, match=error):
            _get_one_table_value_key(mock_adata, column=field)

    def test_raises_errors_for_invalid_table_key(self, mock_adata):
        """Passing a non-string or non-accessor table_key should raise."""
        with pytest.raises(TypeError, match="'table_key'"):
            _get_one_table_value_key(mock_adata, column="group", table_key=123)
        #
        with pytest.raises(ValueError, match=r"'A.obs'"):
            _get_one_table_value_key(mock_adata, table_key=A.obs)


class TestGetTableValueKeys:
    """Tests for `_get_table_value_keys`."""

    @pytest.mark.parametrize(
        ("columns", "expected"),
        [
            (["normalized", "group", "feature_type"], [A.layers, A.obs, A.var]),
            (["group", "feature_type"], [A.obs, A.var]),
            (["group", "score"], [A.obs, A.obs]),
            (["embedding", "loadings"], [A.obsm, A.varm]),
            (["obsp_matrix", "varp_matrix"], [A.obsp, A.varp]),
        ],
        ids=[
            "returns in request order",
            "scalar None var_column broadcast to every requested column",
            "scalar explicit source broadcast to every requested obs field",
            "scalar explicit source broadcast to every requested var field",
            "scalar var_column broadcast across alternate feature ids",
        ],
    )
    def test_preserves_input_order_for_collection_results(self, mock_adata, columns, expected):
        """Collection resolution should return sources in request order."""
        result = _get_table_value_keys(mock_adata, columns)

        assert result == expected

    def test_preserves_optional_missing_locations_in_request_order(self, mock_adata):
        """Optional collection resolution retains missing entries positionally."""
        result = _get_table_value_keys(mock_adata, ["group", "missing"], required=False)

        assert result == [A.obs, None]

    def test_raises_when_collection_inputs_have_incompatible_lengths(self, mock_adata):
        """Non-singleton source configuration lengths must match request count."""
        with pytest.raises(ValueError, match="same length"):
            _get_table_value_keys(
                mock_adata,
                column=["group", "feature_type"],
                table_key=["obs", "var", "layers"],
            )
