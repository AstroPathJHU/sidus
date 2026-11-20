"""Test table utility functions."""

import awkward as ak
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from anndata.acc import A
from geopandas import GeoDataFrame
from pandas import CategoricalDtype
from shapely.geometry import Point
from spatialdata import SpatialData

from sidus.shared._constants import SIDUSCONST
from sidus.shared._constants.pkgconst import MODALITYCONST
from sidus.testing import AnnDataConfig, SpatialDataConfig, create_sdata
from sidus.tools import col
from sidus.utils._tables import (
    __get_spatial_keys_from_dataframe as _get_spatial_keys_from_dataframe,
)
from sidus.utils._tables import (
    _add_sampleid_to_table,
    _awkward_mask_like,
    _check_awkward_compatibility,
    _get_awkward_field_from_iter,
    _get_regions_in_table,
    _get_table_groups,
    _normalize_sampleid_input,
    _validate_awkward_field,
    _verify_table_key,
    concat_tables,
    fill_mask,
    fill_missing,
    get_sampleid,
    get_sidus_keys,
    is_missing,
    is_table_dtype,
    rename_table_with_sampleid,
    update_sidus_attrs,
)


class TestTableFromSData:
    """Tests for `_table_from_sdata` (exercised through public entry points)."""


class TestNormalizeSampleidInput:
    """Tests for `_normalize_sampleid_input`."""

    @pytest.mark.parametrize(
        ("sampleid", "expected"),
        [
            pytest.param(5, "5", id="int"),
            pytest.param("pt1", "pt1", id="str"),
            pytest.param(["pt1"], "pt1", id="list-of-one"),
            pytest.param(["pt1", "pt2"], None, id="multi-element-list"),
            pytest.param(None, None, id="none"),
        ],
    )
    def test_normalize_sampleid_input_returns_expected(self, sampleid, expected):
        """A multi-element list normalizes to None; other supported inputs to a str."""
        assert _normalize_sampleid_input(sampleid) == expected

    def test_normalize_sampleid_input_raises_for_invalid_type(self):
        """A non-str/int/list/None sampleid raises TypeError."""
        with pytest.raises(TypeError, match="must be a str or int"):
            _normalize_sampleid_input(3.5)


class TestAddSampleidToTable:
    """Tests for `_add_sampleid_to_table`."""

    def test_creates_new_sampleid_column(self):
        """A missing sampleid column is created as a single-category column."""
        table = AnnData(obs=pd.DataFrame(index=["o1", "o2"]))
        _add_sampleid_to_table(table, sampleid="pt1", sampleid_key="sampleid")
        assert list(table.obs["sampleid"].cat.categories) == ["pt1"]

    def test_raises_when_existing_column_has_different_sampleid(self):
        """An existing sampleid column with a different value raises without `force`."""
        table = AnnData(
            obs=pd.DataFrame({"sampleid": pd.Categorical(["pt1", "pt1"])}, index=["o1", "o2"])
        )
        with pytest.raises(ValueError, match="already exists"):
            _add_sampleid_to_table(table, sampleid="pt2", sampleid_key="sampleid")

    def test_force_overwrites_existing_sampleid_column(self):
        """`force=True` overwrites an existing sampleid column with a different value."""
        table = AnnData(
            obs=pd.DataFrame({"sampleid": pd.Categorical(["pt1", "pt1"])}, index=["o1", "o2"])
        )
        _add_sampleid_to_table(table, sampleid="pt2", sampleid_key="sampleid", force=True)
        assert list(table.obs["sampleid"].cat.categories) == ["pt2"]

    def test_sampleid_key_none_is_a_noop(self):
        """A None `sampleid_key` leaves the table's obs untouched."""
        table = AnnData(obs=pd.DataFrame(index=["o1"]))
        _add_sampleid_to_table(table, sampleid="pt1", sampleid_key=None)
        assert "sampleid" not in table.obs.columns


class TestSidusAttrsTools:
    """date_sidus_attrs`."""

    def test_update_sidus_attrs_raises_for_spatialdata_without_table_name(self):
        """Passing a SpatialData without a table_name should raise."""
        sdata = SpatialData()
        with pytest.raises(TypeError, match="a SpatialData instance"):
            update_sidus_attrs(sdata)

    @pytest.mark.parametrize(
        ("sampleid", "with_attrs"),
        [
            pytest.param("test", True, id="default"),
            pytest.param("test", False, id="no_attrs"),
            pytest.param("custom", True, id="custom_sampleid"),
        ],
    )
    def test_update_sidus_attrs_anndata(self, sampleid, with_attrs):
        """Calling with an AnnData should set sidus attrs and add sampleid."""
        sdata = create_sdata(
            SpatialDataConfig(
                sampleid=sampleid, table_config=AnnDataConfig(with_attrs=with_attrs)
            )
        )
        #
        table = sdata[f"{sampleid}_rna"]
        update_sidus_attrs(table, sampleid=sampleid, datatype="rna", modality="visium")

        # returns the same AnnData and sets attrs
        assert SIDUSCONST.ATTRS_KEY in table.uns
        attrs = table.uns[SIDUSCONST.ATTRS_KEY]
        assert attrs[SIDUSCONST.DATATYPE_KEY] == "rna"
        assert attrs[SIDUSCONST.MODALITY_KEY] == "visium"
        rename_table_with_sampleid(sdata, table_name=f"{sampleid}_rna", sampleid=sampleid)
        # sampleid column should be present in obs
        # (may be filled with None/table_name)
        sample_col = attrs[SIDUSCONST.SAMPLEID_KEY]
        assert sample_col == SIDUSCONST.SAMPLE_LABEL
        assert sample_col in table.obs.columns
        assert isinstance(table.obs[sample_col].dtype, CategoricalDtype)
        assert list(table.obs[sample_col].cat.categories) == [sampleid]

    def test_update_sidus_attrs_new_key(self, sdata):
        """If table_name differs from sampleid label, the table is renamed."""
        # create a table under a generic key so rename logic is exercised
        sdata["rna"] = sdata["test_rna"].copy()
        assert "rna" in sdata

        # call update to rename "rna" -> "pt16_rna"
        rename_table_with_sampleid(
            sdata, table_name="rna", datatype="rna", sampleid=["pt1"], force=True
        )
        assert "rna" not in sdata
        assert "pt1_rna" in sdata

        returned_table = sdata["pt1_rna"]
        attrs = returned_table.uns[SIDUSCONST.ATTRS_KEY]
        sample_col = attrs[SIDUSCONST.SAMPLEID_KEY]
        assert sample_col in returned_table.obs.columns
        assert isinstance(returned_table.obs[sample_col].dtype, CategoricalDtype)
        assert set(returned_table.obs[sample_col].astype(str).unique()) == {"pt1"}

    def test_get_sidus_keys_initializes_missing_attrs(self):
        """When attrs are missing, get_sidus_keys should initialize them."""
        df = pd.DataFrame({"cell_id": range(10)})
        df.index = df.index.astype(str)
        table = AnnData(obs=df)

        datatype_key, merged_key, sampleid_key, modality_key = get_sidus_keys(table)
        assert SIDUSCONST.ATTRS_KEY in table.uns
        assert datatype_key is None
        assert modality_key is None
        assert merged_key == SIDUSCONST.MERGED_KEY_ID
        assert sampleid_key is None

    def test_get_sidus_keys_return_order(self):
        """Verify get_sidus_keys returns tuple in correct order."""
        df = pd.DataFrame({"cell_id": range(10)})
        df.index = df.index.astype(str)
        table = AnnData(obs=df)
        update_sidus_attrs(
            table,
            sampleid=["pt1"],
            datatype="protein",
            modality="imaging",
            merged_key="batch_A",
        )

        result = get_sidus_keys(table)
        assert result[0] == "protein"  # datatype_key
        assert result[1] == "batch_A"  # merged_key
        assert result[2] == "sampleid"  # sampleid_key
        assert result[3] == "imaging"  # modality_key

    def test_returns_none_when_no_sampleid_key(self):
        """A table without a sampleid_key attr returns None."""
        df = pd.DataFrame({"cell_id": range(3)})
        df.index = df.index.astype(str)
        table = AnnData(obs=df)
        assert get_sampleid(table) is None

    def test_converts_a_plain_string_sampleid_column(self):
        """A non-categorical sampleid column is converted before reading categories."""
        df = pd.DataFrame({"sampleid": ["pt1", "pt1", "pt2"]})
        df.index = df.index.astype(str)
        table = AnnData(obs=df)
        update_sidus_attrs(table, sampleid_key="sampleid")
        assert not isinstance(table.obs["sampleid"].dtype, CategoricalDtype)

        result = get_sampleid(table)
        assert set(result) == {"pt1", "pt2"}

    def test_raises_when_table_name_missing(self, sdata):
        """A `table_name` absent from the SpatialData raises ValueError."""
        with pytest.raises(ValueError, match="not found in SpatialData"):
            rename_table_with_sampleid(sdata, table_name="does_not_exist")

    def test_raises_when_sampleid_and_datatype_are_both_missing(self, sdata):
        """A table without resolvable sampleid or datatype raises ValueError."""
        df = pd.DataFrame({"cell_id": range(3)})
        df.index = df.index.astype(str)
        sdata["bare"] = AnnData(obs=df)
        with pytest.raises(ValueError, match="without both sampleid and datatype"):
            rename_table_with_sampleid(sdata, table_name="bare")

    def test_raises_specific_message_for_multi_element_sampleid_list(self, sdata):
        """A multi-element sampleid list is ambiguous and names that in the error."""
        df = pd.DataFrame({"cell_id": range(3)})
        df.index = df.index.astype(str)
        sdata["bare"] = AnnData(obs=df)
        with pytest.raises(ValueError, match="multi-element list"):
            rename_table_with_sampleid(
                sdata, table_name="bare", datatype="rna", sampleid=["pt1", "pt2"]
            )

    def test_is_a_noop_when_table_already_named_for_its_sampleid(self, sdata):
        """A table already named `<sampleid>_<datatype>` is left unrenamed."""
        rename_table_with_sampleid(
            sdata, table_name="test_rna", sampleid="test", datatype="rna"
        )
        assert "test_rna" in sdata

    def test_string_sampleid_column_is_converted_to_category(self, sdata):
        """A non-categorical sampleid column on a table does not raise."""
        sampleid_key = get_sidus_keys(sdata, "test_rna")[2]
        sdata["test_rna"].obs[sampleid_key] = sdata["test_rna"].obs[sampleid_key].astype(str)
        assert not isinstance(sdata["test_rna"].obs[sampleid_key].dtype, CategoricalDtype)

        _, table_datatypes, datatype_samples = _get_table_groups(sdata)
        assert "test_rna" in table_datatypes["rna"]
        assert "test" in datatype_samples["rna"]

    def test_accepts_a_mapping_of_tables(self, sdata):
        """A plain Mapping[str, AnnData] input is accepted, not only SpatialData."""
        tables = {"test_rna": sdata["test_rna"]}
        table_groups, table_datatypes, datatype_samples = _get_table_groups(tables)
        assert "test_rna" in table_datatypes["rna"]
        assert table_groups[MODALITYCONST.RNA_MERGED_KEY] == ["test_rna"]
        assert datatype_samples["rna"] == ["test"]

    def test_raises_for_invalid_input(self):
        """A non-SpatialData, non-Mapping input raises TypeError."""
        with pytest.raises(TypeError, match="SpatialData instance or a mapping"):
            _get_table_groups([1, 2, 3])

    def test_raises_key_error_naming_missing_table_and_available_tables(self, sdata):
        """A missing `table_name` on a SpatialData names the table and what is available."""
        with pytest.raises(KeyError) as exc_info:
            get_sidus_keys(sdata, table_name="does_not_exist")
        message = str(exc_info.value)
        assert "does_not_exist" in message
        assert "test_rna" in message

    def test_type_error_message_is_generic_across_entry_points(self):
        """The type error text does not hardcode a single caller's function name."""
        with pytest.raises(TypeError) as exc_info:
            get_sidus_keys(SpatialData())
        assert "update_sidus_attrs" not in str(exc_info.value)


class TestIsTableDtype:
    """Tests for `is_table_dtype` datatype-filter matching."""

    @pytest.mark.parametrize(
        ("datatype", "dtype", "strict", "expected"),
        [
            ("rna", "rna", False, True),
            ("rna", "protein", False, False),
            ("rna", None, False, True),
            (None, "rna", False, True),
            ("rna", "rna", True, True),
            ("rna", "protein", True, False),
            (None, "rna", True, False),
            (None, None, True, True),
        ],
    )
    def test_matches_table_datatype_against_dtype_filter(
        self, datatype, dtype, strict, expected
    ):
        """None matches as a wildcard; strict fails a missing datatype for a set filter."""
        table = AnnData(obs=pd.DataFrame(index=["a", "b"]))
        update_sidus_attrs(table, datatype=datatype)
        assert is_table_dtype(table, dtype, strict=strict) is expected


class TestGetSpatialKeysFromDataframe:
    """Tests for `__get_spatial_keys_from_dataframe`."""

    def test_categorical_ptype_is_not_re_cast(self):
        """A `ptype` column that is already categorical is left untouched."""
        data = pd.DataFrame(
            {
                "sampleid": ["s1", "s1"],
                "region": ["r1", "r1"],
                "ptype": pd.Categorical(["tumor", "immune"]),
            }
        )
        result, *_ = _get_spatial_keys_from_dataframe(data)
        assert list(result["ptype"]) == ["tumor", "immune"]

    def test_integer_ptype_becomes_category(self):
        """An integer `ptype` column is cast to category."""
        data = pd.DataFrame(
            {
                "sampleid": ["s1", "s1"],
                "region": ["r1", "r1"],
                "ptype": [1, 2],
            }
        )
        result, *_ = _get_spatial_keys_from_dataframe(data)
        assert isinstance(result["ptype"].dtype, CategoricalDtype)
        assert list(result["ptype"]) == [1, 2]

    def test_filters_by_index_when_instance_key_matches_index_name(self):
        """When `instance_key` names the GeoDataFrame's index, filter by index."""
        table = AnnData(
            obs=pd.DataFrame({"cell_id": ["a", "b", "c"]}, index=["o1", "o2", "o3"])
        )
        ganno = GeoDataFrame(
            {"geometry": [Point(0, 0), Point(1, 1), Point(2, 2)]},
            index=pd.Index(["a", "b", "x"], name="cell_id"),
        )
        result = _get_regions_in_table(table, ganno, instance_key="cell_id")
        assert list(result.index) == ["a", "b"]

    def test_filters_by_column_and_resolves_instance_key_from_table(self, adata):
        """With no `instance_key`, it is resolved from the table and used as a column."""
        cell_ids = list(adata.obs["cell_id"])
        ganno = GeoDataFrame(
            {
                "cell_id": [*cell_ids[:2], "not_in_table"],
                "geometry": [Point(0, 0), Point(1, 1), Point(2, 2)],
            }
        )
        result = _get_regions_in_table(adata, ganno)
        assert set(result["cell_id"]) == set(cell_ids[:2])


class TestGetOneTableValueKey:
    """Tests for `_verify_table_key`."""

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
    def test_returns_accessor_when_source_is_unambiguous(self, adata, column, expected):
        """An unambiguous source should resolve to its accessor."""
        result = _verify_table_key(adata, column)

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
            pytest.param((None, None, None, str(A.layers)), A.layers, id="layer from Acc"),
        ],
    )
    def test_verify_table_key_resolves_configured_value_source(self, adata, config, expected):
        """Configured table sources resolve through the table's real accessors."""
        column = col(*config)
        assert (
            _verify_table_key(adata, column.column_key, column.table_key, required=False)
            == expected
        )

    @pytest.mark.parametrize(
        ("axis", "expected"), [("obs", A.obs), ("var", A.var)], ids=["obs-index", "var-index"]
    )
    def test_the_axis_resolves_when_the_key_names_its_index(self, adata, axis, expected):
        """A named obs or var index resolves to its axis by name; an unnamed one is not found."""
        assert _verify_table_key(adata, "axis_id", required=False) is None
        getattr(adata, axis).index.name = "axis_id"
        assert _verify_table_key(adata, "axis_id") == expected
        assert _verify_table_key(adata, "axis_id", table_key=axis) == expected

    @pytest.mark.parametrize("table_key", [None, "obsm"], ids=["bare", "explicit-obsm"])
    def test_a_colon_path_resolves_to_obsm_by_its_prefix(self, adata_awkward, table_key):
        """A ragged path resolves to ``obsm`` whether or not the store is named."""
        assert _verify_table_key(adata_awkward, "awk:a", table_key) == A.obsm
        with pytest.raises(KeyError, match="could not be resolved"):
            _verify_table_key(adata_awkward, "missing:a", table_key)

    def test_duplicate_obs_names_returns_one_accessor(self, adata):
        """A duplicate obs names should resolve to one accessor."""
        names = adata.obs_names
        adata.obs_names = [names[1], *names[1:]]
        result = _verify_table_key(adata, names[1])
        assert result == A.obs
        # alternative path to validation
        result = _verify_table_key(adata, names[1], table_key=A.obs)
        assert result == A.obs

    @pytest.mark.parametrize(
        ("field", "error"),
        [
            ("missing", "could not be resolved to a valid location"),
            ("shared", "was resolved to multiple locations"),
        ],
    )
    def test_get_one_table_value_key_raises_when_strict_source_is_unresolved(
        self, adata, field, error
    ):
        """Strict query execution reports missing and ambiguous sources."""
        with pytest.raises(KeyError, match=error):
            _verify_table_key(adata, column_key=field)

    def test_each_location_is_named_once_when_the_ambiguous_key_also_names_an_index(
        self, adata
    ):
        """A key that is a column on both axes and the obs index name reports two locations."""
        adata.obs.index.name = "shared"
        with pytest.raises(KeyError, match="multiple locations") as info:
            _verify_table_key(adata, "shared")
        message = str(info.value)
        assert message.count("A.obs") == 1
        assert message.count("A.var") == 1

    def test_raises_errors_for_invalid_table_key(self, adata):
        """Passing a non-string or non-accessor table_key should raise."""
        with pytest.raises(TypeError, match="'table_key'"):
            _verify_table_key(adata, column_key="group", table_key=123)


class TestConcatTables:
    """Tests for `concat_tables`."""

    def test_concat_samples(self, sdata):
        """Test concat_tables method works."""
        sdata["pt14_rna"] = sdata["test_rna"].copy()
        sdata["pt14_rna"].obs["sampleid"] = "pt14"
        update_sidus_attrs(sdata, table_name="pt14_rna", sampleid=["pt14"])
        concat_tables(sdata, datatype="rna")
        assert len(sdata.tables) == 4

    def test_vars_to_keep_joins_columns_and_suffixes_collisions(self, sdata):
        """`vars_to_keep` columns are joined onto merged `var`, suffixed on collision."""
        sdata["pt14_rna"] = sdata["test_rna"].copy()
        sdata["pt14_rna"].obs["sampleid"] = "pt14"
        # give pt14 distinct var_col values so anndata's own "unique" var merge drops the
        # column, exercising the vars_to_keep join adding it back rather than a no-op.
        sdata["pt14_rna"].var["var_col"] = sdata["pt14_rna"].var["var_col"] + 100
        update_sidus_attrs(sdata, table_name="pt14_rna", sampleid=["pt14"])

        merged = concat_tables(
            sdata,
            sampleids=["test", "pt14"],
            vars_to_keep=["var_col"],
            inplace=False,
        )

        assert isinstance(merged, AnnData)
        assert list(merged.var["var_col"]) == list(sdata["test_rna"].var["var_col"])
        assert list(merged.var["var_col_pt14_rna"]) == list(sdata["pt14_rna"].var["var_col"])
        assert "merged" not in sdata.tables

    def test_vars_to_keep_handles_column_already_kept_by_concats_own_merge(self, sdata):
        """A `vars_to_keep` column with identical values across tables does not collide.

        anndata's own `merge="unique"` var-merge already keeps a column when every
        table agrees on its values, so the join must drop that copy rather than
        raise "columns overlap but no suffix specified".
        """
        sdata["pt14_rna"] = sdata["test_rna"].copy()
        sdata["pt14_rna"].obs["sampleid"] = "pt14"
        update_sidus_attrs(sdata, table_name="pt14_rna", sampleid=["pt14"])

        merged = concat_tables(
            sdata,
            sampleids=["test", "pt14"],
            vars_to_keep=["var_col"],
            inplace=False,
        )

        assert isinstance(merged, AnnData)
        assert list(merged.var["var_col"]) == list(sdata["test_rna"].var["var_col"])
        assert list(merged.var["var_col_pt14_rna"]) == list(sdata["pt14_rna"].var["var_col"])


class TestAwkwardUtilities:
    """Tests for the awkward utilities defined in the module.

    Includes tests for `_awkward_mask_like`, `_get_awkward_field_from_iter`,
    and `_check_awkward_compatibility`
    """

    @pytest.mark.parametrize(
        ("include", "expected"),
        [
            pytest.param(True, [[True, True], [True]], id="whole-array-include"),
            pytest.param(False, [[False, False], [False]], id="whole-array-exclude"),
        ],
    )
    def test_mask_without_field_matches_ragged_shape(self, include, expected):
        """Without a `field`, the mask matches the ragged shape of the whole array."""
        array = ak.Array([[1, 2], [3]])
        result = _awkward_mask_like(array, include=include)
        # pylint: disable=no-member
        assert result.to_list() == expected

    @pytest.mark.parametrize(
        ("include", "expected"),
        [
            pytest.param(True, [[True], [True, True]], id="field-include"),
            pytest.param(False, [[False], [False, False]], id="field-exclude"),
        ],
    )
    def test_mask_with_field_matches_field_ragged_shape(self, include, expected):
        """With a `field`, the mask matches the ragged shape of that field only."""
        array = ak.Array([[{"a": 1}], [{"a": 2}, {"a": 3}]])
        result = _awkward_mask_like(array, field="a", include=include)
        # pylint: disable=no-member
        assert result.to_list() == expected

    @pytest.mark.parametrize(
        ("field", "expected"),
        [
            ("awk:a", ([[None], [None, None], [4, 5, None], []])),
            (["awk", "b"], ([[None], [2, None], [None, None, 3], []])),
        ],
    )
    def test_get_awkward_field_from_iter_validates_table(self, adata_awkward, field, expected):
        """Getting a valid field from an awkward array should succeed."""
        result = _get_awkward_field_from_iter(field, table=adata_awkward)
        assert isinstance(result, ak.Array)
        assert result.to_list() == expected

    @pytest.mark.parametrize(
        ("field", "expected"),
        [
            ("a", ([[None], [None, None], [4, 5, None], []])),
            (["b"], ([[None], [2, None], [None, None, 3], []])),
        ],
    )
    def test_get_awkward_field_from_iter_validates_array(
        self, adata_awkward: AnnData, field, expected
    ):
        """Getting a valid field from an awkward array should succeed."""
        result = _get_awkward_field_from_iter(field, array=adata_awkward.obsm["awk"])
        assert isinstance(result, ak.Array)
        assert result.to_list() == expected

    def test_get_awkward_field_from_iter_single_field(self, adata_awkward):
        """Getting a single field from an awkward array should succeed."""
        result = _get_awkward_field_from_iter("awk", table=adata_awkward)
        assert isinstance(result, ak.Array)
        assert result.to_list() == adata_awkward.obsm["awk"].to_list()
        #
        result = _get_awkward_field_from_iter("a", array=adata_awkward.obsm["awk"])
        assert isinstance(result, ak.Array)
        assert result.to_list() == [[None], [None, None], [4, 5, None], []]

    def test_get_awkward_field_from_iter_raises_for_invalid_inputs(self, adata_awkward):
        """Getting an invalid field from an awkward array should raise."""
        # not array or table
        with pytest.raises(ValueError, match="provide either a table or an array"):
            _get_awkward_field_from_iter("missing")
        # both table and array provided
        with pytest.raises(ValueError, match="provide either a table or an array"):
            _get_awkward_field_from_iter(
                "awk:a", table=adata_awkward, array=adata_awkward.obsm["awk"]
            )
        # invalid entry point for table
        with pytest.raises(KeyError, match="Field was not found"):
            _get_awkward_field_from_iter("missing", table=adata_awkward)
        # field not in array
        with pytest.raises(KeyError, match="Invalid Awkward field"):
            _get_awkward_field_from_iter("missing", array=adata_awkward.obsm["awk"])

        # sub field not found
        with pytest.raises(KeyError, match="Invalid Awkward field"):
            _get_awkward_field_from_iter("awk:missing", table=adata_awkward)

    def test_validate_awkward_field_raises_for_invalid_field(self, adata_awkward):
        """Validating a field absent from the Awkward array raises KeyError directly."""
        with pytest.raises(KeyError, match="Invalid Awkward field"):
            _validate_awkward_field(adata_awkward.obsm["awk"], "missing")

    def test_equal_offsets_returns_true(self):
        """Two ragged arrays with identical row lengths are compatible."""
        left = ak.Array([[1, 2], [3], []])
        right = ak.Array([[4, 5], [6], []])
        assert _check_awkward_compatibility([left, right]) is True

    def test_different_counts_returns_false(self):
        """Two ragged arrays with different row lengths are incompatible."""
        left = ak.Array([[1, 2], [3], []])
        right = ak.Array([[4], [6, 7], []])
        assert _check_awkward_compatibility([left, right]) is False

    def test_layout_fast_path_is_used_for_matching_list_offset_arrays(self, mocker):
        """Equal-offset ListOffsetArray inputs skip the slower `ak.num` comparison."""
        spy = mocker.spy(ak, "num")
        left = ak.Array([[1, 2], [3], []])
        right = ak.Array([[4, 5], [6], []])

        assert _check_awkward_compatibility([left, right]) is True
        spy.assert_not_called()


class TestMissingValues:
    """A dense read marks a missing entry with a mask, a ragged read with ``None``."""

    def test_a_stored_nan_is_reported_missing_and_kept_when_missing_entries_are_filled(self):
        """``is_missing`` reports a stored ``NaN``; ``fill_missing`` fills only the others."""
        dense = np.ma.masked_array([1.0, 2.0, np.nan], mask=[False, True, False])
        np.testing.assert_array_equal(is_missing(dense), [False, True, True])
        np.testing.assert_array_equal(fill_missing(dense, 0.0), [1.0, 0.0, np.nan])
        #
        ragged = ak.Array([[1.0, None, np.nan], []])
        assert ak.to_list(is_missing(ragged)) == [[False, True, True], []]
        filled = fill_missing(ragged, 0.0)
        assert ak.to_list(ak.num(filled)) == [3, 0]
        np.testing.assert_array_equal(ak.to_numpy(ak.flatten(filled)), [1.0, 0.0, np.nan])

    def test_each_missing_entry_selects_nothing_when_a_mask_is_filled(self):
        """A masked entry or ``None`` element fills ``False``; a dense mask comes back plain."""
        plain = fill_mask(np.array([True, False]))
        masked = fill_mask(np.ma.masked_array([True, True], mask=[False, True]))
        ragged = fill_mask(ak.Array([[True, None], [None]]))
        assert (type(plain), type(masked)) == (np.ndarray, np.ndarray)
        assert masked.dtype == bool
        np.testing.assert_array_equal(plain, [True, False])
        np.testing.assert_array_equal(masked, [True, False])
        assert ak.to_list(ragged) == [[True, False], [False]]
