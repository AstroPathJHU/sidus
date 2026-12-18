"""Test table utility functions."""

import pandas as pd
import pytest
from anndata import AnnData
from anndata.acc import A
from geopandas import GeoDataFrame
from pandas import CategoricalDtype
from shapely.geometry import Point

from sidus.logging.exceptions import SidusTypeError, TableMergeError
from sidus.shared._constants import SIDUSCONST
from sidus.utils._tables import (
    __get_spatial_keys_from_dataframe as _get_spatial_keys_from_dataframe,
)
from sidus.utils._tables import (
    _add_sampleid_to_table,
    _get_regions_in_table,
    _get_table_groups,
    _normalize_sampleid_input,
    _verify_table_key,
    concat_tables,
    get_sampleid,
    get_sidus_keys,
    is_table_dtype,
    rename_table_with_sampleid,
    update_sidus_attrs,
)


class TestTableFromSdata:
    """A table is resolved from a SpatialData by its name."""

    @pytest.mark.parametrize(
        ("table_name", "error", "match"),
        [
            (None, SidusTypeError, "a SpatialData instance"),
            ("does_not_exist", KeyError, "not found in SpatialData"),
        ],
        ids=["no-table-name", "unknown-table-name"],
    )
    def test_raises_when_table_name_missing_or_unknown(self, sdata, table_name, error, match):
        """A SpatialData without a table name, or with an unknown one, raises."""
        with pytest.raises(error, match=match):
            get_sidus_keys(sdata, table_name)


class TestNormalizeSampleidInput:
    """Tests for `_normalize_sampleid_input`."""

    @pytest.mark.parametrize(
        ("sampleid", "expected"),
        [(5, "5"), (["pt1"], "pt1"), (["pt1", "pt2"], None), (None, None)],
        ids=["int", "list-of-one", "multi-element-list", "none"],
    )
    def test_returns_str_when_single_and_none_otherwise(self, sampleid, expected):
        """A multi-element list normalizes to None; other supported inputs to a str."""
        assert _normalize_sampleid_input(sampleid) == expected

    def test_raises_when_type_is_unsupported(self):
        """A non-str/int/list/None sampleid raises TypeError."""
        with pytest.raises(TypeError, match="must be a str or int"):
            _normalize_sampleid_input(3.5)


class TestAddSampleidToTable:
    """Tests for `_add_sampleid_to_table`."""

    def test_creates_column_when_missing_and_raises_on_mismatch_unless_forced(self):
        """A missing column is created; a different sampleid raises unless `force` is set."""
        table = AnnData(obs=pd.DataFrame(index=["o1", "o2"]))

        _add_sampleid_to_table(table, sampleid="pt1", sampleid_key="sampleid")
        assert list(table.obs["sampleid"].cat.categories) == ["pt1"]
        with pytest.raises(ValueError, match="already exists"):
            _add_sampleid_to_table(table, sampleid="pt2", sampleid_key="sampleid")
        _add_sampleid_to_table(table, sampleid="pt2", sampleid_key="sampleid", force=True)
        assert list(table.obs["sampleid"].cat.categories) == ["pt2"]


class TestUpdateSidusAttrs:
    """Tests for `update_sidus_attrs`."""

    @pytest.mark.parametrize("sdata", [True, False], indirect=True, ids=["update", "create"])
    def test_writes_attrs_and_sampleid_column_when_attrs_exist_or_not(self, sdata):
        """Datatype, modality, and the default sampleid key are written with its column."""
        table = sdata["test_rna"]

        update_sidus_attrs(table, sampleid="test", datatype="rna", modality="visium")

        attrs = table.uns[SIDUSCONST.ATTRS_KEY]
        assert attrs[SIDUSCONST.DATATYPE_KEY] == "rna"
        assert attrs[SIDUSCONST.MODALITY_KEY] == "visium"
        assert attrs[SIDUSCONST.SAMPLEID_KEY] == "sampleid"
        assert "sampleid" in table.obs.columns


class TestGetSidusKeys:
    """Tests for `get_sidus_keys`."""

    def test_returns_keys_in_order_when_attrs_are_missing_or_set(self):
        """Keys read as datatype, merged, sampleid, modality; missing attrs get defaults."""
        table = AnnData(obs=pd.DataFrame(index=["o1", "o2"]))

        assert get_sidus_keys(table) == (None, "merged", None, None)
        assert SIDUSCONST.ATTRS_KEY in table.uns
        update_sidus_attrs(
            table, sampleid="pt1", datatype="protein", modality="imaging", merged_key="batch"
        )
        assert get_sidus_keys(table) == ("protein", "batch", "sampleid", "imaging")


class TestIsTableDtype:
    """Tests for `is_table_dtype` datatype-filter matching."""

    @pytest.mark.parametrize(
        ("datatype", "dtype", "strict", "expected"),
        [
            ("rna", "rna", False, True),
            ("rna", "protein", False, False),
            ("rna", None, False, True),
            (None, "rna", False, True),
            (None, "rna", True, False),
            ("rna", "rna", True, True),
        ],
        ids=["match", "mismatch", "no-filter", "no-type", "strict-no-type", "strict-match"],
    )
    def test_matches_when_equal_or_none_unless_strict(self, datatype, dtype, strict, expected):
        """None matches as a wildcard; strict fails a missing datatype for a set filter."""
        table = AnnData(obs=pd.DataFrame(index=["a", "b"]))
        update_sidus_attrs(table, datatype=datatype)
        assert is_table_dtype(table, dtype, strict=strict) is expected


class TestGetSampleid:
    """Tests for `get_sampleid`."""

    def test_returns_categories_when_key_is_set_and_none_otherwise(self):
        """No sampleid key gives None; a set key reads a plain column as categories."""
        obs = pd.DataFrame({"sampleid": ["pt1", "pt1", "pt2"]}, index=["a", "b", "c"])
        table = AnnData(obs=obs)

        assert get_sampleid(table) is None
        update_sidus_attrs(table, sampleid_key="sampleid")
        assert not isinstance(table.obs["sampleid"].dtype, CategoricalDtype)
        assert get_sampleid(table) == ["pt1", "pt2"]


class TestRenameTableWithSampleid:
    """Tests for `rename_table_with_sampleid`."""

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [({}, "pt1_rna"), ({"sample_label": True}, "sampleid_pt1_rna")],
        ids=["default", "sample-label"],
    )
    def test_moves_table_to_element_label_when_name_differs(self, sdata, kwargs, expected):
        """A table not named for its sampleid moves to its element label."""
        sdata["rna"] = sdata["test_rna"].copy()

        rename_table_with_sampleid(
            sdata, table_name="rna", datatype="rna", sampleid=["pt1"], force=True, **kwargs
        )

        assert "rna" not in sdata
        assert expected in sdata

    @pytest.mark.parametrize(
        ("table_name", "kwargs", "match"),
        [
            ("does_not_exist", {}, "not found in SpatialData"),
            ("bare", {}, "without both sampleid and datatype"),
            ("bare", {"datatype": "rna", "sampleid": ["pt1", "pt2"]}, "multi-element list"),
        ],
        ids=["unknown-table", "no-sampleid-or-datatype", "multi-element-sampleid"],
    )
    def test_raises_when_table_or_keys_unresolved(self, sdata, table_name, kwargs, match):
        """A missing table, no sampleid or datatype, or several sampleids raises."""
        sdata["bare"] = AnnData(obs=pd.DataFrame(index=["0", "1", "2"]))
        with pytest.raises(ValueError, match=match):
            rename_table_with_sampleid(sdata, table_name=table_name, **kwargs)

    def test_keeps_name_when_already_named_for_sampleid(self, sdata):
        """A table already named `<sampleid>_<datatype>` is left unrenamed."""
        rename_table_with_sampleid(
            sdata, table_name="test_rna", sampleid="test", datatype="rna"
        )
        assert "test_rna" in sdata


class TestGetTableGroups:
    """Tests for `_get_table_groups`."""

    def test_groups_tables_when_input_is_spatialdata_or_mapping(self, sdata):
        """SpatialData or a table mapping groups by keys, a plain sampleid column included."""
        table = sdata["test_rna"]
        table.obs["sampleid"] = table.obs["sampleid"].astype(str)
        both = ({"merged_rna": ["test_rna", "dummy"]}, {"rna": ["test_rna", "dummy"]})
        one = ({"merged_rna": ["test_rna"]}, {"rna": ["test_rna"]}, {"rna": ["test"]})

        assert _get_table_groups(sdata) == (*both, {"rna": ["test", "dummy"]})
        assert _get_table_groups({"test_rna": table}) == one
        with pytest.raises(TypeError, match="SpatialData instance or a mapping"):
            _get_table_groups([1, 2, 3])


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


class TestVerifyTableKey:
    """Tests for `_verify_table_key`."""

    @pytest.mark.parametrize(
        ("column_key", "table_key", "expected"),
        [
            ("group", None, A.obs),
            ("var1", None, A.var),
            ("shared", "var", A.var),
            ("shared", None, None),
            (None, None, A.layers),
            (None, "A.layers", A.layers),
        ],
        ids=["obs-column", "var-index", "table-key", "ambiguous", "no-key", "accessor-str"],
    )
    def test_resolves_location_when_unambiguous(self, adata, column_key, table_key, expected):
        """A key resolves to its one location; an optional ambiguous key resolves to None."""
        assert _verify_table_key(adata, column_key, table_key, required=False) == expected

    def test_axis_resolves_when_key_names_its_index(self, adata):
        """A named obs index resolves to its axis by name; an unnamed one is not found."""
        assert _verify_table_key(adata, "axis_id", required=False) is None
        adata.obs.index.name = "axis_id"
        assert _verify_table_key(adata, "axis_id") == A.obs
        assert _verify_table_key(adata, "axis_id", table_key="obs") == A.obs

    @pytest.mark.parametrize("table_key", [None, "obsm"], ids=["bare", "explicit-obsm"])
    def test_colon_path_resolves_to_obsm_when_prefix_is_stored(self, adata_awkward, table_key):
        """A ragged path resolves to ``obsm`` whether or not the store is named."""
        assert _verify_table_key(adata_awkward, "awk:a", table_key) == A.obsm
        with pytest.raises(KeyError, match="could not be resolved"):
            _verify_table_key(adata_awkward, "missing:a", table_key)

    def test_resolves_once_when_obs_names_repeat(self, adata):
        """An obs name on a non-unique index resolves to ``obs``, bare or by accessor."""
        names = adata.obs_names
        adata.obs_names = [names[1], *names[1:]]
        assert _verify_table_key(adata, names[1]) == A.obs
        assert _verify_table_key(adata, names[1], table_key=A.obs) == A.obs

    def test_names_each_location_once_when_ambiguous_key_names_index(self, adata):
        """A key that is a column on both axes and the obs index name reports two locations."""
        adata.obs.index.name = "shared"
        with pytest.raises(KeyError, match="multiple locations") as info:
            _verify_table_key(adata, "shared")
        message = str(info.value)
        assert message.count("A.obs") == 1
        assert message.count("A.var") == 1

    @pytest.mark.parametrize(
        ("store", "key", "col_at", "idx_at"),
        [("obs", "var1", A.obs, A.var), ("var", "obs1", A.var, A.obs)],
        ids=["obs-column-var-value", "var-column-obs-value"],
    )
    def test_refuses_cross_axis_key_when_unnamed(self, adata, store, key, col_at, idx_at):
        """A column on one axis and index value on the other resolves only when named."""
        getattr(adata, store)[key] = 1
        with pytest.raises(KeyError, match="multiple locations"):
            _verify_table_key(adata, key)
        assert _verify_table_key(adata, key, table_key=store) == col_at
        assert _verify_table_key(adata, key, table_key=idx_at) == idx_at

    def test_raises_when_table_key_type_is_invalid(self, adata):
        """A table_key that is neither a string nor an accessor raises."""
        with pytest.raises(SidusTypeError, match="'table_key'"):
            _verify_table_key(adata, column_key="group", table_key=123)

    def test_index_engines_stay_unbuilt_when_column_key_resolves(self, adata):
        """Resolving a column key leaves the obs and var index engines unbuilt.

        A membership test is the control: it builds the engine the assertions look for.
        """
        obs_index, var_index = adata.obs.index, adata.var.index
        assert _verify_table_key(adata, "group") == A.obs
        assert "_engine" not in obs_index._cache  # pylint: disable=protected-access
        assert "_engine" not in var_index._cache  # pylint: disable=protected-access
        assert "obs1" in obs_index
        assert "_engine" in obs_index._cache  # pylint: disable=protected-access


class TestConcatTables:
    """Tests for `concat_tables`."""

    @pytest.mark.parametrize("offset", [100, 0], ids=["values-differ", "values-agree"])
    def test_joins_kept_vars_when_values_differ_or_agree(self, sdata, offset):
        """Kept var columns join suffixed by table; inplace stores the merge by merged key."""
        sdata["pt14_rna"] = sdata["test_rna"].copy()
        sdata["pt14_rna"].obs["sampleid"] = "pt14"
        sdata["pt14_rna"].var["var_col"] += offset
        update_sidus_attrs(sdata, table_name="pt14_rna", sampleid=["pt14"])
        kwargs = {"vars_to_keep": ["var_col"], "index_unique": "-", "inplace": False}

        merged = concat_tables(sdata, sampleids=["test", "pt14"], **kwargs)

        assert list(merged.var["var_col"]) == list(sdata["test_rna"].var["var_col"])
        assert list(merged.var["var_col_pt14_rna"]) == list(sdata["pt14_rna"].var["var_col"])
        assert merged.obs_names.is_unique
        assert "merged_rna" not in sdata.tables
        concat_tables(sdata, datatype="rna", index_unique="-")
        assert "merged_rna" in sdata.tables

    def test_refuses_merge_when_obs_names_repeat(self, sdata):
        """Tables sharing observation names do not merge without ``index_unique``."""
        sdata["pt14_rna"] = sdata["test_rna"].copy()
        sdata["pt14_rna"].obs["sampleid"] = "pt14"
        update_sidus_attrs(sdata, table_name="pt14_rna", sampleid=["pt14"])

        with pytest.raises(TableMergeError, match="index_unique"):
            concat_tables(sdata, sampleids=["test", "pt14"])
        assert "merged_rna" not in sdata.tables
