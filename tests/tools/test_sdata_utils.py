"""tests for sdata_utils._utils."""

import pandas as pd
import pytest
from anndata import AnnData
from pandas import CategoricalDtype
from spatialdata import SpatialData

from sidus.shared._constants import SIDUSCONST
from sidus.shared.utils.sdata_utils import (
    concat_tables,
    get_sidus_keys,
    lookup_element,
    update_sidus_attrs,
)
from tests._helpers_tests import _dummy_sdata


class TestUpdateSidusAttrs:
    """Tests for `update_sidus_attrs`."""

    def test_update_sidus_attrs_raises_for_spatialdata_without_table_key(self):
        """Passing a SpatialData without a table_key should raise."""
        sdata = SpatialData()
        with pytest.raises(
            ValueError, match=r"input must be a SpatialData instance"
        ):
            update_sidus_attrs(sdata)

    @pytest.mark.parametrize("with_attrs", [True, False])
    def test_update_sidus_attrs_anndata(self, with_attrs):
        """Calling with an AnnData should set sidus attrs and add sampleid."""
        sdata = _dummy_sdata(with_attrs=with_attrs)
        table = sdata["test_rna"]
        updated = update_sidus_attrs(
            table, datatype_key="rna", modality_key="visium"
        )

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
        sample_vals = {"test"} if with_attrs else {"unknown"}
        assert set(table.obs[sample_col].astype(str).unique()) == sample_vals

    def test_update_sidus_attrs_new_key(self):
        """If table_key differs from sampleid label, the table is renamed."""
        sdata = _dummy_sdata()
        # create a table under a generic key so rename logic is exercised
        sdata["rna"] = sdata["test_rna"].copy()
        assert "rna" in sdata

        # call update to rename "rna" -> "pt16_rna"
        sdata = update_sidus_attrs(
            sdata, table_key="rna", datatype_key="rna", sampleid=["pt1"]
        )
        assert "rna" not in sdata
        assert "pt1_rna" in sdata

        returned_table = sdata["pt1_rna"]
        attrs = returned_table.uns[SIDUSCONST.ATTRS_KEY]
        sample_col = attrs[SIDUSCONST.SAMPLEID_KEY]
        assert sample_col in returned_table.obs.columns
        assert isinstance(
            returned_table.obs[sample_col].dtype, CategoricalDtype
        )
        assert set(returned_table.obs[sample_col].astype(str).unique()) == {
            "pt1"
        }


class TestGetSidusKeys:
    """Tests for `get_sidus_keys`."""

    def test_get_sidus_keys_raises_for_non_anndata(self):
        """Passing a non-AnnData object should raise ValueError."""
        with pytest.raises(
            ValueError, match=r"input must be a AnnData instance to get keys"
        ):
            get_sidus_keys("not_anndata")

        with pytest.raises(
            ValueError, match=r"input must be a AnnData instance to get keys"
        ):
            get_sidus_keys({"dict": "object"})

    def test_get_sidus_keys_initializes_missing_attrs(self):
        """When attrs are missing, get_sidus_keys should initialize them."""
        df = pd.DataFrame({"cell_id": range(10)})
        df.index = df.index.astype(str)
        table = AnnData(obs=df)

        datatype_key, merged_key, sampleid_key, modality_key = get_sidus_keys(
            table
        )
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
            table,
            datatype_key="protein",
            modality_key="imaging",
            merged_key="batch_A",
        )

        result = get_sidus_keys(table)
        assert result[0] == "protein"  # datatype_key
        assert result[1] == "batch_A"  # merged_key
        assert isinstance(result[2], str)  # sampleid_key
        assert result[3] == "imaging"  # modality_key


class TestLookupElement:
    """Tests for `lookup_element`."""

    @pytest.mark.parametrize("label", [None, "spots", "nonexistent"])
    @pytest.mark.parametrize(
        ("sampleid", "expected", "add_element"),
        [
            ("test", ["test_shapes"], False),
            ("nonexistent", [], False),
            (1, ["1_shapes"], True),
            ("tests", ["test_shapes"], True),
        ],
    )
    def test_with_sampleid(self, sampleid, label, expected, add_element):
        """Sampleid takes precedence over label."""
        sdata = _dummy_sdata()
        if add_element:
            sdata[f"{sampleid}_shapes"] = sdata["test_shapes"].copy()

        # when sampleid is a substring of an existing sampleid
        if sampleid == "tests":
            sampleid = "test"

        elements = lookup_element(sdata.shapes, label, sampleid)
        assert elements == expected

    @pytest.mark.parametrize(
        ("label", "expected"),
        [
            ("shapes", ["test_shapes", "test2_shapes"]),
            ("shape", []),
            ("test_shape", []),
            ("test_shapes", ["test_shapes"]),
        ],
    )
    def test_with_label(self, label, expected):
        """Lookup by label when sampleid is None."""
        sdata = _dummy_sdata()
        if len(expected) == 2:
            sdata["test2_shapes"] = sdata["test_shapes"].copy()
        elements = lookup_element(sdata.shapes, label)
        assert elements == expected

    def test_exclusive_label(self):
        """When exclusive_label is True, lookup returns only exact matches."""
        sdata = _dummy_sdata()
        elements = lookup_element(
            sdata.shapes, "nonexistent", "test", exclusive_label=True
        )
        assert not elements

    def test_errors(self):
        """Test lookup_element method raises expected errors."""
        sdata = _dummy_sdata()
        with pytest.raises(
            ValueError, match=r"Either 'element label' or 'sampleid' must be.*"
        ):
            lookup_element(sdata.shapes)
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for.*"
        ):
            lookup_element(
                sdata.shapes,
                "things",
                "test",
                exclusive_label=True,
                expected=1,
            )

        with pytest.raises(
            ValueError, match=r"Expected 2 elements, but found 1 elements:.*"
        ):
            lookup_element(sdata.shapes, "shapes", "test", expected=2)

        with pytest.raises(
            TypeError, match=r"Lookup element label must be a string.*"
        ):
            lookup_element(sdata.shapes, 1, "test", expected=2)

        with pytest.raises(
            TypeError, match=r"Lookup sampleid must be a string or int.*"
        ):
            lookup_element(sdata.shapes, "shapes", {}, expected=2)


class TestConcatTables:
    """Tests for `concat_tables`."""

    def test_concat_samples(self):
        """Test concat_tables method works."""
        sdata = _dummy_sdata()
        sdata["pt14_rna"] = sdata["test_rna"].copy()
        sdata["pt14_rna"].obs["sampleid"] = "pt14"
        update_sidus_attrs(sdata, table_key="pt14_rna", sampleid=["pt14"])
        concat_tables(sdata, datatype="rna")
        assert len(sdata.tables) == 4
