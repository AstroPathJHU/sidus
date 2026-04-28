"""tests for sdata_utils._utils"""

from anndata import AnnData
import pandas as pd
from pandas import CategoricalDtype
import pytest

from sidus import io
from sidus import tools as tl
from sidus.tools.sdata_utils._utils import (
    update_sidus_attrs,
    get_sidus_keys,
)
from sidus.shared._constants import SIDUSCONST

from ..._helpers_tests import load_rna_sdata, preprocessed_sample

# pylint: disable=protected-access
# pylint: disable=no-value-for-parameter


def test_update_sidus_attrs_raises_for_spatialdata_without_table_key(datafiles):
    """Passing a SpatialData without a table_key should raise."""
    sdata = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    with pytest.raises(
        ValueError, match=r"input must be a SpatialData instance"
    ):
        update_sidus_attrs(sdata)


@pytest.mark.parametrize("with_attrs", [True, False])
def test_update_sidus_attrs_anndata(sampleid_pt15, datafiles, with_attrs):
    """
    Calling with an AnnData should set sidus attrs and add the
    sampleid column.
    """
    sdata = load_rna_sdata(sampleid_pt15, datafiles, with_attrs=with_attrs)
    table = sdata["table"] if not with_attrs else sdata[f"{sampleid_pt15}_rna"]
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
    if with_attrs:
        sample_vals = {sampleid_pt15}
    else:
        sample_vals = {"unknown"}
    #
    assert set(table.obs[sample_col].astype(str).unique()) == sample_vals


def test_update_sidus_attrs_new_key(sampleid_pt15, datafiles):
    """
    If the provided table_key differs from the targeted sampleid label,
    the table is renamed.
    """
    sdata = preprocessed_sample(sampleid_pt15, datafiles, dummy_copy=True)
    # create a table under a generic key so rename logic is exercised
    sdata["rna"] = sdata["pt15_rna"].copy()
    assert "rna" in sdata
    # call update to rename "rna" -> "pt15_rna"
    sdata = update_sidus_attrs(
        sdata, table_key="rna", datatype_key="rna", sampleid=["pt16"]
    )
    # original key should be removed and new unlabeled key present
    assert "rna" not in sdata
    assert "pt16_rna" in sdata
    # returned table should be the same object now stored at the new key
    returned_table = sdata["pt16_rna"]
    #
    attrs = returned_table.uns[SIDUSCONST.ATTRS_KEY]
    sample_col = attrs[SIDUSCONST.SAMPLEID_KEY]
    assert sample_col in returned_table.obs.columns
    assert isinstance(returned_table.obs[sample_col].dtype, CategoricalDtype)
    # the obs sampleid column should contain the provided sampleid
    assert set(returned_table.obs[sample_col].astype(str).unique()) == {"pt16"}


def test_get_sidus_keys_raises_for_non_anndata():
    """Passing a non-AnnData object should raise ValueError."""

    with pytest.raises(
        ValueError, match=r"input must be a AnnData instance to get keys"
    ):
        get_sidus_keys("not_anndata")

    with pytest.raises(
        ValueError, match=r"input must be a AnnData instance to get keys"
    ):
        get_sidus_keys({"dict": "object"})


def test_get_sidus_keys_initializes_missing_attrs():
    """When attrs are missing, get_sidus_keys should initialize them."""

    df = pd.DataFrame({"cell_id": range(10)})
    df.index = df.index.astype(str)
    table = AnnData(obs=df)

    # Call get_sidus_keys
    datatype_key, merged_key, sampleid_key, modality_key = get_sidus_keys(table)

    # Attrs should now be initialized
    assert SIDUSCONST.ATTRS_KEY in table.uns
    assert datatype_key == "unknown"
    assert modality_key == "unknown"
    assert merged_key == SIDUSCONST.MERGED_KEY_ID
    assert sampleid_key == SIDUSCONST.SAMPLE_LABEL


def test_get_sidus_keys_return_order():
    """Verify get_sidus_keys returns tuple in correct order."""

    df = pd.DataFrame({"cell_id": range(10)})
    df.index = df.index.astype(str)
    table = AnnData(obs=df)
    #
    update_sidus_attrs(
        table,
        datatype_key="protein",
        modality_key="imaging",
        merged_key="batch_A",
    )

    result = get_sidus_keys(table)

    # Should return (datatype_key, merged_key, sampleid_key, modality_key)
    assert result[0] == "protein"  # datatype_key
    assert result[1] == "batch_A"  # merged_key
    assert isinstance(result[2], str)  # sampleid_key
    assert result[3] == "imaging"  # modality_key


@pytest.mark.parametrize("label", [None, "spots", "nonexistent"])
@pytest.mark.parametrize(
    "sampleid,expected,add_element",
    [
        ("pt15", ["pt15_spots"], False),
        ("nonexistent", [], False),
        (1, ["1_spots"], True),
        ("pt155", ["pt15_spots"], True),
    ],
)
def test_lookup_element_with_sampleid(
    datafiles, sampleid, label, expected, add_element
):
    """Sampleid takes precedence over label.

    Lookup by sampleid returns expected elements.
    """
    spatialproject = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    #
    if add_element:
        spatialproject[f"{sampleid}_spots"] = spatialproject[
            "pt15_spots"
        ].copy()
    # when sampleid is a substring of an existing sampleid
    if sampleid == "pt155":
        sampleid = "pt15"
    #
    elements = tl.sdata_utils.lookup_element(
        spatialproject.shapes, label, sampleid
    )
    assert elements == expected


@pytest.mark.parametrize(
    "label,expected",
    [
        ("spots", ["pt15_spots", "pt19_spots"]),
        ("spot", []),
        ("pt15_spot", []),
        ("pt15_spots", ["pt15_spots"]),
    ],
)
def test_lookup_element_with_label(datafiles, label, expected):
    """Lookup by label when sampleid is None."""
    spatialproject = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    # label lookup should find pt15 and pt19 spots
    elements = tl.sdata_utils.lookup_element(spatialproject.shapes, label)
    assert elements == expected


def test_lookup_element_exclusive_label(datafiles):
    """When exclusive_label is True, lookup should only return exact matches."""
    spatialproject = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    #
    elements = tl.sdata_utils.lookup_element(
        spatialproject.shapes, "nonexistent", "pt15", exclusive_label=True
    )
    assert not elements


def test_lookup_element_errors(datafiles):
    """Test lookup_element method raises expected errors."""
    spatialproject = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    # requesting with neither label nor sampleid should raise
    with pytest.raises(
        ValueError, match=r"Either 'element label' or 'sampleid' must be.*"
    ):
        tl.sdata_utils.lookup_element(spatialproject.shapes)
    #
    with pytest.raises(
        ValueError, match=r"Could not find any matching elements for.*"
    ):
        tl.sdata_utils.lookup_element(
            spatialproject.shapes,
            "things",
            "pt15",
            exclusive_label=True,
            expected=1,
        )
    #
    with pytest.raises(
        ValueError, match=r"Expected 2 elements, but found 1 elements:.*"
    ):
        tl.sdata_utils.lookup_element(
            spatialproject.shapes, "spots", "pt15", expected=2
        )
    #
    with pytest.raises(
        TypeError, match=r"Lookup element label must be a string.*"
    ):
        tl.sdata_utils.lookup_element(
            spatialproject.shapes, 1, "pt14", expected=2
        )
    #
    with pytest.raises(
        TypeError, match=r"Lookup sampleid must be a string or int.*"
    ):
        tl.sdata_utils.lookup_element(
            spatialproject.shapes, "spots", {}, expected=2
        )


def test_concat_samples(datafiles):
    """
    Test concat_tables method works.
    """
    #
    spatialproject = io.load_project(
        project_path=datafiles, datatypes="rna", modality="visium"
    )
    tl.sdata_utils.concat_tables(spatialproject, datatype="rna")
    assert len(spatialproject.tables) == 3
