"""tests for sdata_utils._utils."""

import pytest

from sidus.utils.sdata_utils import lookup_element, sidus_element_label


class TestSidusElementLabel:
    """Tests for `sidus_element_label`."""

    @pytest.mark.parametrize(
        ("sample_label", "expected"),
        [
            (None, "1_shapes"),
            (False, "1_shapes"),
            (True, "sampleid_1_shapes"),
            ("sample", "sample_1_shapes"),
        ],
        ids=["none", "false", "true", "str_prefix"],
    )
    def test_sample_label_prefix(self, sample_label, expected):
        """`sample_label` of `None`/`False` omits the prefix; `True` uses SIDUSCONST."""
        label = sidus_element_label(1, "shapes", sample_label=sample_label)
        assert label == expected


class TestLookupElement:
    """Tests for `lookup_element`."""

    @pytest.mark.parametrize("label", [None, "shapes", "nonexistent"])
    @pytest.mark.parametrize(
        ("sampleid", "expected", "add_element"),
        [
            ("test", ["test_shapes"], False),
            ("nonexistent", [], False),
            (1, ["1_shapes"], True),
            ("tests", ["test_shapes"], True),
        ],
    )
    def test_with_sampleid(self, mock_sdata, sampleid, label, expected, add_element):
        """Label takes precedence over sampleid when both are provided."""
        if add_element:
            mock_sdata[f"{sampleid}_shapes"] = mock_sdata["test_shapes"].copy()

        # when sampleid is a substring of an existing sampleid
        if sampleid == "tests":
            sampleid = "test"
        exclusive = label != "nonexistent"
        elements = lookup_element(
            mock_sdata.shapes, label, sampleid, exclusive_label=exclusive
        )
        assert elements == expected

    @pytest.mark.parametrize(
        ("label", "expected"),
        [
            ("shapes", ["test_shapes", "dummy_shapes"]),
            ("shape", []),
            ("test_shape", []),
            ("test_shapes", ["test_shapes"]),
        ],
    )
    def test_with_label(self, mock_sdata, label, expected):
        """Lookup by label when sampleid is None."""
        elements = lookup_element(mock_sdata.shapes, label, exclusive_label=False)
        assert elements == expected

    def test_exclusive_label(self, mock_sdata):
        """When exclusive_label is True, lookup returns only exact matches."""
        elements = lookup_element(
            mock_sdata.shapes, "nonexistent", "test", exclusive_label=True
        )
        assert not elements

    def test_expected_true_returns_matches(self, mock_sdata):
        """`expected=True` returns matches without validating a specific count."""
        elements = lookup_element(mock_sdata.shapes, "shapes", "test", expected=True)
        assert elements == ["test_shapes"]

    def test_sampleid_matched_literally(self, mock_sdata_image):
        """A '.' in `sampleid` is matched literally, not as a regex wildcard."""
        sdata = mock_sdata_image
        sdata["s.1_image"] = sdata["test_hires_image"].copy()
        sdata["sX1_image"] = sdata["test_hires_image"].copy()

        # sampleid-only lookup exercises the regex path.
        assert lookup_element(sdata.images, sampleid="s.1") == ["s.1_image"]
        # label + sampleid lookup exercises the literal-key fast path.
        elements = lookup_element(sdata.images, label="image", sampleid="s.1")
        assert elements == ["s.1_image"]

    def test_label_dot_still_matches_any_character(self, mock_sdata_image):
        """A '.' in `label` remains a regex wildcard fragment."""
        elements = lookup_element(mock_sdata_image.images, label="im.ge")

        assert elements == ["test_hires_image", "test_lowres_image"]

    def test_errors(self, mock_sdata):
        """Test lookup_element method raises expected errors."""
        with pytest.raises(ValueError, match="Either element 'label' or 'sampleid'"):
            lookup_element(mock_sdata.shapes)

        with pytest.raises(
            ValueError, match="Could not find any matching elements for 'label'"
        ):
            lookup_element(mock_sdata.shapes, "things", "test", expected=1)

        with pytest.raises(ValueError, match="Expected '2' elements, but found '1' elements:"):
            lookup_element(mock_sdata.shapes, "shapes", "test", expected=2)

        with pytest.raises(TypeError, match="Lookup element 'label' must be a string"):
            lookup_element(mock_sdata.shapes, 1, "test", expected=2)

        with pytest.raises(
            TypeError, match="Lookup element 'sampleid' must be a string or int"
        ):
            lookup_element(mock_sdata.shapes, "shapes", {}, expected=2)

        with pytest.raises(TypeError, match="'expected' must be None, bool, or int"):
            lookup_element(mock_sdata.shapes, "shapes", "test", expected="two")
