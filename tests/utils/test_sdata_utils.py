"""tests for sdata_utils._utils."""

import pytest

from sidus.logging.exceptions import SidusTypeError, SidusValueError
from sidus.utils.sdata_utils import lookup_element, sidus_element_label


class TestSidusElementLabel:
    """Tests for `sidus_element_label`."""

    @pytest.mark.parametrize(
        ("sample_label", "expected"),
        [
            pytest.param(None, "1_shapes", id="none"),
            pytest.param(False, "1_shapes", id="false"),
            pytest.param(True, "sampleid_1_shapes", id="true"),
            pytest.param("sample", "sample_1_shapes", id="str-prefix"),
        ],
    )
    def test_prefix_follows_sample_label_when_given(self, sample_label, expected):
        """`None`/`False` omit the prefix, `True` uses SIDUSCONST, a string is the prefix."""
        assert sidus_element_label(1, "shapes", sample_label=sample_label) == expected


class TestLookupElement:
    """Tests for `lookup_element`."""

    @pytest.mark.parametrize(
        ("label", "sampleid", "exclusive", "expected"),
        [
            pytest.param(None, "test", True, ["test_shapes"], id="sampleid-to-spacer"),
            pytest.param("nonexistent", "test", False, ["test_shapes"], id="fallback"),
            pytest.param("nonexistent", "test", True, [], id="exclusive-no-fallback"),
            pytest.param("shapes", "nonexistent", True, [], id="sampleid-prefixes-label"),
            pytest.param(None, 1, True, ["1_shapes"], id="int-sampleid"),
            pytest.param("shape", None, False, [], id="label-at-end"),
            pytest.param("test_shapes", None, False, ["test_shapes"], id="full-key"),
        ],
    )
    def test_selects_matching_keys_when_looked_up(self, label, sampleid, exclusive, expected):
        """A full key, an end-anchored label, or a sampleid up to its spacer selects keys."""
        keys = ["test_shapes", "dummy_shapes", "tests_shapes", "1_shapes"]

        assert lookup_element(keys, label, sampleid, exclusive_label=exclusive) == expected

    def test_returns_matches_when_expected_is_true(self, sdata):
        """`expected=True` returns matches without validating a specific count."""
        assert lookup_element(sdata.shapes, "shapes", "test", expected=True) == ["test_shapes"]

    def test_dot_is_literal_when_in_sampleid_and_wildcard_otherwise(self):
        """A '.' in `sampleid` matches only itself; in `label` it matches any character."""
        keys = ["test_hires_image", "test_lowres_image", "s.1_image", "sX1_image"]

        assert lookup_element(keys, sampleid="s.1") == ["s.1_image"]
        assert lookup_element(keys, label="im.ge") == keys

    def test_raises_when_input_or_match_count_invalid(self, sdata):
        """Missing or mistyped selectors and a failed count check each raise their error."""
        with pytest.raises(SidusValueError, match="Either element 'label' or 'sampleid'"):
            lookup_element(sdata.shapes)

        with pytest.raises(SidusValueError, match="Could not find any matching"):
            lookup_element(sdata.shapes, "things", "test", expected=1)

        with pytest.raises(SidusValueError, match="but found"):
            lookup_element(sdata.shapes, "shapes", "test", expected=2)

        with pytest.raises(SidusTypeError, match="for 'label'"):
            lookup_element(sdata.shapes, 1, "test")

        with pytest.raises(SidusTypeError, match="for 'sampleid'"):
            lookup_element(sdata.shapes, "shapes", {})

        with pytest.raises(SidusTypeError, match="for 'expected'"):
            lookup_element(sdata.shapes, "shapes", "test", expected="two")
