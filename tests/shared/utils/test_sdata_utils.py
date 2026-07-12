"""tests for sdata_utils._utils."""

import pytest

from sidus.shared.utils.sdata_utils import (
    lookup_element,
)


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
    def test_with_sampleid(
        self, mock_sdata, sampleid, label, expected, add_element
    ):
        """Sampleid takes precedence over label."""
        if add_element:
            mock_sdata[f"{sampleid}_shapes"] = mock_sdata["test_shapes"].copy()

        # when sampleid is a substring of an existing sampleid
        if sampleid == "tests":
            sampleid = "test"

        elements = lookup_element(mock_sdata.shapes, label, sampleid)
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
    def test_with_label(self, mock_sdata, label, expected):
        """Lookup by label when sampleid is None."""
        if len(expected) == 2:
            mock_sdata["test2_shapes"] = mock_sdata["test_shapes"].copy()
        elements = lookup_element(mock_sdata.shapes, label)
        assert elements == expected

    def test_exclusive_label(self, mock_sdata):
        """When exclusive_label is True, lookup returns only exact matches."""
        elements = lookup_element(
            mock_sdata.shapes, "nonexistent", "test", exclusive_label=True
        )
        assert not elements

    def test_errors(self, mock_sdata):
        """Test lookup_element method raises expected errors."""
        with pytest.raises(
            ValueError, match=r"Either 'element label' or 'sampleid' must be.*"
        ):
            lookup_element(mock_sdata.shapes)
        with pytest.raises(
            ValueError, match=r"Could not find any matching elements for.*"
        ):
            lookup_element(
                mock_sdata.shapes,
                "things",
                "test",
                exclusive_label=True,
                expected=1,
            )

        with pytest.raises(
            ValueError, match=r"Expected 2 elements, but found 1 elements:.*"
        ):
            lookup_element(mock_sdata.shapes, "shapes", "test", expected=2)

        with pytest.raises(
            TypeError, match=r"Lookup element label must be a string.*"
        ):
            lookup_element(mock_sdata.shapes, 1, "test", expected=2)

        with pytest.raises(
            TypeError, match=r"Lookup sampleid must be a string or int.*"
        ):
            lookup_element(mock_sdata.shapes, "shapes", {}, expected=2)
