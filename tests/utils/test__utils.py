"""Tests for general shared utility helpers."""

import re
from dataclasses import dataclass

import dask.dataframe as dd
import pandas as pd
import pytest
from pydantic import BaseModel

from sidus.utils._utils import _is_discrete, _parse_dataclass_fields


@dataclass
class _DataclassFields:
    """Small dataclass used to exercise field parsing."""

    name: str
    count: int = 0


class _PydanticFields(BaseModel):
    """Small Pydantic model used to exercise field parsing."""

    name: str
    enabled: bool = False


class TestParseDataclassFields:
    """Tests for `_parse_dataclass_fields`."""

    def test_separates_dataclass_fields_from_unrecognized_values(self):
        """Recognized dataclass fields are retained and other values become kwargs."""
        parsed = _parse_dataclass_fields(
            _DataclassFields,
            {"name": "sample", "count": 2, "color": "red"},
        )

        assert parsed == {"name": "sample", "count": 2, "kwargs": {"color": "red"}}

    def test_merges_provided_kwargs_mapping_with_unrecognized_values(self):
        """Existing kwargs values are flattened before remaining extras are collected."""
        parsed = _parse_dataclass_fields(
            _DataclassFields,
            {"name": "sample", "color": "blue", "kwargs": {"size": 4}},
        )

        assert parsed == {
            "name": "sample",
            "kwargs": {"color": "blue", "size": 4},
        }

    def test_recognizes_pydantic_model_fields(self):
        """Pydantic model fields are parsed the same as dataclass fields."""
        parsed = _parse_dataclass_fields(
            _PydanticFields,
            {"name": "sample", "enabled": True},
        )

        assert parsed == {"name": "sample", "enabled": True, "kwargs": {}}

    def test_accepts_extra_field_when_strict(self):
        """Configured extra fields are retained rather than rejected in strict mode."""
        parsed = _parse_dataclass_fields(
            _DataclassFields,
            {"name": "sample", "color": "green"},
            extra="color",
            strict=True,
        )

        assert parsed == {"name": "sample", "color": "green"}

    def test_raises_for_unrecognized_field_when_strict(self):
        """Strict parsing reports the invalid keys and expected dataclass fields."""
        with pytest.raises(ValueError, match=re.escape("Invalid filter keys ['color']")):
            _parse_dataclass_fields(
                _DataclassFields,
                {"name": "sample", "color": "green"},
                strict=True,
            )

    def test_raises_for_class_without_supported_field_definitions(self):
        """Only dataclasses and Pydantic models can supply parseable fields."""
        with pytest.raises(
            TypeError,
            match="Class object is not a dataclass or Pydantic model",
        ):
            _parse_dataclass_fields(object, {"name": "sample"})


class TestIsDiscrete:
    """Tests for `_is_discrete` on pandas and dask series."""

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            pytest.param(["a", "b", "a"], True, id="string"),
            pytest.param([1, 2, 1, 2], True, id="few-unique-int"),
            pytest.param(list(range(60)), False, id="many-unique-int"),
        ],
    )
    @pytest.mark.parametrize("as_dask", [False, True], ids=["pandas", "dask"])
    def test_returns_plain_bool_when_series_backend_varies(self, values, expected, as_dask):
        """Categorical, string, or few-unique columns are discrete for pandas and dask."""
        frame = pd.DataFrame({"col": values})
        if as_dask:
            frame = dd.from_pandas(frame, npartitions=2)
        #
        out = _is_discrete(frame["col"])
        #
        assert out is expected
