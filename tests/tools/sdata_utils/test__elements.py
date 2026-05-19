"""
Tests for base elements in the resolver module.
"""

from anndata import AnnData
import numpy as np
import pytest

from sidus.tools.sdata_utils._elements import TargetSpec


class TestTargetSpec:
    """Tests for `TargetSpec` normalization helpers."""

    def test_from_value_targetspec_identity(self):
        """Passing a TargetSpec returns the same instance."""
        spec = TargetSpec(
            key="phenotype", vals=["a"], layer_name="X", extra={"foo": 1}
        )
        out = TargetSpec.from_value("phenotype", spec)
        assert out is spec

    def test_from_value_none(self):
        """None normalizes to a TargetSpec with vals=None."""
        spec = TargetSpec.from_value(key="phenotype", value=None)
        assert isinstance(spec, TargetSpec)
        assert spec.vals is None

    def test_from_value_sequence(self):
        """Sequences normalize to a list stored in vals."""
        spec = TargetSpec.from_value(key="phenotype", value=("CD8", "Treg"))
        assert spec.vals == ["CD8", "Treg"]

    def test_from_value_mapping_known_and_extra_keys(self):
        """Mappings populate known fields and store unknown keys in extra."""
        spec = TargetSpec.from_value(
            key="phenotype",
            value={
                "vals": ["CD8", "Treg"],
                "layer_name": "raw",
                "var_column": "phenotype",
                "table_name": "cell_table",
                "unknown": 123,
            },
        )
        assert spec.vals == ["CD8", "Treg"]
        assert spec.layer_name == "raw"
        assert spec.var_column == "phenotype"
        assert spec.table_name == "cell_table"
        assert spec.extra == {"unknown": 123}

    def test_from_value_mapping_allows_vals_in_key_field(self):
        """A mapping may provide vals under the target key itself."""
        spec = TargetSpec.from_value(
            key="phenotype",
            value={
                "phenotype": ["CD8", "Treg"],
                "layer_name": "raw",
            },
        )
        assert spec.key == "phenotype"
        assert spec.vals == ["CD8", "Treg"]
        assert spec.layer_name == "raw"

    def test_from_value_mapping_vals_and_key_alias_must_match(self):
        """Conflicting vals via alias raises a clear error."""
        with pytest.raises(ValueError, match=r"received both"):
            TargetSpec.from_value(
                key="phenotype",
                value={"vals": ["CD8"], "phenotype": ["Treg"]},
            )

        spec = TargetSpec.from_value(
            key="phenotype",
            value={"vals": ["CD8"], "phenotype": ["CD8"]},
        )
        assert spec.vals == ["CD8"]

    def test_from_value_mapping_custom_vals_key(self):
        """vals_key controls which mapping key is treated as vals."""
        spec = TargetSpec.from_value(
            key="phenotype",
            value={"values": "CD8", "layer_name": "raw"},
            vals_key="values",
        )
        assert spec.vals == "CD8"
        assert spec.layer_name == "raw"

    def test_to_dict_drops_none_fields_and_keeps_extra(self):
        """to_dict omits None fields and merges in extra keys."""
        spec = TargetSpec(key="phenotype", vals=None, extra={"x": 1})
        assert spec.to_dict() == {"key": "phenotype", "x": 1}

        spec = TargetSpec(
            key="phenotype", vals=["a"], layer_name="raw", extra={"x": 1}
        )
        out = spec.to_dict(vals_key="values")
        assert out["key"] == "phenotype"
        assert out["values"] == ["a"]
        assert out["layer_name"] == "raw"
        assert out["x"] == 1

    def test_from_value_targetspec_requires_matching_key(self):
        """TargetSpec inputs with the wrong key raise ValueError."""
        spec = TargetSpec(key="response")

        with pytest.raises(ValueError, match=r"expected key 'phenotype'"):
            TargetSpec.from_value("phenotype", spec)

    def test_from_value_scalar(self):
        """Scalar target values are stored directly as vals."""
        spec = TargetSpec.from_value(key="phenotype", value=True)

        assert spec.vals is True

    def test_str_includes_non_empty_fields(self):
        """String conversion includes visible TargetSpec fields."""
        spec = TargetSpec(key="phenotype", vals="CD8", layer_name="raw")

        out = str(spec)

        assert "TargetSpec" in out
        assert "key='phenotype'" in out
        assert "vals='CD8'" in out

    def test_get_table_target_keys_resolves_obs_column(self):
        """get_table_target_keys resolves existing AnnData table columns."""
        table = AnnData(np.zeros((2, 1)))
        table.obs["phenotype"] = ["A", "B"]

        assert (
            TargetSpec("phenotype").get_table_target_keys("test", table)
            == "obs"
        )
