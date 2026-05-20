"""
Tests for base elements in the resolver module.
"""

from anndata import AnnData
import numpy as np
import pytest

from sidus.tools.sdata_utils._elements import TargetSpec, SpatialContext
from sidus.tools.sdata_utils._utils import BBox


class TestTargetSpec:
    """Tests for `TargetSpec` normalization helpers."""

    def test_from_value_none(self):
        """None normalizes to a TargetSpec with vals=None."""
        spec = TargetSpec(key="phenotype")
        assert isinstance(spec, TargetSpec)
        assert spec.vals is None

    def test_from_value_sequence(self):
        """Sequences normalize to a list stored in vals."""
        spec = TargetSpec(key="phenotype", vals=["CD8", "Treg"])
        assert spec.vals == ["CD8", "Treg"]

    def test_mapping_known_and_kwargs_keys(self):
        """Mappings populate known fields and store unknown keys in kwargs."""
        value = {
            "vals": ["CD8", "Treg"],
            "layer_name": "raw",
            "var_column": "phenotype",
            "table_name": "cell_table",
            "unknown": 123,
        }
        spec = TargetSpec(key="phenotype", **value)
        #
        assert spec.vals == ["CD8", "Treg"]
        assert spec.layer_name == "raw"
        assert spec.var_column == "phenotype"
        assert spec.table_name == "cell_table"
        assert spec.kwargs == {"unknown": 123}

    def test_input_fields_and_kwargs_keys(self):
        """Mappings populate known fields and store unknown keys in kwargs."""
        spec = TargetSpec(
            key="phenotype",
            vals=["CD8", "Treg"],
            layer_name="raw",
            var_column="phenotype",
            table_name="cell_table",
            unknown=123,
        )
        assert spec.vals == ["CD8", "Treg"]
        assert spec.layer_name == "raw"
        assert spec.var_column == "phenotype"
        assert spec.table_name == "cell_table"
        assert spec.kwargs == {"unknown": 123}

    def test_mapping_allows_vals_in_key_field(self):
        """A mapping may provide vals under the target key itself."""
        value = {
            "phenotype": ["CD8", "Treg"],
            "layer_name": "raw",
        }
        spec = TargetSpec(key="phenotype", **value)
        assert spec.key == "phenotype"
        assert spec.vals == ["CD8", "Treg"]
        assert spec.layer_name == "raw"

    def test_mapping_vals_and_key_alias_must_match(self):
        """Conflicting vals via alias raises a clear error."""
        value = {"vals": ["CD8"], "phenotype": ["Treg"]}
        with pytest.raises(ValueError, match=r"received both"):
            TargetSpec(key="phenotype", **value)

        value = {"vals": ["CD8"], "phenotype": ["CD8"]}
        spec = TargetSpec(key="phenotype", **value)
        assert spec.vals == ["CD8"]

    def test_to_dict_drops_none_fields_and_keeps_kwargs(self):
        """to_dict omits None fields and merges in kwargs keys."""
        spec = TargetSpec(key="phenotype", vals=None, kwargs={"x": 1})
        assert spec.to_dict() == {"key": "phenotype", "x": 1}

        spec = TargetSpec(
            key="phenotype", vals=["a"], layer_name="raw", kwargs={"x": 1}
        )
        out = spec.to_dict()
        assert out["key"] == "phenotype"
        assert out["vals"] == ["a"]
        assert out["layer_name"] == "raw"
        assert out["x"] == 1

    def test_from_value_scalar(self):
        """Scalar target values are stored directly as vals."""
        spec = TargetSpec(key="phenotype", vals=True)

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


class TestSpatialContext:
    """Tests for `SpatialContext` normalization and validation."""

    def test_create_spatial_context(self):
        """Spatial context is created and bbox is normalized."""
        context = SpatialContext(coordinate_system="test", bbox=[0, 0, 10, 10])
        assert context.coordinate_system == "test"
        assert context.bbox == BBox.from_input([0, 0, 10, 10])
