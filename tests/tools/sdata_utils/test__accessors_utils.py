"""tests for sdata_utils._accessors_utils"""

import numpy as np
from anndata import AnnData
import dask.array as da
import pandas as pd
import pytest
from spatialdata import SpatialData
from xarray import DataArray

from sidus.tools.sdata_utils._accessors_utils import (
    _NamedSpecNormalizer,
    TargetSpec,
    TargetSpecNormalizer,
)

# pylint: disable=protected-access


class TestTargetSpec:
    """Tests for `TargetSpec` normalization helpers."""

    def test_from_value_targetspec_identity(self):
        """Passing a TargetSpec returns the same instance."""
        spec = TargetSpec(
            key="phenotype", vals=["a"], layer="X", extra={"foo": 1}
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
                "layer": "raw",
                "var_column": "phenotype",
                "table_name": "cell_table",
                "unknown": 123,
            },
        )
        assert spec.vals == ["CD8", "Treg"]
        assert spec.layer == "raw"
        assert spec.var_column == "phenotype"
        assert spec.table_name == "cell_table"
        assert spec.extra == {"unknown": 123}

    def test_from_value_mapping_allows_vals_in_key_field(self):
        """A mapping may provide vals under the target key itself."""
        spec = TargetSpec.from_value(
            key="phenotype",
            value={
                "phenotype": ["CD8", "Treg"],
                "layer": "raw",
            },
        )
        assert spec.key == "phenotype"
        assert spec.vals == ["CD8", "Treg"]
        assert spec.layer == "raw"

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
            value={"values": "CD8", "layer": "raw"},
            vals_key="values",
        )
        assert spec.vals == "CD8"
        assert spec.layer == "raw"

    def test_to_dict_drops_none_fields_and_keeps_extra(self):
        """to_dict omits None fields and merges in extra keys."""
        spec = TargetSpec(key="phenotype", vals=None, extra={"x": 1})
        assert spec.to_dict() == {"key": "phenotype", "x": 1}

        spec = TargetSpec(
            key="phenotype", vals=["a"], layer="raw", extra={"x": 1}
        )
        out = spec.to_dict(vals_key="values")
        assert out["key"] == "phenotype"
        assert out["values"] == ["a"]
        assert out["layer"] == "raw"
        assert out["x"] == 1


class TestTargetSpecNormalizer:
    """Tests for `TargetSpecNormalizer` field normalization."""

    def test_normalize_one_string(self):
        """A string target becomes a single TargetSpec with vals=None."""
        nrm = TargetSpecNormalizer()
        out = nrm.normalize_one("phenotype", name="groups")
        assert list(out.keys()) == ["phenotype"]
        assert isinstance(out["phenotype"], TargetSpec)
        assert out["phenotype"].key == "phenotype"
        assert out["phenotype"].vals is None

    def test_normalize_one_mapping_values(self):
        """A mapping maps each key to a TargetSpec from its value."""
        nrm = TargetSpecNormalizer()
        out = nrm.normalize_one(
            {"phenotype": ["CD8", "Treg"]},
            name="groups",
        )
        assert out["phenotype"].vals == ["CD8", "Treg"]

    def test_normalize_one_invalid_type(self):
        """Invalid target specs raise TypeError with a helpful message."""
        nrm = TargetSpecNormalizer()
        with pytest.raises(TypeError, match=r"entries must be strings"):
            nrm.normalize_one(123, name="groups")
        with pytest.raises(TypeError, match=r"entries must be strings"):
            nrm.normalize_one(["phenotype"], name="groups")

    def test_normalize_none(self):
        """None normalizes to an empty dict."""
        nrm = TargetSpecNormalizer()
        assert not nrm.normalize(None, name="groups")

    def test_normalize_list_requires_allow_list(self):
        """List input is rejected unless allow_list is enabled."""
        nrm = TargetSpecNormalizer()
        with pytest.raises(TypeError, match=r"does not accept list"):
            nrm.normalize(["phenotype"], name="groups")

        nrm = TargetSpecNormalizer(allow_list=True)
        out = nrm.normalize(["phenotype", {"response": None}], name="groups")
        assert list(out.keys()) == ["groups_0", "groups_1"]
        assert "phenotype" in out["groups_0"]
        assert "response" in out["groups_1"]

    def test_normalize_mapping(self):
        """Mapping input is normalized into numbered TargetSpecs."""
        nrm = TargetSpecNormalizer()
        out = nrm.normalize(
            {
                "phenotype": ["CD8", "Treg"],
                "response": [1, 2, 3],
                "other": None,
            },
            name="groups",
        )
        assert list(out.keys()) == ["groups_0"]
        assert list(out["groups_0"].keys()) == [
            "phenotype",
            "response",
            "other",
        ]
        assert out["groups_0"]["phenotype"].vals == ["CD8", "Treg"]
        assert out["groups_0"]["response"].vals == [1, 2, 3]
        assert out["groups_0"]["other"].vals is None

    def test_normalize_fields(self):
        """normalize_fields normalizes the configured fields in-place."""
        nrm = TargetSpecNormalizer()
        in_dict = {
            "column": {"phenotype": ["CD8", "Treg"]},
            "groups": {"response": [1, 2, 3], "other": None},
            "table": "cell_table",
        }
        out = nrm.normalize_fields(in_dict)
        assert out["table"] == "cell_table"
        assert list(out["column"].keys()) == ["column_0"]
        assert out["column"]["column_0"]["phenotype"].vals == ["CD8", "Treg"]
        assert out["groups"]["groups_0"]["response"].vals == [1, 2, 3]

    def test_table_has_target_keys(self):
        """table_has_target_keys returns truthy when columns exist."""

        table = AnnData(np.zeros((3, 1)))
        table.obs["phenotype"] = pd.Categorical(["A", "B", "C"])
        table.obs["response"] = [1, 2, 3]

        nrm = TargetSpecNormalizer()
        column = nrm.normalize("phenotype", name="column")
        groups = nrm.normalize("response", name="groups")
        assert nrm.table_has_target_keys(table, column, groups)

        bad = nrm.normalize("missing", name="column")
        assert not nrm.table_has_target_keys(table, bad, None)

        assert nrm.table_has_target_keys(table, {}, {})

    def test_base_spec_drops_empty(self):
        """base_spec drops empty normalized fields."""
        nrm = TargetSpecNormalizer()
        assert nrm.base_spec() == {}

        out = nrm.base_spec(column="phenotype")
        assert list(out.keys()) == ["column"]
        assert "column_0" in out["column"]


class TestNamedSpecNormalizer:
    """Tests for `_NamedSpecNormalizer` input and registration behavior."""

    def test_should_normalize_none_when_none(self):
        """Scalar ids normalize into a name-spec mapping."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize("tables", None)
        assert out == {}

        out = nrm.normalize("tables", {})
        assert out == {}

        out = nrm.normalize("samples", {})
        assert out == {None: {}}

    def test_should_normalize_scalar_when_string(self):
        """Scalar ids normalize into a name-spec mapping."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize("tables", "cells")
        assert out == {"cells": {}}

    def test_should_normalize_scalar_when_int(self):
        """Scalar ids normalize into a name-spec mapping."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize("tables", 1)
        assert out == {"1": {}}

    def test_should_normalize_sequence_when_list(self):
        """Scalar ids normalize into a name-spec mapping."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize("tables", [1, 2])
        assert out == {"1": {}, "2": {}}

    def test_should_normalize_mapping_fields_when_spec_mapping(self):
        """Mapping values are normalized through TargetSpecNormalizer fields."""
        nrm = _NamedSpecNormalizer(sdata=SpatialData(), coordinate_system=False)

        out = nrm.normalize(
            "tables", {"cells": {"column": "phenotype", "groups": "response"}}
        )
        assert "cells" in out
        assert "column" in out["cells"]
        assert "groups" in out["cells"]
        assert "column_0" in out["cells"]["column"]
        assert "groups_0" in out["cells"]["groups"]
        assert isinstance(
            out["cells"]["column"]["column_0"]["phenotype"], TargetSpec
        )

    def test_should_register_direct_element_when_value_is_dataarray(self):
        """Direct image input is registered on sdata with generated key."""
        sdata = SpatialData()
        nrm = _NamedSpecNormalizer(sdata=sdata, coordinate_system=False)

        out = nrm.normalize(
            "images",
            DataArray(da.zeros((2, 2)), dims=("y", "x")),
            sampleid="sampleA",
        )

        assert list(out.keys()) == ["sampleA_images_0"]
        assert "sampleA_images_0" in sdata

    def test_should_raise_when_direct_element_key_already_exists(self):
        """Duplicate generated direct element keys raise ValueError."""
        sdata = SpatialData()
        nrm = _NamedSpecNormalizer(sdata=sdata, coordinate_system=False)

        nrm.normalize(
            "images",
            DataArray(da.zeros((2, 2)), dims=("y", "x")),
            sampleid="sampleA",
        )

        with pytest.raises(ValueError, match=r"already exists"):
            nrm.normalize(
                "images",
                DataArray(da.ones((2, 2)), dims=("y", "x")),
                sampleid="sampleA",
            )
