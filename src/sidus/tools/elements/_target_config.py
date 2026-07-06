"""classes for parsing column and groups targets."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

from anndata import AnnData

from sidus.shared.utils._tables import _get_one_table_value_key, get_sidus_keys
from sidus.shared.utils._utils import _is_seq, _parse_dataclass_fields


@dataclass
class TargetConfig:
    """Represent one normalized target-selection specification.

    The outer mapping key corresponds to the requested table key (for example
    a column/group key). This object stores how that key should be resolved,
    including optional table context and lookup modifiers.
    """

    vals_key: ClassVar[str] = field(default="vals", init=False, repr=False)

    key: str
    vals: Any | None = None
    layer_name: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        #
        has_vals_key = self.vals is not None
        has_key_alias = self.key in self.kwargs
        #
        if has_vals_key and has_key_alias:
            if self.vals != self.kwargs[self.key]:
                raise ValueError(
                    f"Target config for {self.key!r} received both "
                    f"{self.vals_key!r} and key alias {self.key!r} "
                    "with different values."
                )

            _ = self.kwargs.pop(self.key)
        elif has_key_alias:
            self.vals = self.kwargs.pop(self.key)

    def __str__(self) -> str:
        o = "TargetConfig:\n"
        for fld, value in self.to_dict().items():
            if value is not None:
                o += f"\t{fld}={value!r},\n"
        return o

    @classmethod
    def from_inputs(cls, key: str, vals: Any | Mapping | None = None) -> Self:
        """Factory method to create an instance from user inputs."""
        if isinstance(vals, TargetConfig):
            return vals
        if isinstance(vals, Mapping):
            fld_kwargs = _parse_dataclass_fields(cls, vals)
            return cls(key=str(key), **fld_kwargs)
        return cls(key=str(key), vals=vals)

    def to_dict(self) -> dict[str, Any]:
        """Convert this config to a plain dictionary representation."""
        out = {
            "key": self.key,
            self.vals_key: self.vals,
            "layer_name": self.layer_name,
            "var_column": self.var_column,
            "table_name": self.table_name,
        }

        out = {k: v for k, v in out.items() if v is not None}
        out.update(self.kwargs)
        return out

    def validate_dtype(self, table: AnnData) -> bool:
        """Validate that the resolved data key has an appropriate dtype."""
        if self.dtype is None:
            return True
        keys = get_sidus_keys(table)
        return self.dtype == keys[0]

    def get_table_target_keys(
        self, element_id: str, table: AnnData, *, strict: bool = False
    ) -> str | None:
        """Resolve the likely data key in ``table`` for this config."""
        if self.table_name is not None and self.table_name != element_id:
            return None
        if not self.validate_dtype(table):
            return None
        return _get_one_table_value_key(
            table, self.key, self.var_column, required=strict
        )


class TargetConfigNormalizer:
    """Normalize column/group-style target configurations.

    Normalized structure::

        {f"{name}_{i}": {target_name: target_kwargs}}

    Examples:
        >>> n = TargetConfigNormalizer()
        >>> n.normalize("phenotype", name="groups")
        {"groups_0": {"phenotype": {"vals": None}}}

        >>> n.normalize({"phenotype": ["CD8", "Treg"]}, name="groups")
        {"groups_0": {"phenotype": {"vals": ["CD8", "Treg"]}}}
    """

    def __init__(self, *, allow_list: bool = True):
        self.allow_list = allow_list

    @staticmethod
    def drop_empty_values(config: Mapping[str, Any]) -> dict[str, Any]:
        """Drop keys whose values are ``None`` or empty container values."""
        return {
            key: value
            for key, value in config.items()
            if value not in (None, {}, [])
        }

    def normalize_one(
        self, value: str | Mapping[str, Any], name: str
    ) -> dict[str, dict[str, Any]]:
        """Normalize one target specification entry.

        Examples:
            >>> n = TargetConfigNormalizer()
            >>> n.normalize_one("phenotype", name="groups")
            {"phenotype": TargetConfig(vals=None, vals_key="phenotype")}
        """
        if isinstance(value, str):
            out = {value: TargetConfig(key=value)}

        elif isinstance(value, Mapping):
            out = {}
            for key, config in value.items():
                out[str(key)] = TargetConfig.from_inputs(
                    key=str(key), vals=config
                )
        else:
            raise TypeError(
                f"`{name}` entries must be strings or mappings; "
                f"got {type(value).__name__}."
            )

        return out

    def normalize(
        self,
        value: (
            str | Mapping[str, Any] | Sequence[str | Mapping[str, Any]] | None
        ),
        name: str,
        *,
        allow_list: bool | None = None,
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """Normalize column/group-like input to numbered target configs.

        Returned structure::

            {f"{name}_{i}": {target_name: target_kwargs}}

        Use this for arguments such as ``column`` and ``groups``.

        Examples:
            >>> n = TargetConfigNormalizer(allow_list=True)
            >>> n.normalize("phenotype", name="groups")
            {"groups_0": {"phenotype": TargetConfig(key="phenotype")}}

            >>> n.normalize({"phenotype": ["CD8", "Treg"]}, name="groups")
            {
                "groups_0": {
                    "phenotype": TargetConfig(
                        key="phenotype", vals=["CD8", "Treg"]
                    )
                }
            }

            >>> n.normalize(
            ...     [
            ...         "phenotype",
            ...         {"response": None},
            ...         {"immune": True, "phenotype": "CD8"},
            ...     ],
            ...     name="groups",
            ... )
            {
                "groups_0": {
                    "phenotype": TargetConfig(key="phenotype")
                },
                "groups_1": {
                    "response": TargetConfig(key="response")
                },
                "groups_2": {
                    "immune": TargetConfig(key="immune", vals=True),
                    "phenotype": TargetConfig(key="phenotype", vals="CD8"),
                },
            }
        """
        allow_list = self.allow_list if allow_list is None else allow_list
        #
        if value is None:
            return {}
        if isinstance(value, str | Mapping):
            items = [value]
        elif _is_seq(value):
            if not allow_list:
                raise TypeError(f"`{name}` does not accept list/tuple input.")
            items = value
        else:
            raise TypeError(
                f"`{name}` must be None, a string, mapping, or list/tuple; "
                f"got {type(value).__name__}."
            )
        #
        out = {}
        preconfigured = {}
        #
        for i, item in enumerate(items):
            if not isinstance(item, str | Mapping):
                raise TypeError(
                    f"`{name}` entries must be strings or mappings; "
                    f"got {type(item).__name__}."
                )
            # check if it is already a normalized mapping
            if (
                isinstance(item, Mapping)
                and all(name in key for key in item)
                and all(
                    isinstance(config, Mapping)
                    and all(
                        isinstance(c, TargetConfig) for c in config.values()
                    )
                    for config in item.values()
                )
            ):
                preconfigured.update(item)
            else:
                out[f"{name}_{i}"] = self.normalize_one(item, name=name)
        #
        if preconfigured:
            n_out = len(out)
            for key, config in preconfigured.items():
                new_key = key
                while new_key in out:
                    new_key = f"{key}_{n_out}"
                    n_out += 1
                out[new_key] = config
        #
        return out

    def normalize_fields(
        self,
        config: Mapping[str, Any],
        *,
        fields: Sequence[str] = ("column", "groups"),
    ) -> dict[str, Any]:
        """Normalize target fields inside a broader sample/element config.

        Normalizes by looking for the specified ``fields`` in the
        provided ``config`` and normalizes the values to numbered target
        configs using :meth:`normalize`.

        Examples:
            >>> n = TargetConfigNormalizer()
            >>> n.normalize_fields(
            ...     {"column": "phenotype", "table": "cell_table"},
            ... )
            {
                "column": {
                    "column_0": {
                        "phenotype": TargetConfig(key="phenotype")
                    }
                },
                "table": "cell_table",
            }
        """
        config = dict(config)

        for fld in fields:
            if fld in config:
                config[fld] = self.normalize(config[fld], name=fld)

        return config

    def annotation(
        self,
        column=None,
        groups=None,
    ) -> dict[str, Any]:
        """Build normalized config used during target-resolution merges."""
        config = {
            "column": self.normalize(column, name="column"),
            "groups": self.normalize(groups, name="groups"),
        }

        return self.drop_empty_values(config)

    def flatten(self, config: Mapping[str, Any], name: str) -> dict[str, Any]:
        """Flatten normalized target configs back to original input format.

        This is used when propagating resolved configs back to users in error
        messages and other outputs.

        Args:
            config: Normalized config to flatten and remove top level numbered
                keys to a key - :class:`~.TargetConfig` mapping.
            name: Target field prefix used for numbered keys.

        Returns:
            Flattened config with numbered keys removed.
        """
        out = {}
        for numbered_key, targets in config.items():
            if not numbered_key.startswith(f"{name}_"):
                continue
            for target_key, target_config in targets.items():
                if not isinstance(target_config, TargetConfig):
                    raise TypeError(
                        f"Expected TargetConfig in config values but got "
                        f"{type(target_config).__name__} for key "
                        f"{target_key!r} in {numbered_key!r}."
                    )
                out[target_key] = target_config
        return out

    def get_table_target_configs(
        self,
        element_id: str,
        table: AnnData,
        target_configs: Mapping[str, Mapping[str, TargetConfig]],
        name: str,
    ) -> dict[str, TargetConfig]:
        """Resolve where keys come from in ``table`` and return the configs.

        Args:
            element_id: Element key used for error messages.
            table: Table to check for target keys.
            target_configs: Normalized target configs to check against
                ``table``.
            name: Top-level target field name for error messages.

        Returns:
            Subset of ``target_configs`` that can be resolved against ``table``
            with top-level numbered keys removed.
        """
        table_config_matches = {}
        for numbered_key, numbered_config in target_configs.items():
            #
            table_targets = {}
            for target_key, target_config in numbered_config.items():
                #
                data_key = target_config.get_table_target_keys(
                    element_id, table
                )
                if data_key is not None:
                    table_targets[target_key] = target_config
                #
            if len(table_targets) == len(numbered_config):
                table_config_matches[numbered_key] = table_targets
        #
        return self.flatten(table_config_matches, name=name)

    def get_table_target_fields(
        self,
        element_id: str,
        table: AnnData,
        target_configs: Mapping[str, Mapping[str, TargetConfig]],
        *,
        fields: Sequence[str] = ("column", "groups"),
    ) -> dict[str, dict[str, TargetConfig]]:
        """Extract target fields that can be resolved in ``table``.

        This is used to provide more specific error messages when requested
        targets cannot be found in a resolved table.
        """
        target_configs = dict(target_configs)

        for fld in fields:
            if fld in target_configs:
                target_configs[fld] = self.get_table_target_configs(
                    element_id, table, target_configs[fld], fld
                )

        return target_configs
