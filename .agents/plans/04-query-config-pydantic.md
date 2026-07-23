# QueryConfig Pydantic Value Object Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert `QueryConfig` into a frozen Pydantic value object that owns a validated `QueryOperator` while preserving its current query-input, normalization, collection, and flat serialization contracts.

**Architecture:** Store `operator: QueryOperator` as the single source of truth for `value`, `operation`, `join`, and `include`; expose `value` as a delegated read-only property. A before-model validator accepts either flat operator arguments or one nested operator, while a wrap serializer returns the established flat wire shape. Keep `QueryConfigSet` and `QueryConfigNormalizer` as dataclasses. Keep `_parse_dataclass_fields()` as the mapping-partitioning seam: its `extra=` argument recognizes flat operator keys after they stop being model fields.

**Tech Stack:** Python 3.13, Pydantic v2, dataclasses, pytest, Ruff, uv.

## Global Constraints

- Configure `QueryConfig` with `ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")`.
- Keep `QueryOperator` unchanged and store it as the real `operator` field.
- Keep `field` optional: `field: str | None = None`.
- Preserve flat construction: `QueryConfig(field="phenotype", value="CD8", operation="eq", join="and", include=True)`.
- Also accept nested construction with either `operator=QueryOperator(...)` or `operator={...}`.
- Reject every input that mixes nested `operator` with any flat operator key (`value`, `operation`, `join`, or `include`), including a field-name value alias.
- Keep `to_dict()` and `model_dump()` flat; do not emit an `operator` wrapper in their output.
- Serialize operator state as flat `value`, `operation`, `join`, and `include` keys. `model_dump(mode="json")` returns enum values as strings; Python-mode output and `to_dict()` retain native enum values.
- Keep the simplified no-argument `to_dict()` API. Do not restore key-exclusion or `operators_as_strings` options; `to_dict()` omits `None` context fields and flattens `kwargs` metadata into its output.
- Preserve field-name value aliases, unknown mapping metadata in `kwargs`, existing actionable errors, and caller-input immutability.
- Preserve `from_inputs()` support for scalar inputs, field-to-value mappings, self-contained serialized mappings containing `field`, and existing-instance identity.
- Keep `QueryConfigSet` and `QueryConfigNormalizer` as dataclasses; do not broaden this into a collection-model refactor.
- Do not add unchecked update helpers or use `model_copy(update=...)`; reconstruct through validation.
- Preserve `QueryConfigSet.update_queries()` behavior that raises `AttributeError` for unknown keys.
- Preserve CRLF line endings in the two existing Python files.

## Input and Wire Contract

The following inputs are equivalent:

```python
flat = QueryConfig(
    field="phenotype",
    value=["CD8", "Treg"],
    operation="in",
    join="or",
    include=False,
)

nested_model = QueryConfig(
    field="phenotype",
    operator=QueryOperator(
        value=["CD8", "Treg"],
        operation="in",
        join="or",
        include=False,
    ),
)

nested_mapping = QueryConfig.model_validate(
    {
        "field": "phenotype",
        "operator": {
            "value": ["CD8", "Treg"],
            "operation": "in",
            "join": "or",
            "include": False,
        },
    }
)
```

Canonical serialization remains flat:

```python
{
    "field": "phenotype",
    "value": ["CD8", "Treg"],
    "operation": Operation.IN,
    "join": LogicalOperation.OR,
    "include": False,
}
```

`model_dump(mode="json")` emits `"in"` and `"or"` for the enum values.

---

### Task 1: Replace the QueryConfig dataclass with the nested Pydantic model

**Files:**

- Modify: `src/sidus/tools/elements/_query_config.py:1-160`
- Test: `tests/tools/elements/test__query_config.py:1-135`

**Interfaces:**

- Consumes: `QueryOperator(value, operation, join, include)` from `sidus.tools._operator`.
- Produces: frozen `QueryConfig(BaseModel)` with a real `operator: QueryOperator`, delegated `value`, flat/nested validation, `from_inputs()`, flat `model_dump()`, and compatible `to_dict()`.

- [ ] **Step 1: Add failing direct-construction and immutability tests**

Add focused tests proving the new model boundary:

```python
from pydantic import BaseModel, ValidationError

from sidus.tools._operator import LogicalOperation, Operation, QueryOperator


def test_is_frozen_pydantic_model():
    assert issubclass(QueryConfig, BaseModel)
    config = QueryConfig(field="phenotype", value="CD8")

    with pytest.raises(ValidationError, match="Instance is frozen"):
        config.field = "response"


def test_flat_input_builds_nested_operator():
    config = QueryConfig(
        field="phenotype",
        value=["CD8", "Treg"],
        operation="in",
        join="or",
        include=False,
    )

    assert config.value == ["CD8", "Treg"]
    assert config.operator == QueryOperator(
        value=["CD8", "Treg"],
        operation=Operation.IN,
        join=LogicalOperation.OR,
        include=False,
    )
```

Also prove that direct construction may omit `field`, and that
`QueryConfig.from_inputs(value={"field": "phenotype", ...})` reconstructs a
self-contained serialized mapping.

- [ ] **Step 2: Add failing nested-input and conflict tests**

```python
@pytest.mark.parametrize(
    "operator",
    [
        QueryOperator(value="CD8", operation="eq"),
        {"value": "CD8", "operation": "eq"},
    ],
)
def test_accepts_nested_operator(operator):
    config = QueryConfig(field="phenotype", operator=operator)

    assert config.value == "CD8"
    assert config.operator.operation == Operation.EQ


@pytest.mark.parametrize("flat_input", [
    {"value": "CD8"},
    {"operation": "eq"},
    {"join": "and"},
    {"include": True},
])
def test_rejects_mixed_nested_and_flat_operator_input(flat_input):
    with pytest.raises(ValidationError, match="cannot combine nested 'operator'"):
        QueryConfig(
            field="phenotype",
            operator={"value": "CD8"},
            **flat_input,
        )
```

Also retain matching/conflicting field-alias tests. Add one field-alias case
where `kwargs={"phenotype": "CD8"}` conflicts with nested `operator`.

- [ ] **Step 3: Run the new tests and observe the dataclass failures**

Run:

```bash
uv --cache-dir /private/tmp/sidus-query-config-uv-cache run pytest \
  tests/tools/elements/test__query_config.py::TestQueryConfig -q
```

Expected: the Pydantic inheritance, frozen assignment, and nested `operator` cases fail before implementation.

- [ ] **Step 4: Implement the frozen model and one normalization route**

Replace only `QueryConfig`; retain the later dataclasses. The implementation should follow this shape:

```python
class QueryConfig(BaseModel):
    """Represent one immutable, normalized table query specification."""

    FLAT_OPERATOR_KEYS: ClassVar[tuple[str, ...]] = (
        "value",
        "operation",
        "join",
        "include",
    )
    MIXED_OPERATOR_ERROR: ClassVar[str] = (
        "Query config for {field!r} cannot combine nested 'operator' with "
        "flat operator keys {keys!r}. Use one representation."
    )

    field: str | None = None
    operator: QueryOperator = Field(default_factory=QueryOperator)
    layer_name: str | None = None
    var_column: str | None = None
    table_name: str | None = None
    dtype: str | None = None
    instance_key: str | tuple[str, str] | None = None
    kwargs: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        revalidate_instances="always",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_operator_input(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data

        normalized = dict(data)
        field = normalized.get("field")
        kwargs = dict(normalized.get("kwargs", {}))
        flat = {
            key: normalized.pop(key)
            for key in cls.FLAT_OPERATOR_KEYS
            if key in normalized
        }

        if field in kwargs:
            alias = kwargs.pop(field)
            if flat.get("value") is not None and flat["value"] != alias:
                raise ValueError(
                    cls.VALUE_KEY_ERROR.format(
                        field=field,
                        value=flat["value"],
                        alias=alias,
                    )
                )
            flat["value"] = alias

        if "operator" in normalized and flat:
            raise ValueError(
                cls.MIXED_OPERATOR_ERROR.format(
                    field=field,
                    keys=sorted(flat),
                )
            )
        if "operator" not in normalized:
            normalized["operator"] = flat

        normalized["kwargs"] = kwargs
        return normalized

    @property
    def value(self) -> Any:
        """Return the normalized value owned by this config's operator."""
        return self.operator.value
```

Use `Field`, `BaseModel`, `ConfigDict`, `model_validator`, and `model_serializer` from Pydantic. Make defensive copies of caller mappings. Remove QueryConfig-only dataclass imports such as `InitVar` and `asdict`, but retain `dataclass` and `dataclass_field` for the collection classes.

- [ ] **Step 5: Preserve `from_inputs()` and unknown metadata routing**

Keep `_parse_dataclass_fields()` and use its new `extra=` argument so flat
operator keys are not accidentally moved into `kwargs`:

```python
@classmethod
def from_inputs(
    cls, field: str | None = None, value: Any | Self | Mapping | None = None
) -> Self:
    if isinstance(value, cls):
        return value
    if not isinstance(value, Mapping):
        return cls(field=field, value=value)

    parsed = _parse_dataclass_fields(
        cls,
        value,
        extra=cls.FLAT_OPERATOR_KEYS,
    )
    field, parsed = cls._resolve_value_key("field", field, parsed)
    return cls(field=field, **parsed)
```

Retain tests for field-name aliases, matching duplicate aliases, conflicting
aliases, unknown metadata, caller-mapping immutability, self-contained
serialized mappings, and existing-instance identity.

- [ ] **Step 6: Implement flat Pydantic and compatibility serialization**

Flatten the nested operator during Pydantic serialization:

```python
@model_serializer(mode="wrap")
def _serialize_flat(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
    serialized = handler(self)
    operator = serialized.pop("operator")
    return {**serialized, **operator}
```

Implement the simplified no-argument `to_dict()` on top of the flat Python-mode
model output. Omit `None` context fields, retain all operator fields including
defaults, pop `kwargs`, then flatten its metadata into the result:

```python
def to_dict(self) -> dict[str, Any]:
    out = self.model_dump(
        mode="python",
        exclude_none=True,
    )
    metadata = out.pop("kwargs", {})
    return {**out, **metadata}
```

Add exact assertions for `model_dump()`, `model_dump(mode="json")`, and
`to_dict()`, then round-trip the flat output through `QueryConfig.from_inputs()`.

- [ ] **Step 7: Prove nested instance revalidation**

Construct an unchecked invalid `QueryOperator`, embed it in an unchecked `QueryConfig`, and verify `QueryConfig.model_validate()` rejects it:

```python
def test_revalidates_unchecked_nested_operator():
    unchecked_operator = QueryOperator.model_construct(
        value=["CD8"],
        operation=Operation.EQ,
        join=LogicalOperation.AND,
        include=True,
    )
    unchecked_config = QueryConfig.model_construct(
        field="phenotype",
        operator=unchecked_operator,
        kwargs={},
    )

    with pytest.raises(ValidationError, match="require a scalar value"):
        QueryConfig.model_validate(unchecked_config)
```

- [ ] **Step 8: Run the QueryConfig and QueryOperator suites**

Run:

```bash
uv --cache-dir /private/tmp/sidus-query-config-uv-cache run pytest \
  tests/shared/utils/test__utils.py \
  tests/tools/test__operator.py \
  tests/tools/elements/test__query_config.py -q
```

Expected: all tests pass.

- [ ] **Step 9: Commit the model boundary**

```bash
git add src/sidus/tools/elements/_query_config.py \
  tests/tools/elements/test__query_config.py
git commit -m "refactor: make query config a pydantic model"
```

---

### Task 2: Preserve QueryConfigSet reconstruction and validated updates

**Files:**

- Modify: `src/sidus/tools/elements/_query_config.py:175-285`
- Test: `tests/tools/elements/test__query_config.py:135-230`

**Interfaces:**

- Consumes: flat and nested `QueryConfig` inputs from Task 1.
- Produces: unchanged `QueryConfigSet.parse()` input shapes and `update_queries()` behavior, including flat operator-key updates.

- [ ] **Step 1: Add failing serialized-set round-trip tests**

Cover both accepted wire inputs without mutating either mapping:

```python
@pytest.mark.parametrize("serialized_query", [
    {
        "field": "phenotype",
        "value": "CD8",
        "operation": "ne",
        "join": "or",
        "include": False,
    },
    {
        "field": "phenotype",
        "operator": {
            "value": "CD8",
            "operation": "ne",
            "join": "or",
            "include": False,
        },
    },
])
def test_parse_reconstructs_flat_and_nested_operator_queries(serialized_query):
    serialized = {"queries": [serialized_query]}
    expected = copy.deepcopy(serialized)

    out = QueryConfigSet.parse(serialized)

    assert out.queries[0].operator.operation == Operation.NE
    assert out.queries[0].operator.join == LogicalOperation.OR
    assert out.queries[0].operator.include is False
    assert serialized == expected
```

- [ ] **Step 2: Add failing flat operator update and unknown-key tests**

```python
def test_update_queries_revalidates_flat_operator_fields():
    config_set = QueryConfigSet.parse({"phenotype": "CD8"})

    out = config_set.update_queries("operation", "ne")

    assert out.queries[0].operator.operation == Operation.NE
    assert config_set.queries[0].operator.operation == Operation.EQ
```

Also assert that an unknown key raises
`AttributeError("QueryConfig has no attribute ...")`.

- [ ] **Step 3: Recognize model and flat operator update keys**

Keep reconstruction through `from_inputs()`, recognize model and flat operator
keys, and preserve the current unknown-key error:

```python
known_keys = set(QueryConfig.model_fields) | set(QueryConfig.FLAT_OPERATOR_KEYS)
if key not in known_keys:
    msg = f"QueryConfig has no attribute {key!r}."
    raise AttributeError(msg)

queries = [
    QueryConfig.from_inputs(value={**query.to_dict(), key: value})
    for query in self.queries
]
```

Do not mutate `QueryConfig`, its nested `QueryOperator`, or the original `QueryConfigSet`.

- [ ] **Step 4: Run collection and normalizer tests**

Run:

```bash
uv --cache-dir /private/tmp/sidus-query-config-uv-cache run pytest \
  tests/tools/elements/test__query_config.py -q
```

Expected: all QueryConfig, QueryConfigSet, and QueryConfigNormalizer tests pass.

- [ ] **Step 5: Commit collection compatibility**

```bash
git add src/sidus/tools/elements/_query_config.py \
  tests/tools/elements/test__query_config.py
git commit -m "test: preserve query config collection inputs"
```

---

### Task 3: Verify downstream filters and serialization consumers

**Files:**

- Modify only if a failing compatibility test proves necessary: `src/sidus/tools/_datafilters.py`
- Modify only if a failing compatibility test proves necessary: `src/sidus/tools/elements/_elements.py`
- Test: `tests/tools/elements/`
- Test: `tests/tools/handlers/`

**Interfaces:**

- Consumes: `query.value`, `query.operator`, `query.to_dict()`, and `QueryConfigSet.parse()`.
- Produces: unchanged filtering, representation, handler, and resolver behavior.

- [ ] **Step 1: Confirm existing callers use delegated APIs**

Verify that downstream code reads `query.value` and `query.operator` and reconstructs updates through `QueryConfig.from_inputs()`. Do not add compatibility shims unless a targeted test demonstrates a real break.

- [ ] **Step 2: Run focused downstream tests**

```bash
uv --cache-dir /private/tmp/sidus-query-config-uv-cache run pytest \
  tests/tools/elements \
  tests/tools/handlers \
  tests/tools/test__operator.py -q
```

Expected: all focused tests pass.

- [ ] **Step 3: Run formatting and static checks**

```bash
uv --cache-dir /private/tmp/sidus-query-config-uv-cache run ruff check \
  src/sidus/tools/elements/_query_config.py \
  tests/tools/elements/test__query_config.py
uv --cache-dir /private/tmp/sidus-query-config-uv-cache run ruff format --check \
  src/sidus/tools/elements/_query_config.py \
  tests/tools/elements/test__query_config.py
git -c core.whitespace=cr-at-eol diff --check
```

Expected: all checks pass and the two edited Python files retain CRLF line endings.

- [ ] **Step 4: Run the broader tools suite**

```bash
uv --cache-dir /private/tmp/sidus-query-config-uv-cache run pytest tests/tools -q
```

Expected: all tests pass. If the known SpaGCN/numba parallel-runtime warning remains environment-dependent, report it separately and confirm every operator, QueryConfig, element, and handler test passes.

- [ ] **Step 5: Review the final scope**

Confirm:

- `QueryConfig` is a frozen, revalidating Pydantic model.
- `QueryOperator` is its only operator-state source of truth.
- Flat and nested inputs normalize identically, but mixed input fails clearly.
- Pydantic and compatibility serialization remain flat and round-trip safely.
- `QueryConfigSet` and `QueryConfigNormalizer` remain dataclasses.
- `from_inputs()` retains self-contained serialized mapping support through
  `_parse_dataclass_fields(..., extra=QueryConfig.FLAT_OPERATOR_KEYS)`.
- `to_dict()` retains its simplified no-argument API.
- No unchecked update path, unrelated cleanup, or broad caller rewrite was introduced.

- [ ] **Step 6: Commit only proven integration adjustments**

If no downstream production adjustment was necessary, do not create an empty commit. Otherwise:

```bash
git add src/sidus/tools/_datafilters.py \
  src/sidus/tools/elements/_elements.py
git commit -m "fix: preserve query config consumers"
```
