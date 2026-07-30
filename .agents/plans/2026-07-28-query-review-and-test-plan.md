# Query Refactor Review and Test Coverage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Establish a correct, stable, behavior-tested interface for selecting and filtering AnnData data through `sidus.tools.query`, excluding Awkward Array filtering.

**Architecture:** Keep `QueryConfig` and `QueryConfigSet` as the normalization seam. Treat `groups` as predicates that resolve and reduce to one-dimensional join-axis masks, and treat `columns` as projections evaluated against that resolved state. Resolve each normalized query once into its explicit or unambiguous AnnData source location, adapt its values to the join axis, and require an explicit aggregator whenever a two-dimensional source cannot otherwise produce one value per join-axis entity. Preserve the existing `TablesHandler` interface while making `_query.py` own AnnData-specific resolution, filtering, projection, and aggregation behavior.

**Tech Stack:** Python 3.12, NumPy, pandas, SciPy sparse matrices, AnnData accessors, Pydantic, pytest, uv, Ruff, pylint.

## Global Constraints

- Awkward Array filtering and Awkward branching behavior are outside this plan.
- Tests must assert meaningful query, mask, selection, error, shape, and ordering behavior.
- Do not add tests asserting that a class is or is not a Pydantic class.
- Preserve sparse results and AnnData views unless a caller-facing result contract explicitly requires conversion.
- Use existing `AnnDataConfig` and `create_anndata()` test infrastructure.
- Use `uv run ...` for project-dependent Python commands.
- Preserve Windows CRLF line endings.
- Do not remove, delay, or make optional the SpatialData transform patch import.

---

## Review Record

### Review target

- Current `review-elements` implementation of:
  - `src/sidus/tools/query/_operator.py`
  - `src/sidus/tools/query/_query.py`
  - `src/sidus/tools/query/_query_config.py`
- Construction context:
  - `src/sidus/tools/elements/`
- Consumption context:
  - `src/sidus/tools/handlers/_annotated.py`
  - `src/sidus/tools/handlers/_tables.py`
- Historical comparison begins at the parent of commit `f155029`, where the query subpackage was created.

### Standards sources

- Repository `AGENTS.md`
- `sidus-python-conventions`
- `sidus-pytest-conventions`
- `scientific-python-review`
- `codebase-design`
- `python-anti-patterns`

### Specification source

The user-provided goal is the specification source: request data easily from AnnData for downstream plotting and analysis, centralize the behavior in this subpackage, add meaningful coverage, and exclude Awkward Array filtering.

### Validation run

- `uv run pytest tests/tools/query -q`: 62 passed.
- `.venv/bin/ruff check src/sidus/tools/query tests/tools/query`: passed.
- `.venv/bin/pylint src/sidus/tools/query tests/tools/query`: 10.00/10; pylint could not write its user cache in the sandbox.
- Direct probes covered pandas operators, dense and sparse `X`, named layers, `obsm`, `varm`, obs and var metadata, cross-axis selection, multiple columns, initial masks, logical joins, and `is_table_valid()`.

### Coverage limits

- No Awkward Array behavior was assessed as a review finding.
- No full plotting workflow or whole-suite regression run was performed.
- The existing tests cover normalization and NumPy scalar comparisons but do not cover `_query.py`.

## Findings

### Standards findings

#### High — pandas operators silently return incorrect masks or raise

**Location:** `src/sidus/tools/query/_operator.py:203-209`

**Problem and evidence:** `_eval_pandas_op()` calls bound Series methods as `method(values, self.value)`. Scalar `eq`, `ne`, and ordering operations compare the Series with itself, producing incorrect masks such as all `True` for equality. `isin` receives too many arguments, and `between` receives incompatible positional arguments.

**Impact:** A valid pandas query can silently select the wrong observations, which can propagate incorrect groups into plots or analyses.

**Action:** Dispatch pandas operations with their actual contracts: scalar methods receive only `self.value`, `isin` receives the collection, `not_in` negates `isin`, and `between` receives lower and upper bounds.

#### High — cross-axis selection indexes the wrong matrix dimension

**Location:** `src/sidus/tools/query/_query.py:229-233` and `src/sidus/tools/query/_query.py:347-350`

**Problem and evidence:** A var-derived mask is applied to matrix rows when `axis="obs"`, while an obs-derived mask is applied to matrix columns when `axis="var"`. Direct probes with `n_obs != n_vars` raise boolean-index length errors in both directions.

**Impact:** The central behavior needed to select expression data from var metadata, or the symmetric obs-to-var case, does not work except when dimensions accidentally match.

**Action:** Distinguish the source axis from the requested join axis. Adapt each group predicate to a one-dimensional mask aligned to the join axis: aligned metadata evaluates directly, while a matrix predicate selects exactly one opposite-axis member or uses an explicit aggregator. Apply the final join-axis mask to rows for `axis="obs"` and columns for `axis="var"`.

#### High — filter mask state is split between two incompatible sources

**Location:** `src/sidus/tools/query/_query.py:369-390` and `src/sidus/tools/query/_query.py:442-454`

**Problem and evidence:** The constructor `mask` is passed into `_AnnDataSelector`, where it slices the table, but it is not retained as the accumulator used by `get_group_masks()`. With no groups, the constructor mask is returned as `None`; with groups, query masks have the sliced length while the accumulator has the original length, causing broadcasting errors.

**Impact:** Pre-filtering, including masks supplied by handlers, is either discarded or makes filtering fail.

**Action:** Give `TablesFilter` one authoritative initial mask. Validate it once, combine query masks at full axis length, and apply it once when returning the final mask or slicing data.

#### High — var-axis filtering allocates and labels obs-axis masks

**Location:** `src/sidus/tools/query/_query.py:392-435` and `src/sidus/tools/query/_query.py:451-455`

**Problem and evidence:** `TablesFilter` always initializes `np.ones(self.table.n_obs)` and always returns a Series indexed by `table.obs.index`, even when `axis="var"` or the query resolves in `.var`. Var queries therefore broadcast a length-`n_vars` mask against a length-`n_obs` accumulator.

**Impact:** The advertised symmetric axis behavior is not implemented and can return mislabeled masks or fail.

**Action:** Resolve and validate the join axis before allocating a mask. Allocate from `n_obs`/`obs_names` or `n_vars`/`var_names` consistently. Permit predicates from different storage locations only when each can resolve to a one-dimensional mask on that same join axis.

#### High — multi-query selection reuses the first target and flattens aligned columns

**Location:** `src/sidus/tools/query/_query.py:334-353`

**Problem and evidence:** The loop overwrites `table_key`, so later queries reuse the first query’s location instead of resolving independently. Multiple same-axis metadata fields are joined with `np.concatenate(..., axis=0)`, producing length `n_queries * n_axis` rather than an aligned `(n_axis, n_queries)` result. A mixed obs/var request can therefore raise a misleading key error.

**Impact:** Multi-column annotation assignment and downstream plotting receive corrupted shapes or fail based on query order.

**Action:** Resolve a local target for each query. Column-stack compatible 1-D results in request order, concatenate compatible matrices along the non-entity dimension, and reject incompatible mixed result families explicitly.

#### Medium — the representation resolver accepts `"X"` but accesses it as a layer

**Location:** `src/sidus/tools/query/_query.py:212-227`

**Problem and evidence:** `get_representation_acc_ref()` classifies `"X"` as `A.layers`, then `_get_representation()` evaluates `A.layers["X"]`, which raises `KeyError` unless a real layer happens to be named `"X"`.

**Impact:** A documented/common alias for the primary matrix fails while `None` succeeds.

**Action:** Normalize `None` and `"X"` to the primary `X` accessor key before access. Raise an actionable `ValueError` for an unknown representation and list available layer/obsm/varm keys.

#### Medium — valid sparse matrices, views, and single-column matrices are rejected

**Location:** `src/sidus/tools/query/_query.py:156-170`

**Problem and evidence:** `_validate_x()` raises for every SciPy sparse matrix, every NumPy view, and every array whose last dimension is one. These are all valid and common AnnData representations.

**Impact:** Cross-axis selection rejects common scientific inputs and pressures callers toward unnecessary copies or densification.

**Action:** Remove `_validate_x()`. Validate only dimensional compatibility and mask length. Preserve sparse formats and array views; normalize COO only if an actual slicing operation requires a subscriptable format.

#### Medium — `is_table_valid()` contradicts its documented non-AnnData behavior

**Location:** `src/sidus/tools/query/_query_config.py:282-300`

**Problem and evidence:** The early-return condition handles only `element_id is not None`, `table is None`, and non-AnnData simultaneously. Other `None` or non-AnnData inputs reach `get_sidus_keys()` and raise `TypeError`, despite the docstring stating that non-AnnData annotated elements are valid for compatibility.

**Impact:** Element resolution can fail based on whether an element ID was supplied rather than the documented table contract.

**Action:** Make the non-AnnData policy explicit in one guard and cover `None`, non-AnnData elements, empty query sets, all-resolved queries, and any-missing queries as behavior.

### Specification findings

#### High — `var_column` does not select features by alternate identifiers

**Location:** `src/sidus/tools/query/_query_config.py:112-133` and `src/sidus/tools/query/_query.py:246-250`

**Problem and evidence:** A query such as `field="ENSG..."`, `var_column="gene_ids"` cannot resolve unless the field itself is a var column. The `A.var` match branch also checks `field` before `var_column`, so the alternate-identifier route is unreachable for the common input shape. The pre-refactor selector used `var_column` as an index for feature lookup.

**Impact:** Requests for expression features by gene ID or another var annotation fail, which is central to the stated var-axis use case.

**Action:** Define `var_column` as an alternate feature identifier used when a matrix-backed query needs to select a feature. Resolve matching var rows, validate missing and duplicate identifiers, and use the position to produce join-axis-aligned values from the chosen matrix representation. Prefer the more general `table_key` source-location contract for new callers while retaining `var_column` as feature-identifier metadata.

#### Medium — logical expression semantics are implicit and XOR is incorrect

**Location:** `src/sidus/tools/query/_query.py:412-433`

**Problem and evidence:** The accumulator splitting implements undocumented precedence. A first `OR` query begins from an all-true mask and becomes a no-op. XOR branches reuse the prior mask, so expressions such as `A XOR B AND C` do not match a consistent left-to-right or precedence-based interpretation.

**Impact:** Valid-looking query sequences can produce surprising masks with no interface-level explanation.

**Action:** Adopt one explicit rule. The recommended initial contract is an ordered left fold: the first active query seeds the accumulator and each later query’s `join` combines its mask with the accumulator. More complex precedence should use explicit nested groups rather than implicit mask bookkeeping.

#### Medium — result types and shapes are not stable enough for downstream callers

**Location:** `src/sidus/tools/query/_query.py:224-283` and `src/sidus/tools/query/_query.py:334-353`

**Problem and evidence:** Declared return types omit values actually returned by AnnData accessors, including pandas extension arrays and SciPy sparse matrices. Single and multiple query results also follow different ad hoc concatenation rules.

**Impact:** `AnnotatedHandler` and plotting code must know AnnData accessor internals and can fail when a dtype or query count changes.

**Action:** Document and test a compact output contract:

- one metadata field returns a labeled Series or a one-dimensional NumPy array;
- multiple metadata fields return a DataFrame or a two-dimensional array with one row per selected entity;
- matrix selections preserve two dimensions and sparse storage;
- incompatible mixed projections raise a clear error rather than flattening.

### Finding counts

- Standards: 5 High, 3 Medium.
- Specification: 1 High, 2 Medium.
- Highest Standards risk: cross-axis selection applies masks to the wrong matrix dimension.
- Highest Specification risk: alternate var identifiers cannot select expression features.

## Design Comparison

### Recommended: resolve, reduce, then select

Retain the existing external classes for compatibility, but replace repeated accessor inference with one private resolved-query module.

Data flow:

1. Normalize user inputs into `QueryConfigSet`.
2. Resolve every query once into its AnnData source location, using `table_key` when supplied and otherwise requiring an unambiguous field match.
3. Adapt every active group query to one value per entity on the declared join axis. A two-dimensional source may select one opposite-axis member directly; multiple members require an explicit aggregator.
4. Apply operators and reduce all group masks on the single join axis with explicit join semantics.
5. Resolve `columns` as projections, then execute them against the group-resolved state. When a column has an aggregator, the input `axis` explicitly names the dimension to collapse; the result is aligned to the opposite axis.
6. Assemble compatible outputs in request order under one documented shape/type contract.

This creates a deep module: callers learn `get_group_masks()` and `select_from_queries()`, while source lookup, ambiguity handling, join-axis adaptation, projection, aggregation, sparse preservation, and output assembly remain local.

Suggested private resolution types:

```python
type TableKey = Literal["obs", "var", "X", "layers", "obsm", "varm"]


@dataclass(frozen=True)
class _ResolvedPredicate:
    query: QueryConfig
    table_key: TableKey
    source_axis: Literal["obs", "var"] | None
    join_axis: Literal["obs", "var"]
    key: str | None
    aggregator: Aggregator | None = None


@dataclass(frozen=True)
class _ResolvedProjection:
    query: QueryConfig
    table_key: TableKey
    source_axis: Literal["obs", "var"] | None
    key: str | None
    result_axis: Literal["obs", "var"] | None
    aggregator: Aggregator | None = None
```

Trade-offs:

- Moderate internal rewrite.
- Best locality and easiest exhaustive testing.
- Makes the group-to-mask and state-to-projection crossover explicit.
- Enables one-time join-axis slicing and sparse-preserving execution.
- Preserves `TablesHandler` and element configuration interfaces.

### Alternative: repair the current branching in place

Fix pandas dispatch, mask lengths, cross-axis indexing, local `table_key` resolution, `"X"` normalization, and result stacking without introducing a resolved target.

Trade-offs:

- Smallest diff.
- Fastest path to passing tests.
- Leaves target inference duplicated between config, selector, and filter.
- Makes later var-column, obsm, varm, and sparse behavior harder to reason about.

### Alternative: return AnnData views as the primary selection result

Resolve groups first, return the corresponding selected AnnData view, and let callers project `.X`, layers, obs, or var values from that post-group state.

Trade-offs:

- Best label preservation and natural sparse/view behavior.
- Very small selection implementation because it ends after group-mask application and deliberately defers projection.
- Largest downstream interface change because current callers expect arrays or Series.
- Plotting callers would need an additional projection step.

## Draft Behavioral Decisions

These decisions make the implementation and tests deterministic:

- `axis` on a group request names the join/filter axis. Every active group predicate must produce exactly one boolean value per entity on that axis.
- The same input `axis` names the reduction dimension for column aggregation. With `axis="obs"`, aggregate across selected observations and return a var-aligned result; with `axis="var"`, aggregate across selected variables and return an obs-aligned result.
- `table_key` names the AnnData storage family (`obs`, `var`, `X`, `layers`, `obsm`, or `varm`). Existing keys such as `layer_name` identify an item within a keyed mapping. `table_key` is optional only when the field resolves to one unique location.
- If a field name is present in multiple locations and `table_key` is omitted, resolution raises an error that asks the caller to provide `table_key`.
- Source axis and join axis are separate concepts. Obs/var metadata aligned to the join axis evaluates directly.
- A two-dimensional `X` or layer group predicate may select exactly one opposite-axis member and thereby produce a join-axis vector.
- `field=None` with `table_key="X"` or `"layers"` denotes the full representation. In group context it requires an aggregator unless the opposite axis has length one; in column context it may project the full selected matrix.
- If a group predicate selects the full representation or multiple opposite-axis members, an explicit aggregator is required before its operator can be evaluated; the resolver never guesses how to collapse them.
- `groups` only resolve state: they evaluate operators and reduce their masks on the join axis.
- `columns` only describe projections from that resolved state. `TablesSelector` does not accept or own a pre-applied group mask.
- The projection executor applies the resolved group mask and requested column selection, then applies a column aggregator along the input `axis`. It never infers the aggregation orientation from the source shape or desired result.
- No materialized two-dimensional element mask is required for the initial scope. Non-separable entry-wise predicates remain unsupported.
- Obs join masks index matrix rows; var join masks index matrix columns.
- Matrix results remain in AnnData `(obs, var)` orientation unless an explicit aggregator collapses one axis.
- The first active filter seeds the logical accumulator; its `join` value has no effect.
- Later filters are joined left-to-right in request order.
- A flat `QueryConfigSet` does not imply parentheses or operator precedence. The full form `(A AND B) OR (C AND D)` requires a future explicit expression/clause structure; until then, callers should precompute a named column for that compound state rather than relying on a misleading flat sequence.
- `None` and `"*"` are no-op values and do not alter an existing mask.
- `None` and `"X"` both select `AnnData.X`.
- Matrix output remains two-dimensional, including a single selected feature.
- Multiple one-dimensional metadata projections are aligned as columns in request order.
- Mixed metadata and matrix projections in one call raise a descriptive `ValueError`.
- Missing or duplicate `var_column` identifiers raise descriptive errors.
- The initial aggregator vocabulary is deliberately small: support `mean` first because it covers both the proposed multi-feature predicate and average-expression projection. Add reducers such as `any` or `all` only after defining whether they reduce raw values or post-operator booleans. Unsupported aggregators raise rather than silently coercing behavior.

---

## Task 1: Complete operator behavior across NumPy and pandas

**Files:**

- Modify: `tests/tools/query/test__operator.py`
- Modify: `src/sidus/tools/query/_operator.py`

**Interfaces:**

- Consumes: `QueryOperator(value, operation, join, include)`
- Produces: `QueryOperator.apply(values)` with equivalent masks for NumPy arrays and pandas Series; `QueryOperator.apply_join(values, other)` with AND/OR/XOR behavior.

- [ ] **Step 1: Add the failing cross-container operation matrix**

Add parameterized tests covering all implemented operations for both NumPy and pandas, using exact expected masks:

```python
@pytest.mark.parametrize("container", [np.array, pd.Series], ids=["numpy", "pandas"])
@pytest.mark.parametrize(
    ("operation", "value", "expected"),
    [
        ("eq", 2, [False, True, False]),
        ("ne", 2, [True, False, True]),
        ("gt", 2, [False, False, True]),
        ("ge", 2, [False, True, True]),
        ("lt", 2, [True, False, False]),
        ("le", 2, [True, True, False]),
        ("in", [1, 3], [True, False, True]),
        ("not_in", [1, 3], [False, True, False]),
        ("between", [1, 2], [True, True, False]),
    ],
)
def test_apply_returns_equivalent_mask_for_supported_containers(
    container, operation, value, expected
):
    """Every supported operation has the same value semantics across containers."""
    out = QueryOperator(value=value, operation=operation).apply(container([1, 2, 3]))
    np.testing.assert_array_equal(np.asarray(out), expected)
```

Import pandas in the test module.

- [ ] **Step 2: Run the focused test and verify the pandas cases fail**

Run:

```bash
uv run pytest tests/tools/query/test__operator.py::TestQueryOperatorApply -q
```

Expected: pandas scalar cases return incorrect masks; pandas `in` and `between` raise.

- [ ] **Step 3: Correct pandas operation dispatch**

Use explicit contracts instead of passing the Series back into its own bound method:

```python
def _eval_pandas_op(self, values: pd.Series) -> pd.Series:
    if self.is_noop():
        return pd.Series(True, index=values.index)
    if self.operation == Operation.IN:
        return values.isin(self.value)
    if self.operation == Operation.NOT_IN:
        return ~values.isin(self.value)
    if self.operation == Operation.BETWEEN:
        lower, upper = self.value
        return values.between(lower, upper, inclusive="both")
    return getattr(values, self.operation.value)(self.value)
```

- [ ] **Step 4: Add complement, no-op, index, and validation behavior**

Add tests that:

- `include=False` is the exact complement for every implemented operation;
- `None` and `"*"` return all-true masks with the original Series index;
- explicit `NE` with a multi-value sequence raises instead of broadcasting;
- `BETWEEN` is inclusive and rejects wrong length/non-numeric bounds;
- the input container and query value are unchanged after `apply()`;
- `AND`, `OR`, and `XOR` return exact masks through `apply_join()`.

Representative complement test:

```python
def test_apply_returns_complement_when_include_is_false():
    """Exclude queries invert the complete matching mask."""
    values = pd.Series([1, 2, 3], index=["a", "b", "c"])
    included = QueryOperator(value=[1, 3], operation="in").apply(values)
    excluded = QueryOperator(value=[1, 3], operation="in", include=False).apply(values)
    pd.testing.assert_series_equal(excluded, ~included)
```

- [ ] **Step 5: Run operator tests**

Run:

```bash
uv run pytest tests/tools/query/test__operator.py -q
```

Expected: all operator tests pass.

- [ ] **Step 6: Commit the operator behavior**

```bash
git add src/sidus/tools/query/_operator.py tests/tools/query/test__operator.py
git commit -m "test: define query operator behavior"
```

## Task 2: Build a representative AnnData query fixture and cover projection resolution

**Files:**

- Modify: `tests/conftest.py`
- Create: `tests/tools/query/test__query.py`
- Modify: `src/sidus/tools/query/_query.py`

**Interfaces:**

- Consumes: existing `AnnDataConfig` and `create_anndata()`
- Produces: `query_table` with unequal obs/var lengths, distinctive dense data, a sparse variant, deliberately ambiguous field names, obs/var metadata, a named layer, obsm, and varm.

- [ ] **Step 1: Add the reusable query fixture**

Build from the existing factory, then assign deterministic representations:

```python
import numpy as np
from anndata import AnnData

from tests._factories import AnnDataConfig, create_anndata


@pytest.fixture
def query_table() -> AnnData:
    """Create a small labeled table that exposes axis and ordering defects."""
    config = AnnDataConfig(
        n_cells=4,
        obs_cols={
            "group": ["A", "B", "A", "C"],
            "pathology": ["tumor", "normal", "TME", "tumor"],
            "score": [1, 2, 3, 4],
            "shared": ["obs_1", "obs_2", "obs_3", "obs_4"],
        },
        var_cols={
            "feature_type": ["rna", "protein", "rna"],
            "gene_id": ["ENSG1", "AB1", "ENSG2"],
            "shared": ["var_1", "var_2", "var_3"],
        },
        var_ids=("PDL1", "PD1", "control"),
    )
    table = create_anndata(config)
    table.X = np.arange(12).reshape(4, 3)
    table.layers["raw"] = np.arange(100, 112).reshape(4, 3)
    table.obsm["embedding"] = np.arange(8).reshape(4, 2)
    table.varm["loadings"] = np.arange(6).reshape(3, 2)
    return table
```

- [ ] **Step 2: Add failing direct projection tests**

Cover:

- no queries return `None`;
- one obs field on `axis="obs"` returns four aligned values;
- one var field on `axis="var"` returns three aligned values;
- no field selects `X`;
- `layer_name=None` and `layer_name="X"` select the same primary matrix;
- `layer_name="raw"` selects the named layer;
- invalid layer names raise `ValueError` with available keys.

These tests exercise unfiltered projection behavior only. A group mask is supplied later to the projection executor, not to `TablesSelector`.

Representative `"X"` test:

```python
def test_select_from_queries_treats_x_alias_as_primary_matrix(query_table):
    """The explicit X alias and default representation select the same data."""
    expected = np.asarray(query_table.X)
    default = TablesSelector(query_table, layer_name=None).select_from_queries()
    explicit = TablesSelector(query_table, layer_name="X").select_from_queries()
    np.testing.assert_array_equal(default, expected)
    np.testing.assert_array_equal(explicit, expected)
```

- [ ] **Step 3: Run the direct projection tests and verify the X alias fails**

Run:

```bash
uv run pytest tests/tools/query/test__query.py -k "projection or x_alias or layer" -q
```

Expected: the explicit `"X"` case fails with `KeyError`; direct compatible projections pass.

- [ ] **Step 4: Normalize representation access and errors**

Normalize primary matrix aliases before building an accessor:

```python
def _get_representation(self, query: QueryConfig):
    if query.layer_name in (None, "X"):
        return self._adata.X
    if query.layer_name in self.table.layers:
        return self._adata.layers[query.layer_name]
    if query.layer_name in self.table.obsm:
        return self._adata.obsm[query.layer_name]
    if query.layer_name in self.table.varm:
        return self._adata.varm[query.layer_name]
    msg = (
        f"Representation {query.layer_name!r} was not found. "
        f"layers={list(self.table.layers)}, obsm={list(self.table.obsm)}, "
        f"varm={list(self.table.varm)}."
    )
    raise ValueError(msg)
```

Remove `_validate_x()` and replace it with axis/mask compatibility checks at slicing time.

- [ ] **Step 5: Run direct projection tests**

Run:

```bash
uv run pytest tests/tools/query/test__query.py -k "projection or x_alias or layer" -q
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit direct selection coverage**

```bash
git add src/sidus/tools/query/_query.py tests/conftest.py tests/tools/query/test__query.py
git commit -m "test: cover AnnData query projections"
```

## Task 3: Resolve source locations and adapt predicates to one join axis

**Files:**

- Modify: `src/sidus/tools/query/_query_config.py`
- Modify: `src/sidus/tools/query/_query.py`
- Modify: `tests/tools/query/test__query_config.py`
- Modify: `tests/tools/query/test__query.py`

**Interfaces:**

- Consumes: `QueryConfig.table_key`, `QueryConfig.field`, optional `var_column`, optional `aggregator`, and the requested join `axis`.
- Produces: one resolved source per query and one join-axis-aligned value vector for every group predicate.

- [ ] **Step 1: Add meaningful `table_key` normalization and ambiguity tests**

Cover:

- `table_key="obs"` and `table_key="var"` survive mapping, model, and `QueryConfigSet` normalization;
- an unambiguous field resolves without `table_key`;
- a field present in both `obs` and `var` raises an error that names both locations and asks for `table_key`;
- an explicit `table_key` resolves the intended field;
- a `table_key` that does not contain the requested field raises with both values.

Do not test whether `QueryConfig` is a Pydantic class.

- [ ] **Step 2: Add failing join-axis predicate tests**

Use an observation join axis and test the intended expression components separately:

```python
def test_obs_metadata_predicate_resolves_to_obs_mask(query_table):
    """Aligned metadata evaluates directly on the observation join axis."""
    groups = QueryConfig(
        field="pathology",
        table_key="obs",
        value="tumor",
    )
    out, _ = TablesFilter(query_table, groups=groups, axis="obs").get_group_masks()
    np.testing.assert_array_equal(out, [True, False, False, True])


def test_single_feature_expression_predicate_resolves_to_obs_mask(query_table):
    """One selected feature turns matrix values into an obs-aligned predicate."""
    groups = QueryConfig(
        field="PDL1",
        table_key="X",
        value=2,
        operation="gt",
    )
    out, _ = TablesFilter(query_table, groups=groups, axis="obs").get_group_masks()
    np.testing.assert_array_equal(out, np.asarray(query_table[:, "PDL1"].X).ravel() > 2)
```

Add the symmetric `axis="var"` case where one selected observation produces a var-aligned vector.

- [ ] **Step 3: Add aggregation-boundary tests**

Cover:

- selecting the full `X` representation for an obs predicate without `aggregator` raises a descriptive error;
- `aggregator="mean"` reduces the full representation to one numeric value per observation before the comparison operator;
- an unknown aggregator raises and lists supported values;
- aggregation returns exactly the join-axis length.

The key ordering is explicit: select source values, collapse dimensions other than the join axis when required, then apply the query operator.

- [ ] **Step 4: Run source-resolution and predicate tests to expose current failures**

Run:

```bash
uv run pytest tests/tools/query/test__query_config.py tests/tools/query/test__query.py -k "table_key or ambiguous or join_axis or aggregator" -q
```

Expected: `table_key` is unavailable, ambiguous fields are guessed, and matrix-backed predicates do not reliably produce join-axis masks.

- [ ] **Step 5: Add the resolved-predicate seam**

Define a private `_ResolvedPredicate` that records:

- the normalized query;
- the resolved AnnData storage location;
- its source axis, if it has one;
- the declared join axis;
- the resolved field/representation key;
- the aggregator, if required.

Resolution rules:

- use `table_key` exactly when supplied;
- otherwise search supported locations and accept exactly one match;
- raise on zero matches or more than one match;
- treat `None` and `"X"` as the primary matrix;
- resolve every query independently;
- preserve `var_column` as alternate feature-identifier lookup, including missing and duplicate checks.

- [ ] **Step 6: Implement one join-axis adapter**

The adapter must:

- return aligned obs or var metadata unchanged;
- select one opposite-axis member from `X`/layers and return a one-dimensional vector;
- collapse multiple opposite-axis members only through the explicit aggregator;
- validate output length against `n_obs` or `n_vars`;
- preserve sparse storage until a one-dimensional operator input is required;
- reject non-separable entry-wise predicates rather than materializing a two-dimensional element mask.

- [ ] **Step 7: Run source-resolution and predicate tests**

Run:

```bash
uv run pytest tests/tools/query/test__query_config.py tests/tools/query/test__query.py -k "table_key or ambiguous or join_axis or aggregator or var_column or sparse" -q
```

Expected: all selected tests pass.

- [ ] **Step 8: Commit target resolution**

```bash
git add src/sidus/tools/query/_query_config.py src/sidus/tools/query/_query.py tests/tools/query/test__query_config.py tests/tools/query/test__query.py
git commit -m "refactor: resolve query predicates to join axis"
```

## Task 4: Define stable multi-query result assembly

**Files:**

- Modify: `src/sidus/tools/query/_query.py`
- Modify: `tests/tools/query/test__query.py`

**Interfaces:**

- Consumes: ordered independently resolved column projections plus the state resolved by groups.
- Produces: aligned one- or two-dimensional outputs with stable ordering; descriptive errors for incompatible projections. Result alignment comes from each resolved projection, not from the group join axis.

- [ ] **Step 1: Add failing multiple-metadata tests**

```python
def test_select_from_queries_column_stacks_metadata_in_request_order(query_table):
    """Multiple metadata fields preserve entity alignment and request order."""
    out = TablesSelector(query_table, column=["group", "score"], axis="obs").select_from_queries()
    assert out.shape == (4, 2)
    np.testing.assert_array_equal(np.asarray(out)[:, 0], ["A", "B", "A", "C"])
    np.testing.assert_array_equal(np.asarray(out)[:, 1], [1, 2, 3, 4])
```

Add:

- two var metadata fields on `axis="var"`;
- two matrix-backed column projections whose resolved result axes are concatenated in request order;
- a mixed obs metadata plus matrix projection that raises `ValueError` with both field names;
- reversed query order to prove each target is independently resolved.
- selected-cell mean expression from `X`, where an obs join mask is collapsed and the result is aligned to vars.
- the symmetric `axis="var"` mean over selected variables, with a result aligned to observations.

- [ ] **Step 2: Run multi-query tests and verify flattening/key reuse failures**

Run:

```bash
uv run pytest tests/tools/query/test__query.py -k "multiple or request_order or mixed_projection" -q
```

Expected: metadata is flattened and mixed locations reuse the first key.

- [ ] **Step 3: Assemble by result family**

Implement one assembly helper:

```python
def _assemble_results(self, resolved_results):
    if len(resolved_results) == 1:
        return resolved_results[0][1]
    arrays = [np.asarray(result) for _, result in resolved_results]
    if all(array.ndim == 1 for array in arrays):
        return np.column_stack(arrays)
    if all(array.ndim == 2 for array in arrays):
        result_axes = {resolved.result_axis for resolved, _ in resolved_results}
        if len(result_axes) != 1:
            fields = [resolved.query.field for resolved, _ in resolved_results]
            raise ValueError(f"Cannot combine projections with different result axes: {fields!r}.")
        concatenate_axis = 1 if result_axes == {"obs"} else 0
        return np.concatenate(arrays, axis=concatenate_axis)
    fields = [resolved.query.field for resolved, _ in resolved_results]
    raise ValueError(f"Cannot combine mixed query projections for fields {fields!r}.")
```

Use SciPy `hstack`/`vstack` when any compatible matrix result is sparse.

Keep mask application outside `TablesSelector`: the projection executor receives the resolved group state, applies it once to the appropriate AnnData dimension, and then executes the resolved projection and optional projection aggregator.
For an aggregated projection, compute the numerical reduction axis directly from the input `axis`: AnnData dimension `0` for `"obs"` and dimension `1` for `"var"`. Record the opposite axis as `result_axis`.

- [ ] **Step 4: Run multi-query tests**

Run:

```bash
uv run pytest tests/tools/query/test__query.py -k "multiple or request_order or mixed_projection" -q
```

Expected: all selected tests pass.

- [ ] **Step 5: Commit result assembly**

```bash
git add src/sidus/tools/query/_query.py tests/tools/query/test__query.py
git commit -m "fix: preserve query result alignment"
```

## Task 5: Define filter-mask and logical-join behavior

**Files:**

- Modify: `src/sidus/tools/query/_query.py`
- Modify: `tests/tools/query/test__query.py`

**Interfaces:**

- Consumes: `TablesFilter(table, groups, mask, axis, sampleid)` and ordered `QueryConfigSet`.
- Produces: one boolean mask aligned to the requested axis plus the existing Awkward return slot, without implementing Awkward behavior.

- [ ] **Step 1: Add failing authoritative-mask tests**

Cover:

- no groups return the constructor mask unchanged;
- one group intersects with the constructor mask;
- the input mask is not mutated;
- wrong mask length raises with expected and actual lengths;
- sample ID filtering intersects with an obs mask;
- `axis="var"` allocates a var-length mask and var index;
- predicates from different storage locations can join when each resolves to the same join-axis length;
- predicates that cannot resolve to the declared join axis raise before logical reduction.

Representative test:

```python
def test_get_group_masks_combines_constructor_mask_once(query_table):
    """The initial mask remains authoritative through query evaluation."""
    initial = np.array([True, False, True, False])
    before = initial.copy()
    out, awkward = TablesFilter(
        query_table,
        groups={"score": {"value": 1, "operation": "gt"}},
        mask=initial,
    ).get_group_masks()
    np.testing.assert_array_equal(out, [False, False, True, False])
    np.testing.assert_array_equal(initial, before)
    assert awkward is None
```

- [ ] **Step 2: Run mask-state tests and verify lost/broadcasting behavior**

Run:

```bash
uv run pytest tests/tools/query/test__query.py -k "group_masks or constructor_mask or mask_length" -q
```

Expected: no-group mask loss and grouped-mask broadcasting failures.

- [ ] **Step 3: Store and validate one initial mask**

Normalize the constructor mask once:

```python
size = self.table.n_obs if self.axis == "obs" else self.table.n_vars
index = self.table.obs_names if self.axis == "obs" else self.table.var_names
self._initial_mask = _normalize_mask(mask, size=size, index=index)
```

Do not also slice `_AnnDataSelector` before operator evaluation. Apply the final mask once.

- [ ] **Step 4: Add the operator/filter decision matrix**

Parameterize exact masks for:

- equality and inequality;
- all numeric comparisons;
- `IN`, `NOT_IN`, and inclusive `BETWEEN`;
- `include=False`;
- no-op queries;
- categorical and numeric columns;
- missing values under the chosen complement semantics.

- [ ] **Step 5: Add explicit ordered-join tests**

Test:

- the first active query seeds the accumulator regardless of its join value;
- `A AND B`;
- `A OR B`;
- `A XOR B`;
- `A OR B AND C` follows the documented left-to-right rule;
- no-op entries do not change the accumulator.
- each predicate and each `AND` clause from the representative obs-metadata/expression example resolves to an obs-aligned mask;
- a flat sequence is not documented or tested as equivalent to the parenthesized expression `(A AND B) OR (C AND D)`.

Representative test:

```python
def test_get_group_masks_combines_queries_left_to_right(query_table):
    """Each later query joins its mask to the accumulated result in request order."""
    groups = [
        {"field": "group", "value": "A"},
        {"field": "score", "value": 2, "operation": "gt", "join": "or"},
        {"field": "score", "value": 4, "operation": "lt", "join": "and"},
    ]
    out, _ = TablesFilter(query_table, groups=groups).get_group_masks()
    np.testing.assert_array_equal(out, [True, False, True, False])
```

- [ ] **Step 6: Replace split-mask precedence bookkeeping with one fold**

```python
accumulator = None
for query in active_queries:
    current = np.asarray(query.operator.apply(selector.select(query)), dtype=bool)
    if accumulator is None:
        accumulator = current.copy()
        continue
    accumulator = query.operator.apply_join(current, accumulator)
if self._initial_mask is None:
    return accumulator
if accumulator is None:
    return self._initial_mask.copy()
return np.logical_and(self._initial_mask, accumulator)
```

Validate that every active query resolves on `self.axis` before reduction.
The selector used by this fold returns join-axis values; it does not slice the AnnData object or perform column projection.

- [ ] **Step 7: Run filter tests**

Run:

```bash
uv run pytest tests/tools/query/test__query.py -k "filter or group_masks or join" -q
```

Expected: all selected tests pass.

- [ ] **Step 8: Commit filter behavior**

```bash
git add src/sidus/tools/query/_query.py tests/tools/query/test__query.py
git commit -m "test: define table filter semantics"
```

## Task 6: Cover handler integration and table-validity behavior

**Files:**

- Modify: `tests/tools/query/test__query_config.py`
- Modify: `src/sidus/tools/query/_query_config.py`
- Modify: `tests/tools/handlers/test__tables.py`
- Modify: `src/sidus/tools/handlers/_tables.py` only if the stable query result contract requires annotation changes.

**Interfaces:**

- Consumes: `QueryConfigSet.is_table_valid()`, `TablesHandler.get_group_masks()`, and `TablesHandler.get_data()`.
- Produces: behavior-level validation and one representative end-to-end handler path.

- [ ] **Step 1: Replace class-identity assertions with behavior assertions**

Do not add or retain assertions whose purpose is `isinstance(..., BaseModel)` or `isinstance(..., RootModel)`. Preserve useful behavior from those tests by asserting normalization, mutability only where it is an intended interface behavior, serialization, and query ordering.

- [ ] **Step 2: Add the table-validity matrix**

```python
@pytest.mark.parametrize(
    ("element_id", "table", "expected"),
    [
        ("shape", None, True),
        ("shape", object(), True),
    ],
)
def test_is_table_valid_accepts_non_anndata_annotated_elements(
    element_id, table, expected
):
    """Non-AnnData annotated elements follow the documented compatibility policy."""
    assert QueryConfigSet("phenotype").is_table_valid(element_id, table) is expected
```

Add real AnnData cases for all fields present, any field missing, table name mismatch, and dtype mismatch.

- [ ] **Step 3: Correct the non-AnnData guard**

Implement the documented policy before any call to `get_sidus_keys()`:

```python
if not isinstance(table, AnnData):
    return element_id is not None
```

Keep real AnnData validation strict and side-effect behavior consistent with Sidus metadata conventions.

- [ ] **Step 4: Add representative handler integration**

Through `TablesHandler`, prove that:

- an obs metadata group query creates the expected observation mask;
- a single-feature matrix group query also creates an observation mask;
- groups resolve before columns, and the resolved observation state plus a column projection selects the expected matrix subset;
- `axis="obs"` mean expression over the selected observations returns one value per variable;
- `axis="var"` mean expression over the selected variables returns one value per observation;
- two metadata columns preserve row alignment and request order.

Assert returned values and shapes, not internal helper calls.
Use a fixture whose selected values would differ if the group mask were applied twice, so the behavior proves that projection applies resolved state exactly once without mocking selector internals.

- [ ] **Step 5: Run focused integration tests**

Run:

```bash
uv run pytest tests/tools/query tests/tools/handlers/test__tables.py -q
```

Expected: all focused query and handler tests pass.

- [ ] **Step 6: Commit integration coverage**

```bash
git add src/sidus/tools/query/_query_config.py tests/tools/query/test__query_config.py tests/tools/handlers/test__tables.py src/sidus/tools/handlers/_tables.py
git commit -m "test: cover query handler integration"
```

## Task 7: Verify the complete query refactor

**Files:**

- Verify only.

**Interfaces:**

- Consumes: all changes from Tasks 1–6.
- Produces: evidence that focused behavior, adjacent handlers, lint, and the wider tools suite agree.

- [ ] **Step 1: Run the query suite**

```bash
uv run pytest tests/tools/query -q
```

Expected: all tests pass.

- [ ] **Step 2: Run adjacent handler and element tests**

```bash
uv run pytest tests/tools/handlers tests/tools/elements -q
```

Expected: all tests pass.

- [ ] **Step 3: Run the wider tools suite**

```bash
uv run pytest tests/tools -q
```

Expected: all tests pass.

- [ ] **Step 4: Run lint checks**

```bash
uv run ruff check src/sidus/tools/query src/sidus/tools/handlers tests/tools/query tests/tools/handlers
uv run pylint src/sidus/tools/query src/sidus/tools/handlers tests/tools/query tests/tools/handlers
```

Expected: both commands pass.

- [ ] **Step 5: Inspect the final diff**

```bash
git diff --check
git diff --stat
git status --short
```

Expected: no whitespace errors, only in-scope files changed, and no accidental generated artifacts.

## Self-Review

- The plan covers every non-Awkward finding with a behavior test and a corresponding implementation action.
- Public and internal names are consistent across tasks.
- The proposed tests do not assert Pydantic class identity.
- The fixture deliberately uses `n_obs != n_vars` so reversed-axis bugs cannot pass accidentally.
- Sparse, single-feature, multi-feature aggregation, ambiguous source, empty/no-op, missing, invalid, multi-query, and input-mask branches are represented.
- `table_key` identifies storage; it does not replace the join axis.
- Groups resolve predicates to one join-axis mask before columns project from that state.
- `TablesSelector` owns projection resolution, not group-mask state.
- Column aggregation orientation is controlled only by the input `axis`: `"obs"` reduces dimension 0 and `"var"` reduces dimension 1.
- The recommended data flow performs one source-resolution pass, one group-mask reduction, and one projection pass.
- Parenthesized boolean expressions are not falsely encoded as a flat left fold.

## Recommended Next Actions

1. Keep nested boolean expressions outside the initial implementation and direct callers to precompute named columns until an explicit expression structure is designed.
2. Implement Task 1 before modifying `_query.py`; it establishes trustworthy masks.
3. Implement Tasks 2–5 in order so every selector/filter repair has a failing behavior test first.

This review covers the query subpackage and its immediate construction/consumption seams only. It does not establish that unrelated branch code or unreviewed Awkward behavior is safe.
