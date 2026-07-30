# Query Source Access and Column Projection Plan

> **For agentic workers:** Use `superpowers:subagent-driven-development` to
> implement this plan task by task.

**Goal:** Separate AnnData source access from column projection while
preserving the current single-column result contract.

**Architecture:** `_AnnDataSelector` resolves an accessor through
`QueryConfig.get_query_keys(strict=True)` and returns the complete underlying
source without changing its shape, labels, storage, or lazy state.
`TablesSelector` then performs query-specific column or feature projection.

**Tech stack:** Python, AnnData accessors, pandas, NumPy, SciPy sparse, Dask,
pytest.

## Global Constraints

- Source discovery remains centralized in `QueryConfig.get_query_keys()` and
  `_get_one_table_value_key()`; do not recreate it in selectors.
- Source access must not rename obs/var indexes, slice features, copy arrays,
  densify sparse values, compute Dask arrays, eliminate zeros, or ravel.
- The source-access result retains the source's original shape.
- Column projection owns field/feature selection and output shape.
- Preserve `_AnnDataSelector` and `TablesSelector` rather than adding resolved
  query classes or expression structures.
- Preserve the current empty and single-column `TablesSelector` return
  contracts.
- Defer multi-column assembly, group masks, joins, aggregation, cross-axis
  predicates, handlers, and Awkward filtering.
- `obsp` and `varp` may resolve upstream but remain unsupported downstream.

Only these files should change:

- `src/sidus/tools/query/_query.py`
- `tests/tools/query/test__query.py`

## Data Flow

```text
QueryConfig
    |
    v
get_query_keys(strict=True)
    |
    v
_AnnDataSelector: return complete source unchanged
    |
    v
TablesSelector: select requested column or feature
    |
    v
single projected result
```

---

## Task 1: Return complete AnnData sources unchanged

**Tests first**

Test `_AnnDataSelector` source access for:

- `A.obs` returning the complete `obs` DataFrame;
- `A.var` returning the complete `var` DataFrame;
- `A.X` returning the complete primary matrix;
- `A.layers` returning the complete named layer;
- `A.obsm` returning the complete named mapping value;
- `A.varm` returning the complete named mapping value;
- `A.obsp` and `A.varp` raising `NotImplementedError`.

For every supported source, assert exact shape and values. Where the AnnData
interface exposes the same object or a view wrapper, also assert that source
access did not replace or materialize it.

**Implementation**

1. Resolve the accessor once through `get_table_key_from_query()`.
2. Make the source-access method dispatch only on that accessor.
3. Return `self._adata.obs`, `self._adata.var`, `self._adata.X`, the named
   layer, or the complete named `obsm`/`varm` value.
4. Do not inspect `query.operator` or select `query.field` at this stage.
5. Leave the existing Awkward branch unchanged and reject graph accessors
   downstream.

**Verification**

```bash
uv run pytest tests/tools/query/test__query.py::TestAnnDataSelector -q
```

**Review gate:** source access returns the complete source with no projection
or materialization.

---

## Task 2: Move field and feature selection to the column level

**Tests first**

Through `TablesSelector(...).select_from_queries()`, cover:

- obs and var metadata fields with their original axis labels;
- a `var_names` feature selected from `X`;
- a unique `var[var_column]` identifier selected from `X`;
- either feature route selected from a named layer;
- a complete `X` request when `field=None`;
- a complete named-layer request when `field=None`;
- complete named `obsm` and `varm` projections.

Feature projections remain two-dimensional, `(n_obs, 1)`. Named `obsm` and
`varm` requests return their complete named representation; this plan does not
introduce an internal-column grammar for those mappings.

**Implementation**

1. Add one private column-projection method owned by `TablesSelector`.
2. Pass it the normalized query, resolved accessor, and untouched source.
3. Select obs/var fields by label.
4. Resolve the feature position through `var_names` or `var_column`, relying
   on upstream source validation for uniqueness.
5. Slice `X`/layers with a list or slice form that preserves matrix rank.
6. Return complete `obsm`/`varm` values unchanged.
7. Do not apply comparison operators, masks, or aggregators.

**Verification**

```bash
uv run pytest tests/tools/query/test__query.py::TestTablesSelector -q
```

**Review gate:** the handoff between source access and column projection is
explicit, and field-specific behavior no longer lives in `_AnnDataSelector`.

---

## Task 3: Preserve views, sparsity, and laziness

**Tests first**

- Accessing a source from an AnnData view leaves `is_view` true.
- Obs/var names are unchanged before and after access and projection.
- Sparse `X` and layers remain sparse.
- Dask-backed `X` remains a Dask array and no computation callback fires
  during source access.
- The untouched source retains its original shape before column projection.
- Dense and sparse one-feature column results retain `(n_obs, 1)`.
- Empty columns still return `None`.
- The existing single-column public result remains unchanged.

Construct names before creating an AnnData view. Renaming a view triggers
AnnData actualization and would test mutation rather than source access.

**Implementation**

1. Keep source access and column projection away from the current
   densifying/ravelling `get_layers()` path.
2. Do not call `copy()`, `compute()`, `todense()`, `eliminate_zeros()`, or
   `ravel()`.
3. Preserve lazy or view-backed values returned by AnnData.
4. Keep multi-column concatenation and output assembly outside this plan.

**Verification**

```bash
uv run pytest tests/tools/query/test__query.py -q
uv run pytest tests/tools/query tests/utils/test__table_value_keys.py -q
uv run ruff check src/sidus/tools/query/_query.py tests/tools/query/test__query.py
uv run ruff format --check src/sidus/tools/query/_query.py tests/tools/query/test__query.py
git diff --check
```

**Review gate:** source access preserves original shape and execution state;
only the column layer adapts the result.

## Completion Criteria

- `_AnnDataSelector` returns complete sources without projection or mutation.
- `TablesSelector` owns field and feature projection.
- Source discovery occurs once through the shared utility seam.
- Dense, sparse, view-backed, and Dask-backed sources retain their execution
  and storage characteristics until column projection.
- Existing empty and single-column results remain compatible.
- Multi-column, group, join, aggregation, handler, and Awkward behavior is
  unchanged.

## Deferred Follow-up

Define the ordered multi-column return and assembly contract before changing
the existing concatenation behavior.
