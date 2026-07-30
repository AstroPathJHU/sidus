# Query Selection Overarching Roadmap

## Purpose

Record the intended query-selection architecture and implementation order before
the work is divided into detailed, task-sized implementation plans.

The query subpackage is development-only at this stage. None of the recent query
interfaces have reached the main branch, so breaking changes are acceptable when
they produce a clearer and more reliable interface.

This roadmap supersedes the architectural direction in the original broad plan
where that plan proposed:

- adding `_ResolvedPredicate` or `_ResolvedProjection`;
- introducing a new expression or clause structure;
- treating XOR as a binary logical XOR between masks; or
- assuming that a flat query list must be reduced as one ordinary left fold.

The meaningful behavioral decisions from the original plan remain in scope,
subject to the branch semantics defined below.

## Goals

The query workflow should:

1. Resolve requested values from an AnnData object without duplicating source
   inference across configuration, filtering, and selection code.
2. Let `groups` resolve a selected AnnData state.
3. Apply the final group mask to the AnnData object exactly once.
4. Preserve AnnData views and sparse matrix storage through selection.
5. Let `columns` project metadata or representations from the selected state.
6. Support explicit aggregation with orientation determined by the input axis.
7. Produce stable, aligned downstream results for plotting and analysis.
8. Support a primitive but intentional branch model using `AND`, `OR`, and
   `OR_NOT`.

## Non-Goals

- Do not add `_ResolvedPredicate` or `_ResolvedProjection`.
- Do not add a new expression tree, clause model, or parenthesized query
  interface.
- Do not adopt `annsel` as part of this roadmap.
- Do not materialize a two-dimensional boolean element mask. Multi-axis
  selection uses separate one-dimensional obs and var masks.
- Do not implement or redesign Awkward Array filtering or branching behavior in
  these tasks.
- Do not add tests asserting whether query classes are Pydantic classes.
- Do not require backward compatibility for query interfaces that have not
  reached the main branch.

## Domain Terms

Use these terms consistently in the detailed plans and implementation:

- **Predicate:** One `QueryConfig` evaluated against one resolved AnnData
  source.
- **Branch:** Consecutive active predicates reduced with `AND`.
- **Group selection:** Branch evaluation and combination into one boolean mask
  aligned to the requested join axis.
- **Join axis:** The AnnData axis selected by a group request: `obs` or `var`.
- **Selected state:** The AnnData view produced by applying the final group mask
  once.
- **Projection:** One column request evaluated against the selected state.
- **Source axis:** The axis naturally associated with the resolved AnnData
  source.
- **Aggregator:** An explicit operation that collapses one dimension before a
  predicate comparison or as part of a projection.

## Existing Modules and Intended Responsibilities

### `QueryConfig`

`QueryConfig` describes where a requested value comes from.

Add:

- `table_key`, identifying the AnnData storage family.

Retain:

- `field`;
- `var_column`;
- `layer_name`;
- table applicability metadata; and
- the nested `QueryOperator`.

The initial public `table_key` vocabulary is:

- `obs`;
- `var`;
- `X`;
- `layers`;
- `obsm`; and
- `varm`;
- `obsp`; and
- `varp`.

An explicit `table_key` takes precedence over source inference. If no
`table_key` is supplied, the query may proceed only when its source resolves
unambiguously.

### `QueryOperator`

`QueryOperator` describes what happens to resolved values.

Add:

- `aggregator`.

Retain:

- comparison `operation`;
- `value`;
- branch `join`; and
- `include`.

The operator owns aggregator normalization and validation. Execution may remain
in the selector/filter code when AnnData axis information is required.
The `Aggregator` enum owns its NumPy reduction mapping, following the
`Operation.numpy` and `LogicalOperation.numpy` pattern.

The initial aggregator vocabulary is `mean`, `all`, and `any`; the default is
`None`, so requests are not reduced implicitly.

Group comparison is applied elementwise before `mean`, `all`, or `any` reduces
the resulting boolean matches. Consequently, `mean` represents the fraction of
values satisfying the predicate; it does not average the raw values.

Column-projection execution remains deferred to its later stage.

### Table-value resolution helpers

`_get_one_table_value_key()` and `_get_table_value_keys()` in
`src/sidus/utils/_tables.py` are the shared source-discovery seam.

They must:

- resolve obs metadata;
- resolve var metadata;
- resolve feature identifiers through the AnnData var index;
- resolve alternate feature identifiers through `var_column`;
- resolve mappings exposed through `A.ATTRS`, including `obsm`, `varm`,
  `obsp`, and `varp`;
- support explicit `X` and layer projections;
- allow `layer_name` to identify a representation when `field=None`;
- distinguish a missing value from an ambiguous value;
- return `None` for missing or ambiguous values when `required=False`;
- list matching locations in ambiguity errors when `required=True`; and
- request an explicit `table_key` when more than one source is valid.

Source discovery does not decide whether a downstream caller can execute every
valid AnnData accessor. Unsupported projection contexts may raise
`NotImplementedError` after resolution.

`var_column` is an alternate feature-identifier column. A query whose `field`
matches a value in `table.var[var_column]` selects the corresponding feature
from `X` or the requested layer; it does not mean “return the entire
`var_column` metadata Series.”

### `_AnnDataSelector`

`_AnnDataSelector` performs AnnData-specific access for one normalized query.

It should:

- consume the source resolved by `QueryConfig` and the shared table-value
  helpers;
- select metadata, one feature, or a complete representation;
- distinguish source axis from requested output or join axis;
- preserve sparse matrices and AnnData views;
- avoid copying or densifying merely to make branching easier; and
- expose enough shape information for filtering or projection without
  introducing another resolved-query class.

### `TablesFilter`

`TablesFilter` owns group selection. One request may contain predicates sourced
from both AnnData axes and may resolve both an obs mask and a var mask.

It should:

1. Resolve every active predicate.
2. Adapt its values to one boolean value per entity on the join axis.
3. Reduce predicates into branches.
4. Combine branches with the defined branch operators.
5. Apply the final obs and var masks to AnnData exactly once.
6. Return or expose the selected AnnData view as the resolved state.

Mask creation remains internal behavior except where an existing handler
requires the mask for positional alignment. Callers selecting data should work
from the selected state rather than repeatedly passing and applying the same
mask.

### `TablesSelector`

`TablesSelector` owns projections from an AnnData state.

It should:

1. Accept the selected AnnData view, or the original AnnData when no groups
   were supplied.
2. Resolve each column independently.
3. Select each requested metadata field or representation from that state.
4. Apply a column aggregator using the input axis as the collapse orientation.
5. Assemble compatible results in request order.
6. Reject incompatible result families explicitly.

`TablesSelector` must not reuse one column's inferred source for later columns.

### `TablesHandler` and annotated consumers

`TablesHandler` coordinates the high-level workflow:

1. Build group configuration.
2. Ask `TablesFilter` for the selected state.
3. Build column configuration.
4. Ask `TablesSelector` to project from that state.

Annotated table consumers should align the selected state's obs identifiers to
their target annotation index. They should not require a second slice of the
original AnnData matrix.

## Where Resolution Occurs

Source resolution intentionally occurs twice through the same table-value
resolution helpers, but for two different query roles.

### Group source resolution

Group predicates resolve against the original AnnData object before the
selected state exists. `TablesFilter` uses the resolved sources to:

- establish preliminary axis-local obs and var masks;
- evaluate cross-axis predicates within those preliminary selections;
- reduce predicates into branches;
- produce final obs and var masks; and
- return the single selected AnnData view.

This phase resolves state. It does not produce the requested column output.

### Column source resolution

Column projections resolve independently against the selected AnnData view.
`TablesSelector` uses the same source-discovery rules to:

- locate each requested metadata field or representation within the view;
- project values already aligned to the selected obs and var state;
- apply a requested column aggregator; and
- assemble axis-aware downstream results.

This phase does not recompute group predicates or reapply the group masks. The
selected AnnData view is the explicit handoff between the two resolution
phases.

## Group Resolution Flow

```mermaid
flowchart TD
    A[Original AnnData] --> B[Normalize group QueryConfigs]
    B --> C[Resolve every group source]

    C --> D[Evaluate axis-local obs predicates]
    C --> E[Evaluate axis-local var predicates]
    D --> F[Preliminary obs mask]
    E --> G[Preliminary var mask]

    F --> H[Evaluate obs-aligned cross-axis predicates<br/>using preliminary var mask]
    G --> I[Evaluate var-aligned cross-axis predicates<br/>using preliminary obs mask]

    F --> J[Reduce obs-aligned predicates into branches]
    H --> J
    J --> K[Final obs mask]

    G --> L[Reduce var-aligned predicates into branches]
    I --> L
    L --> M[Final var mask]

    K --> N[Slice once: adata final_obs_mask, final_var_mask]
    M --> N
    N --> O[Selected AnnData view]

    C --> P{Mutually dependent<br/>cross-axis aggregation?}
    P -->|Yes| Q[Raise cyclic-resolution error]
```

## Column Resolution Flow

```mermaid
flowchart TD
    A[Selected AnnData view] --> B[Normalize column QueryConfigs]
    B --> C[Resolve each column source against the view]
    C --> D[Project metadata or matrix values]
    D --> E[Apply column aggregation when requested]
    E --> F[Assemble axis-aware results]
```

## Source, Join, and Projection Axes

Source axis, join axis, and aggregation axis are distinct concepts.

### Group predicates

For groups, the input `axis` names the join axis for each predicate resolution.
The complete request may resolve predicates onto both axes, producing separate
obs and var masks.

- Obs metadata on an obs join axis evaluates directly.
- Var metadata on a var join axis evaluates directly.
- One selected feature from `X` or a layer produces an obs-aligned value
  vector.
- The symmetric selection of one observation produces a var-aligned value
  vector.
- A complete matrix or multiple opposite-axis members require an explicit
  aggregator.
- A group aggregator collapses dimensions other than the join axis so the
  operator receives exactly one value per join-axis entity.

Every active group predicate must produce a one-dimensional boolean mask whose
length equals the join-axis length.

Multi-axis group resolution is staged and independent of query ordering:

1. Axis-local predicates establish preliminary obs and var masks.
2. Obs-aligned cross-axis aggregators evaluate only over the variables selected
   by the preliminary var mask.
3. Var-aligned cross-axis aggregators evaluate only over the observations
   selected by the preliminary obs mask.
4. Those results are combined with the axis-local predicates to produce the
   final obs and var masks.

Cross-axis-derived masks do not recursively feed back into one another. A
request in which the final obs mask requires the final var mask while the final
var mask also requires the final obs mask raises a descriptive cyclic-resolution
error rather than using query order or fixed-point iteration.

The final selection is separable: selected entries are the Cartesian product of
the selected observations and selected variables. A request equivalent to an
arbitrary `n_obs × n_vars` entry mask, including a cross-axis `OR` that cannot
be factored into independent axis masks, raises a descriptive unsupported-query
error rather than being approximated.

### Column projections

For columns, the input `axis` determines aggregation orientation.

- With `axis="obs"`, a column aggregator collapses selected observations and
  returns a var-aligned result.
- With `axis="var"`, a column aggregator collapses selected variables and
  returns an obs-aligned result.

Without aggregation, matrix results remain in AnnData `(obs, var)` orientation.
A single selected feature remains two-dimensional unless the documented
projection contract explicitly requests a one-dimensional result.

## Branch Semantics

The supported branch model is intentionally primitive and ordered.

### `AND`

Consecutive predicates belong to the same branch and are reduced with `AND`.

```text
A AND B
```

resolves as:

```text
(A AND B)
```

### `OR`

`OR` starts a new branch. The new branch is independently reduced with `AND`
and then combined with the accumulated result using `OR`.

```text
A AND B OR C AND D
```

resolves as:

```text
(A AND B) OR (C AND D)
```

### `OR_NOT`

`OR_NOT` replaces the attempted XOR behavior.

It:

1. starts a new branch;
2. reduces all predicates in that branch with `AND`;
3. negates the complete branch; and
4. combines the negated branch with the accumulated result using `OR`.

```text
A AND B OR_NOT C AND D
```

resolves as:

```text
(A AND B) OR NOT (C AND D)
```

The negation applies to the entire branch:

```text
NOT (C AND D)
```

It must not be implemented as:

```text
(NOT C) AND (NOT D)
```

Binary logical XOR is not part of the intended branch contract. Because the
query interface is not yet released, the existing `XOR` name may be removed or
renamed instead of retained as a misleading compatibility alias.

### No-op predicates

`None` and `"*"` remain no-op values. They do not start a branch, seed a branch,
or alter an existing branch mask.

## One-Time Slicing and Sparse Preservation

Group evaluation operates on values needed to create the final join-axis mask.
It does not repeatedly slice the AnnData object after each predicate.

After all branches are combined on their respective axes:

```python
selected = adata[obs_mask, var_mask]
```

is performed once.

This produces an AnnData view. `X` and layers remain view-backed, including
sparse representations. Projection code must not call `todense()`, copy a view
unconditionally, or flatten a matrix merely because a query selected one
feature. Conversion is permitted only when a documented output contract or
aggregator requires it.

## Result Behavior

- No columns returns no projection result.
- One metadata projection preserves entity alignment.
- Multiple one-dimensional metadata projections align as columns in request
  order.
- Matrix projections remain two-dimensional.
- Compatible matrix projections may be assembled only after their result-axis
  contract is defined and tested.
- Requests containing obs-aligned metadata, var-aligned metadata, and matrix
  projections are supported when each result's axis metadata is known. They
  must not be flattened into one ambiguous array.
- Missing representations list available keys.
- Missing and duplicate `var_column` matches raise descriptive errors.
- Unknown aggregators raise and list supported aggregators.

The exact labeled container for multiple metadata projections remains a
reviewable output-contract decision; this roadmap does not require an object
array over a DataFrame or another aligned representation.

## Overarching Implementation Stages

Each stage should become a separate detailed implementation plan or a
review-sized section in an existing detailed plan.

### Stage 1: Extend query vocabulary

- Add and normalize `QueryConfig.table_key`.
- Add and normalize `QueryOperator.aggregator`.
- Support `mean`, `all`, and `any` with a default of `None`.
- Preserve flat and nested query input normalization.
- Extend existing normalization, default, validation, serialization, and update
  tests rather than creating parallel single-field coverage.
- Test `table_key` through source-selection behavior rather than string
  re-serialization.
- Do not add Pydantic identity tests.

### Stage 2: Characterize table-value source discovery

- Add direct behavioral tests for `_get_one_table_value_key()`.
- Add collection and broadcasting tests for `_get_table_value_keys()`.
- Cover obs, var, var index, alternate `var_column`, `A.ATTRS` mappings,
  missing, ambiguous, optional, and cardinality behavior.
- Record current failures before changing implementation.

### Stage 3: Repair table-value source discovery

- Restore alternate feature lookup through `var_column`.
- Add explicit `table_key` handling at the shared source-discovery seam.
- Add `layer_name` fallback for projection-only requests with `field=None`.
- Return `None` for ambiguity when `required=False`.
- Raise an explicit ambiguity error rather than choosing the first match when
  `required=True`.
- Keep source lookup centralized in the utility helpers.

### Stage 4: Complete direct projection resolution

- Continue the direct projection work from Task 2 of the original broad plan.
- Cover obs and var metadata, `X`, named layers, `obsm`, and `varm`.
- Cover explicit and inferred `table_key`.
- Cover ambiguity and available-key errors.
- Preserve sparse results, views, matrix rank, and request order.

### Stage 5: Adapt predicates to the join axis

- Evaluate aligned metadata directly.
- Resolve axis-local predicates first to establish preliminary obs and var
  masks.
- Select a single opposite-axis member from `X` or a layer.
- Support alternate feature identifiers through `var_column`.
- Require an aggregator for complete matrices or multiple opposite-axis
  members.
- Evaluate obs aggregators only over preliminarily selected variables and var
  aggregators only over preliminarily selected observations.
- Reject mutually dependent cross-axis aggregations with a descriptive
  cyclic-resolution error.
- Validate one-dimensional output length against the join axis.
- Reject non-separable entry-wise predicates.

### Stage 6: Implement branch reduction

- Reduce consecutive predicates with `AND`.
- Start independent branches on `OR` and `OR_NOT`.
- Combine `OR` branches directly.
- Negate the complete `OR_NOT` branch before combining it with `OR`.
- Cover no-op predicates, initial masks, obs and var axes, and branch ordering.
- Remove or rename binary `XOR` behavior.

### Stage 7: Select the AnnData state once

- Apply the completed obs and var masks once as
  `adata[obs_mask, var_mask]`.
- Return or expose the resulting AnnData view.
- Preserve sparse `X`, sparse layers, and view semantics.
- Update handler coordination so downstream projection consumes the selected
  state rather than reapplying the mask.

### Stage 8: Resolve columns from the selected state

- Resolve every column independently.
- Project metadata, one feature, complete `X`, named layers, `obsm`, and
  `varm`.
- Apply column aggregation along the input axis.
- Keep matrix orientation stable.
- Preserve mixed obs-aligned, var-aligned, and matrix projections through an
  axis-aware output contract.

### Stage 9: Define output assembly

- Preserve single-result behavior.
- Align multiple metadata fields in request order.
- Decide and document the labeled-container contract for metadata.
- Define compatible matrix assembly separately.
- Cover sparse, dense, categorical, and numeric results.

### Stage 10: Integrate handlers and verify

- Update `TablesHandler` orchestration around selected AnnData state.
- Update annotated consumers to align through selected obs identifiers.
- Verify table applicability and element configuration behavior.
- Run query, utility, handler, and adjacent plotting/analysis tests.
- Verify that Awkward behavior was not unintentionally changed.

## Relationship to Existing Plan Documents

- `2026-07-28-query-review-and-test-plan.md` remains the original review record
  and source of the accepted draft behavioral decisions.
- `2026-07-28-query-vocabulary-and-source-resolution-plan.md` implements
  Stages 1–3 as one review-sized source-resolution slice.
- New detailed plans should implement one or two adjacent stages at a time and
  preserve review checkpoints between behavior changes.

## Review Status

This roadmap records the accepted architecture. Stages 1–3 have been converted
into a detailed implementation plan; later stages remain subject to their own
review checkpoints.
