

## 1. `axis` reports the identifier's axis, not the result's

**Severity:** blocks a canonical query shape; also the cause of the one known failing test.

`_AnnDataExpr.from_table` sets `axis = table_key.dim` — the axis the *identifier* lives on — while
`CompiledExpr.axis` is documented as "Which table axis the result aligns to", and `query_axis`'s
docstring names this exact case: *"a column read from a var-aligned table produces an obs-aligned
result"* (`_compiler.py`). The code contradicts the invariant its own docstring states.

Measured:

| query axis | column | `axis` | `index` | read length | should be |
| --- | --- | --- | --- | --- | --- |
| obs | `col("var2")` (a var *name*) | `"var"` | 1 | **4 (obs)** | `"obs"` |
| obs | `col("ENSG1", var_column="gene_id")` | `"var"` | 0 | **4 (obs)** | `"obs"` |
| obs | `col("feature_type")` (a var *column*) | — | — | `MISSING_FIELD` | a cross-axis error |
| var | `col("var2")` | — | — | raw `KeyError: 'var2'` | a `CompileError` |

`index is not None` is exactly the condition "one feature was sliced out, so the remaining dimension
is the query axis".

**Consequences today.** `TablesSelector` supports single-feature reads and is tested for them, but
`TablesFilter` rejects the identical column as cross-axis. So "give me gene X across cells" works
and "give me the cells where gene X > 5" does not — the canonical spatial-omics query. A gene
predicate also cannot be ANDed with an obs predicate (`MIXED_AXIS`).

**Blast radius.** Five consumers read `axis`; only two change behaviour:

| Consumer | Effect of the current `axis="var"` on an obs-aligned feature read |
| --- | --- |
| `_LogicalEvaluator.axes` | **raises `MIXED_AXIS`** — a feature predicate cannot join an obs predicate |
| `_check_alignment` | **raises `CROSS_AXIS`** — `TablesFilter` cannot filter on a feature at all |
| `_apply_mask` | no change — the result is 1-D either way |
| `_AggEvaluator.return_kind` | no change — any non-`None` axis already yields `("scalar", None)` |
| `_AggEvaluator.evaluate` | no change — same reason |

**Simulated fix** (monkey-patched in a throwaway process: `axis = query_axis` when `index is not
None`). All four become correct, and every case that must keep failing still does:

```
filter cells where var2 >= 4      -> [False  True  True  True]   X[:,1] = [1 4 7 10]
AND with obs group=='A'           -> compiles instead of MIXED_AXIS
var_column-identified gene >= 3   -> [False  True  True  True]   X[:,0] = [0 3 6 9]
filter genes where cell obs2 >= 4 -> [False  True  True]         X[1,:] = [3 4 5]
whole layer without an aggregator -> still CompileError
obs metadata on the obs axis      -> unchanged
mean(X) > 5                       -> unchanged
```

**The part needing a decision, not just a patch.** With the `get_indexer == -1` guard now in place,
*metadata on the other axis* and *an unresolvable feature name* produce the **same** `MISSING_FIELD`
error, because `_verify_table_key` returns `A.var` for both `feature_type` (a var column) and `var2`
(a var name), and only the index lookup distinguishes them. A user asking for var metadata on an obs
query is told their field is missing, which it is not.

Proposed three-way rule in `from_table` when `table_key.dim != query_axis`:

1. the field resolves within `table[lookup]` → **feature reference**: `axis = query_axis`,
   `index = <position>`;
2. the field is a column of that axis's frame → **metadata on the other axis**: raise `CROSS_AXIS`,
   not `MISSING_FIELD`;
3. neither → keep `MISSING_FIELD`, which is then accurate.

**Tests that move with this work.** Both currently match `"not found in table key"` and are pinning
the entanglement above — they must go back to asserting a cross-axis error:

- `TestJoinEvaluation::test_rejects_predicates_on_different_axes`
- `TestJoinEvaluation::test_raises_when_predicate_crosses_the_join_axis`

**The test that pins the current behaviour.** `TestJoinEvaluation::test_accepts_var_columns` asserts
that `col(field="ENSG1", var_column="gene_id")` compiles on the obs axis with **`axis == "var"`** and
reads `X[:, 0]` — i.e. it documents the mismatch rather than the intent: a four-element, obs-aligned
read labelled `"var"`. **That assertion flips to `"obs"` when this work lands**, and it is the
canary — if it starts failing, someone has changed the axis rule without reading this note.

The replacement shape, matching the grammar the `MISSING_FIELD` message now documents (`var_column`
names the column, `field` names the value in it):

- `where(field="ENSG1", var_column="gene_id", value=<n>, operator="ge")` on the obs axis compiles to
  `axis == "obs"` and filters cells by that feature's expression;
- bare `where(field="gene_id", value=[...])` on the obs axis raises `CROSS_AXIS`, since `gene_id` is
  a var *column* and case 2 applies.

**Also fold in:** `col("var2")` on the var axis escapes as a raw `KeyError` from `_verify_table_key`
rather than a `CompileError`, so the module's error contract has a hole on that path.

---

## 2. Alias lost on groups

---

```python
Select(columns=(Alias(expression=col("score"), name="renamed"), col("group")))
# -> frame columns: ['alias', 'group']
```

`_SelectEvaluator.project` names columns via `getattr(node, "field", None) or node.kind`, but `Alias`
carries `name`, not `field`. Two aggregations in one projection both come back as `"agg"`, giving
duplicate frame columns. Since `compile_alias` deliberately discards the name during compilation,
this is the only place an alias could survive — so aliases currently do nothing at all.

The multi-column artifact is then built carrying only `axis`: `query_axis` resets to `"obs"`, `kind`
resets to `"mask"`, and `column_key` / `table_key` / `still_awkward` are dropped. Consequences: the
ragged-mask branch in `select` can never fire for a multi-column projection, and an all-`None` axis
makes `_apply_mask` treat the frame as spanning both axes and attempt `values[:, selector]` on a
`DataFrame`.

---

## 3. Smaller leftovers

| Item | Note |
| --- | --- |
| `Compiler[T]` protocol unused | Nothing in `src/` is annotated with it or checked against it; only `test__compiler.py` imports it, and `BaseCompiler` — the actual base — is not declared to implement it |
| `Operator.BITWISE_AND` / `BITWISE_OR` | Present in every dispatch map but raise at execution: `TypeError: unsupported operand type(s) for &: 'NumpyExtensionArray' and 'int'`. Shipped operators that do not work |

---

