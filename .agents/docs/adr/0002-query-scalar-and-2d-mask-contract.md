# Scalar and 2-D mask contract (M3)

Decided by Ben, 2026-08-14. `compile_where`/`compile_logical` derive
`return_type` from their operands: a 0-d filter is typed `"scalar"` and refuses
as a mask everywhere (`CompileError.NOT_A_MASK`); a 2-D mask over an
axis-aligned or ragged projection raises `CompileIncompatibleFilterError` at
compile; a 2-D mask over a 2-D projection applies as a shape-preserving `np.ma`
masked array.

The masked array was chosen over NaN-fill or row-dropping because stored zeros
stay distinguishable from masked-out entries, reductions skip masked values,
and `.filled(0)` recovers the raster form.

**Amended 2026-11-04: a filter is a row filter, grouped or not.** The filter is
evaluated on the restricted relation before any grouping and never sees the `groupby`
clause, so the one clause has one meaning on every plan and there is no group-level
cut. A whole-column scalar reduction inside it ranges over the whole restricted
relation, broadcasting in a comparison as above; a 0-d filter stays refused as a mask
under a `groupby` exactly as without one. Rejected: overloading the clause by operand
shape (a scalar reduction cutting groups, a per-row predicate cutting rows), which
makes the result depend on an engine-side inference the caller never wrote; reserving
a `having` slot that always refuses, a guard with no caller. A per-group cut is a
window function, out of scope for the query IR (Ben, 2026-11-04).
