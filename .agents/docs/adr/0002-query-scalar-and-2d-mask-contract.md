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
