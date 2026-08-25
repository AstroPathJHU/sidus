# 02: Value-based dual-unit datashader alpha

**What to build:** On the datashader backend, `alpha=1` and `alpha=1.0` both mean
fully opaque, and the unit contract is decided by value, never by Python numeric
type: any value at or below 1.0 — int or float — is an opacity fraction scaled to
0–255 (raw datashader 1 becomes unreachable, accepted); values in (1, 255] are raw
datashader units with floats cast via `int()`; values outside [0, 255] raise
`SidusValueError` through the log-then-raise pattern, with no clamping. `min_alpha`
follows the identical conversion and validation on both the continuous and discrete
datashader style classes, so the two opacity knobs never mix units — faithful to
datashader's own documentation of `min_alpha` in [0, 255]. The conversion lives at
the style's construction/validation seam, so the contract holds regardless of which
backend `backend="auto"` selects for a given data size. The style attribute
documentation states the dual-unit contract. Full decision record, including the
declined document-ints-as-raw alternative, in the spec's second linked triage ticket.

**Blocked by:** None within this effort (can start immediately); coordinate with
`../../points-render-cost/issues/02-colour-column-single-pass.md` at implementation
time — the efforts are implemented together per the spec's coordination decision.

**Skills:** `sidus-exception`, `sidus-documentation`

**Status:** ready-for-agent

- [ ] `alpha=1` and `alpha=1.0` resolve to the same style state (opaque, 255),
      pinned in the spatial-plots test suite.
- [ ] Fractional and raw `min_alpha` both land in datashader units, on both
      datashader style classes.
- [ ] `alpha` and `min_alpha` values outside [0, 255] raise `SidusValueError` via
      log-then-raise; no clamping path exists.
- [ ] The attribute docstrings for `alpha` and `min_alpha` document the dual-unit
      contract.
- [ ] No edits outside the plotting subpackage; targeted pytest and ruff pass
      warnings-clean.
