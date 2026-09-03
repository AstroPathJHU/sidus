# 02: Value-based dual-unit datashader alpha

**What to build:** On the datashader backend, `alpha=1` and `alpha=1.0` both mean
fully opaque, and the unit contract is decided by value, never by Python numeric type:
any value at or below 1.0 — int or float — is an opacity fraction scaled to 0–255 (raw
datashader 1 becomes unreachable, accepted); values in (1, 255] are raw datashader
units with floats cast via `int()`; values outside [0, 255] raise a named
`SidusValueError` subclass through the log-then-raise pattern, with no clamping.
`min_alpha` follows the identical conversion and validation on both the continuous and
discrete datashader style classes, so the two opacity knobs never mix units — faithful
to datashader's own documentation of `min_alpha` in [0, 255]. The conversion lives at
the style's construction/validation seam, so the contract holds regardless of which
backend `backend="auto"` selects for a given data size. The style attribute
documentation states the dual-unit contract. Full decision record, including the
declined document-ints-as-raw alternative, in the spec's second linked triage ticket.

**Blocked by:** None (can start immediately). Ticket `03` reworks the renderer
factory that constructs these style classes, so if both are in flight sequence the
edits to avoid collision.

**Skills:** `sidus-exception`, `sidus-documentation`

**Status:** done

- [x] `alpha=1` and `alpha=1.0` resolve to the same style state (opaque, 255),
      pinned in the shapes-styles suite, which is the seam that owns style
      construction and validation.
- [x] The pre-existing shapes-styles alpha-conversion test — whose wording
      documents the old type-based rule ("ints pass through unconverted") but
      stays green on its current values — is absorbed into the new value matrix,
      not left with stale rationale; the `alpha` / `min_alpha` field type hints
      widen to match the dual-unit domain.
- [x] Fractional and raw `min_alpha` both land in datashader units, on both
      datashader style classes.
- [x] `alpha` and `min_alpha` values outside [0, 255] raise a named
      `SidusValueError` subclass via log-then-raise; no clamping path exists. The
      exhaustive value matrix lives at the style seam; the plot-level suite adds at
      most one pin that a user kwarg reaches the style unchanged.
- [x] That exception class is added to the plotting exceptions module and exported
      from the exceptions package, following `AxesInputError`.
- [x] The attribute docstrings for `alpha` and `min_alpha` document the dual-unit
      contract.
- [x] No edits outside the plotting subpackage, except the plotting exceptions
      module and its package export; targeted pytest and ruff pass warnings-clean.

Landed as `AlphaRangeError` (`logging/exceptions/_plotting.py`) plus
`DatashaderStyle._to_datashader_alpha`, applied to `alpha` and `min_alpha` in
`__post_init__` so both datashader style classes share one contract.
