# Datashader alpha unit semantics

Type: grilling
Status: resolved

## Question

`DatashaderStyle` converts fractional alpha to datashader's 0–255 scale by **type**
(`_shapes_styles.py`, alpha conversion near line 652): a `float` is scaled, an `int`
passes through raw. So `alpha=1.0` → 255 (opaque) but `alpha=1` → 1 (≈0.4% opaque).
Confirm live and decide the intended contract at the source: value-based (treat any
0–1 value as a fraction), or document ints as raw 0–255. Superfluous if integer alphas
are considered out-of-contract.

## Answer

Real defect; adopt a value-based dual-unit contract (decided with Ben, 2026-08-25).

- Confirmed live (probe, this session): `DatashaderStyle(alpha=1.0)` → 255 (opaque)
  while `alpha=1` → 1 (≈0.4% opaque); identical on `DiscreteDatashaderStyle`. Floats
  above 1.0 (`1.5`, `300.0`) pass through unconverted and unvalidated to `tf.shade`;
  `min_alpha=0.2` passes raw — the conversion covers `alpha` only. With
  `backend="auto"` flipping geopandas↔datashader on row count, the same user `alpha`
  kwarg changes unit semantics with data size.
- Contract (source seam: the `__post_init__` conversion, `_shapes_styles.py:652-653`):
  value-based, not type-based. Any value ≤ 1.0 — int or float — is a fraction and
  scales to 0–255 (`alpha=1` → 255; raw 1 becomes unreachable, a value nobody
  plausibly wants). Values in (1, 255] are raw datashader units; floats there are
  cast with `int()`.
- `min_alpha` follows the same conversion and validation on both datashader style
  classes. Faithful to datashader itself: `tf.shade` documents `min_alpha` as
  "in [0, 255]", the same units as `alpha`.
- Validation: values outside [0, 255] raise `SidusValueError` via the log-then-raise
  pattern; no clamping.
- Pinning tests (for the hand-off, owned by `tests/plotting/test_spatial_plots.py`):
  `alpha=1` and `alpha=1.0` resolve to the same style state (255); fractional and
  raw `min_alpha` both land in datashader units; out-of-domain values raise.
- Hand-off: joins the colour-fixes effort batched with ticket 03 and the outcomes of
  05–06.

## Comments

- 2026-08-25 (from ticket 07): implement the colour-fixes hand-off together with
  `.agents/issues/colour-fixes/issues/03-colour-column-single-pass.md` — its
  known-categorical cast at the points renderer factory is the seam the render-time
  categorize passes need, and both rework the same factory code.
- 2026-08-25: colour-fixes hand-off specced at `.agents/issues/colour-fixes/spec.md`
  (`ready-for-agent`).
- 2026-08-25: spec readiness check re-verified this defect live against the
  current source; the spec and its ticket carry the decision unchanged.
  A follow-up amendment pins the error to a named `SidusValueError` subclass in the
  plotting exceptions module (following `AxesInputError`), widening the effort's
  scope fence to admit that module.
- 2026-08-25: the single-pass colour-column ticket moved from
  `points-render-cost` into `colour-fixes` (as ticket 03), so the three tickets
  reworking the shared renderer factory sit under one effort. This ruling still
  owns its decision; ownership of the canvas-fact-caching ticket is unchanged.
- 2026-09-02: the dual-unit contract landed (`colour-fixes` ticket 02,
  `AlphaRangeError` + `DatashaderStyle._to_datashader_alpha`). Two adjacent
  defects surfaced during its review and were left unfixed, being outside that
  ticket's contract — both are opacity defects on the same seam, so a follow-on
  effort would take them together:
  - **`min_alpha` above `alpha` inverts the density reading, unvalidated.**
    `DiscreteDatashaderStyle.min_alpha` defaults to 125, so a user `alpha=0.4`
    resolves to 102 and `tf.shade` interpolates over a descending ramp: denser
    pixels render *more* transparent, with no error. Pre-existing, and now
    reachable in more ways since `min_alpha` converts too. The fix is a
    `min_alpha <= alpha` check at the same construction-time seam; the ticket
    ruled the value domain only, so it was not widened to a pairwise rule.
  - **A non-numeric `alpha` raises a bare `TypeError`** from the range
    comparison rather than a Sidus error. Type validation was not part of the
    contract; triage ticket 08 already closed the broader raise-migration out
    of scope.
