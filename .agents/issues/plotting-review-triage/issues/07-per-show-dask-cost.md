# Per-show dask evaluation cost for points

Type: grilling
Status: resolved
Blocked by: 01, 02

## Question

Each `show()` triggers eager dask passes per points element (`__len__`, `head`,
`isnull().all()`, `map_partitions(len)`, plus the datashader aggregation), and
`_repr_pretty_` recounts partitions on print. At the target scale (>100M cells) these
are repeated full-graph evaluations. Decide: acceptable cost for now (superfluous to
change), or worth restructuring so per-element facts are computed once per resolution?
Blocked on the renderer-lifecycle decisions (repeated-show stability, bbox lifecycle)
because any restructuring should fall out of the lifecycle those tickets settle.

## Answer

Worth restructuring — but the render semantics are deliberate, so the fix is caching
and fusion, not redesign. Baseline evidence from the in-session probe (100-point
fixture, dask scheduler-start counter): steady-state plain re-show cost 4 full passes
per points element regardless of colour column (resolve-time bounds, canvas extent,
canvas count, aggregation); renderer build added 2 (no column) to 5-6 (numeric column)
one-off passes; every post-show print cost 1 (count) after an initial 2. The design
centre is interactive iteration at 1-2M points per sample plot.

Rulings, per pass:

- **Canvas extent and count (per-render)**: semantics are deliberate — canvas
  extent from the element's own bounds, pixel dimensions from point density;
  recorded as ADR 0006 plus a `Canvas` glossary entry in `.agents/CONTEXT.md`. Cost
  fix: compute both once at first render in a single fused `dd.compute`, cached on
  the renderer, counting the frame the render path actually draws — the null-dropped
  one — so the repr describes the drawn points and computes nothing.
  → `.agents/issues/points-render-cost/issues/01`.
- **Colour-column passes at build (null check, nunique, uniques)**: fused
  plotting-locally — null+nunique in one graph execution; discrete columns cast to
  a known categorical before style/cmap resolution so the shared helpers' fast
  paths fire without compute. Implemented together with the colour-fixes effort,
  cross-referenced both ways.
  → `.agents/issues/colour-fixes/issues/03-colour-column-single-pass.md`.
- **Draw-order size sort (full unfiltered `len` per element)**: handler-owned and
  being fixed elsewhere — out of this effort's scope; the handler module is not to
  be touched.
- **Empty-selection `head(1)` check**: a correctness defect, not a cost item —
  split out as ticket 11 (empty first partition silently skips the element).
- **Resolve-time bounds**: bbox-lifecycle territory, not this ticket. Settled there:
  element bounds are cached on the shared spatial context and computed once per plot.
- **Repr**: stays otherwise as-is; bbox-computation timing is outside the plotting
  module's purview. Post-show prints are compute-free via the cached facts.
- **Render-time categorize passes (unknown-categories `astype`) and the unused
  continuous-column uniques in `tools/_colors.py`**: recorded facts for the
  colour-fixes / upstream efforts, not this ticket.

Scope note carried into the hand-off: fusing bounds with the count requires an
additive fused entry point on the shared points-bounds and shapes-bounds helpers,
widening this ruling's `src/sidus/plotting/` fence by those two helpers.

End state at the target envelope: steady-state re-show = aggregation only; post-show
print = no pass at all; colour-column build passes drop from 3 to 1-2. Hand-off
effort: `.agents/issues/points-render-cost/`.

## Comments

- The canvas half of this ruling has shipped and is measured on the fixture at one
  fused pass per renderer lifetime, one aggregation per re-show, and zero passes per
  post-show print. `../../points-render-cost/issues/01-canvas-fact-caching.md` is
  closed.
- The colour-column half has not shipped. Renderer build still pays the all-null
  check, the discreteness decision, and the colour-key uniques as three separate
  passes; that work stays at
  `../../colour-fixes/issues/03-colour-column-single-pass.md`.
