# 01: Cache canvas facts on the renderer at first render

**What to build:** Re-showing an unchanged points plot runs only the datashader
aggregation, printing it costs nothing, and an empty or degenerate selection draws
nothing instead of crashing. Canvas facts — the element's transformed extent and the
count of the frame the render path draws — come back from one fused execution at the
renderer's first render and are cached for its lifetime. Emptiness is decided in the
render path rather than by a pre-count at the layer, so the layer builds a renderer
for every element and an empty selection leaves a draw-nothing renderer behind. A
cache entry is not proof of a drawable canvas: a zero count, an empty bbox, and a
zero-area extent (single point, or a selection collapsed onto one x or y) all have to
be recognised where the cached extent becomes a canvas range, so the render returns
before building a canvas and the repr prints its placeholder rather than doing
arithmetic on absent bounds or handing datashader a zero-width range.

Ruled boundaries:

- **Emptiness is decided in the render path** (restoring the triage's original
  ruling). The bounds half of the fused pass is only correct on the transformed
  frame — fusing at the layer would force an early transform, and transforming just
  the bbox is wrong under non-linear transforms — so the render path is the one seam
  where both facts are computable together.
- **One fused cached execution.** Count and bounds come from a single `dd.compute`
  at first render and are cached for the renderer's lifetime; no discarded passes,
  no recompute on re-show or print.
- **The repr reads only the cache.** Before a first render it prints the
  `Data Extent` placeholder; after, the canvas line derives from the cached extent
  and count of the rendered frame. The repr path never computes. It tracks the
  current view through invalidation — a spatial-context change clears all
  renderers — not by reading the live bbox.
- **The rendered-frame count is satisfied by construction**: the fused pass runs on
  the frame the render path draws, which the render path has already transformed and
  null-dropped, so the count is the drawn frame's without the pass needing to filter
  again. The shared helpers' `column` filter stays available for a caller holding an
  unfiltered frame; the renderer is not one.
- **Canvas semantics unchanged** (ADR 0006): element extent, density sizing,
  ascending aggregation ranges, origin-aware extent mapping.

Owned by the plotting-review triage's per-show dask cost ruling
(`../../plotting-review-triage/issues/07-per-show-dask-cost.md`). The colour-column
build passes are not this ticket — they remain at
`../../colour-fixes/issues/03-colour-column-single-pass.md`.

**Blocked by:** None (can start immediately).

**Skills:** `sidus-spatial-coordinate-systems`

**Status:** done

- [x] The points layer builds renderers with no emptiness pre-count, pinned at the
      layer's own seam.
- [x] First render computes bounds and count once, in one fused graph execution on
      the transformed, null-dropped frame, cached for the renderer's lifetime.
- [x] A second render and any post-render repr trigger no dask pass.
- [x] The zero-count branch in canvas construction is gone; zero-count renders
      return before a canvas is built.
- [x] `update_points_style` / `add_points` still clear the renderer, and the next
      show recomputes fresh facts.
- [x] Rendered output identical for non-empty selections; existing points smoke
      tests unchanged.
- [x] An empty selection (with and without a colour column, any partition layout)
      leaves a draw-nothing renderer that also **prints**: nothing on the axes, no
      warning, no crash from the repr reading absent cached bounds.
- [x] A zero-area extent (single point; selection collapsed onto one x or y) is
      padded to a minimum span and renders, rather than raising a bare
      `ZeroDivisionError`.
- [x] Test coverage at the owning seams: the renderer suite carries the fact-caching
      and repr matrix, the layer suite the renderer-retained delta, the spatial-utils
      suite the fused entry point's own contract, and the spatial-plots suite one
      show → show → print pin.
- [x] Targeted pytest and ruff pass warnings-clean.

## Comments

- The caching and fusion half is measured on the `mock_sdata` fixture: one fused
  bbox-helper call per renderer lifetime, one dask pass on a plain re-show (the
  aggregation), and zero passes on a post-show print. A partially-null colour column
  caches the null-dropped count, so the printed canvas describes the drawn points.
- Two defects surfaced after the gate was deleted, sharing one root cause — a
  populated cache was being read as proof of a drawable canvas — and both are fixed
  by naming that predicate once, so the render path and the repr ask the same
  question:
  - An empty selection with no colour column caches an empty bbox and a zero count.
    The render returned correctly, but the repr no longer took its placeholder branch
    and subtracted absent bounds, raising `TypeError`.
  - A zero-area extent reached datashader's scale-and-translate as a zero-width
    range and raised `ZeroDivisionError`. The grid-size helper already returned
    `(1, 1)` for a degenerate span; the missing half was the range.
- Ruled (Ben): a degenerate extent is **padded to a minimum span**, not skipped, so a
  single point still draws. The expansion follows matplotlib's convention for
  degenerate axis limits (a fixed fraction of the value's magnitude, or a small
  absolute span at zero) and is written locally, since matplotlib's own helper is
  deprecated for removal and warnings are errors here. It applies where the cached
  extent becomes a canvas range and an imshow extent so the two agree; the cached
  extent stays the element's own bounds, which is what ADR 0006 fixes.
- Adjacent but not owned here: a canvas that comes out 1x1 — every point at one
  coordinate — still raises the deliberate zero-span colormap error from the shading
  step. That is a colour-span contract with its own message and owner, not an extent
  defect, and the tests keep the two apart.
- An empty selection **with** a colour column is still dropped before the renderer is
  built, by the all-null bail-out in the points renderer factory. That bail-out is
  `../../colour-fixes/issues/03-colour-column-single-pass.md`'s seam; until it moves,
  the "with and without a colour column" half of the empty-selection criterion is met
  by two different mechanisms.
