# Colour fixes

Status: ready-for-agent

Implement the accepted colour-contract fixes from the 2026-08-25 plotting review
triage. The decisions, live-probe evidence, and rejected alternatives are recorded in
the triage's resolved grilling tickets — read the linked ticket before implementing:

- [Boundary colours agree with fill colours](../plotting-review-triage/issues/03-boundary-colour-agreement.md)
- [Datashader alpha unit semantics](../plotting-review-triage/issues/04-datashader-alpha-units.md)

Vocabulary (renderer, resolved state, viewport, canvas, selection) is defined in
`.agents/CONTEXT.md`. Constraints carried from the triage map: root causes only, no
downstream guards; changes stay inside the plotting subpackage; every verification
command goes through `uv run`; warnings are errors in pytest.

## Problem Statement

Two confirmed colour defects make sidus spatial plots visually lie or behave
unpredictably:

1. When shapes are coloured by a discrete column, polygon outlines can take a
   *different category's colour* than their own fill. Any pre-categorised annotation
   column whose category order is not lexicographic — the common real input, e.g.
   natsorted leiden clusters — permutes outline colours against fills, so cell
   boundaries visually contradict the annotation they are meant to reinforce.

2. On the datashader backend, the meaning of `alpha` depends on Python numeric type:
   `alpha=1.0` renders fully opaque while `alpha=1` renders at ≈0.4% opacity. Values
   above the fractional range pass through unvalidated, `min_alpha` never converts at
   all, and with `backend="auto"` the same user kwarg silently changes unit semantics
   as data size flips the backend choice.

## Solution

1. Outlines always agree with fills: the boundary path reuses the exact categorical
   coding and normalization range the fill was coloured by, so per-geometry outline
   colour equals fill colour for every category order, and the accidental extra
   opacity nudge on column-coloured boundaries is removed.

2. Alpha follows one value-based dual-unit contract on both datashader styles: any
   value up to 1.0 is an opacity fraction (matplotlib convention), values above 1 up
   to 255 are raw datashader units, anything outside [0, 255] raises a clear sidus
   error at configuration time. `min_alpha` obeys the same rule, so the two opacity
   knobs never mix units and the contract is independent of data size and backend
   selection.

## User Stories

1. As a spatial-omics analyst, I want polygon outlines coloured by a discrete column
   to match the fill colour of the same category, so that cell boundaries visually
   reinforce the annotation rather than contradict it.
2. As a spatial-omics analyst, I want pre-categorised annotation columns with
   non-lexicographic category order (e.g. natsorted leiden clusters) to colour
   outlines correctly, so that the common real-world input is safe, not only plain
   string columns.
3. As a spatial-omics analyst, I want outline colours normalized over the same range
   as the fills even when some categories have no boundary-bearing geometries (mixed
   point/polygon elements), so that a partial subset never shifts the outline colour
   scale.
4. As a spatial-omics analyst, I want continuous-column outlines normalized over the
   full column's range, so that outline shading sits on the same scale as the fills.
5. As a spatial-omics analyst, I want column-coloured boundaries drawn at exactly the
   edge alpha I configured, so that opacity is predictable and consistent with the
   no-column boundary path.
6. As a sidus user, I want `alpha=1` and `alpha=1.0` to both mean fully opaque on
   datashader plots, so that the value's meaning does not depend on Python numeric
   type.
7. As a sidus user, I want any alpha value at or below 1.0 treated as an opacity
   fraction, so that the matplotlib-style convention used elsewhere in sidus carries
   over to the datashader backend.
8. As a sidus user, I want alpha values above 1 up to 255 passed to datashader as raw
   units, with floats cast to integers, so that native datashader tuning stays
   available.
9. As a sidus user, I want `min_alpha` to follow the same dual-unit rule as `alpha`
   on both the continuous and discrete datashader styles, so that the two opacity
   knobs never mix units on one plot.
10. As a sidus user, I want alpha or `min_alpha` values outside [0, 255] to raise a
    clear sidus error instead of being clamped or passed through, so that mistakes
    surface at configuration time rather than as silently wrong renders.
11. As a sidus user, I want my alpha kwarg to mean the same thing whether
    `backend="auto"` picks geopandas or datashader for my data size, so that plots do
    not change opacity semantics as my dataset grows.
12. As a sidus maintainer, I want the new validation raised through the Sidus
    log-then-raise pattern, so that failures are consistent with the package's
    exception style and traceable in logs.
13. As a sidus maintainer, I want pinning tests for fill/outline agreement and for
    the alpha contract in the spatial-plots suite, so that neither contract can
    regress silently.
14. As a sidus maintainer, I want the fixes confined to the plotting subpackage, so
    that shared colour helpers keep their behaviour for every other consumer.
15. As an AFK implementation agent, I want this effort implemented together with the
    points-render-cost single-pass colour-column ticket, so that the shared points
    renderer factory is reworked once, coherently, instead of twice.

## Implementation Decisions

- **Boundary colouring reuses the fill's coding.** At the geopandas shapes renderer's
  boundary-drawing step, category codes come from the colour column's own categorical
  codes — every discrete column is categorical by the time renderers resolve, because
  column-to-category conversion runs during renderer resolution. The independent
  re-coding built from a sorted set of the boundary-bearing geometries' values is
  deleted, not repaired.
- **Normalization is pinned to the fill's full range.** The boundary line
  collection's norm covers the range the fill normalizes over — zero through
  `n_categories - 1` for categorical columns, full-column min/max for continuous
  columns — never autoscaled from the boundary subset. This also closes the latent
  divergence on mixed point/polygon elements where a category has no polygonal
  members.
- **The edge-alpha nudge is removed.** Column-coloured boundaries draw at the
  configured edge alpha unchanged, matching the no-column boundary path; the
  `+ 0.1` bump was unintended.
- **Alpha is value-based dual-unit, converted at style construction.** At the
  datashader style's construction/validation seam: any value at or below 1.0 — int or
  float — is a fraction scaled to 0–255 (`alpha=1` means opaque; raw datashader 1
  becomes unreachable, a value nobody plausibly wants). Values in (1, 255] are raw
  datashader units, floats cast with `int()`. Values outside [0, 255] raise
  `SidusValueError` via the log-then-raise pattern; no clamping.
- **`min_alpha` gets the identical conversion and validation on both datashader style
  classes** (continuous and discrete). This is faithful to datashader itself, which
  documents `min_alpha` in [0, 255], the same units as `alpha`.
- **Scope fence.** Changes stay inside the plotting subpackage; no edits to the
  shared colour helpers, the shared discreteness predicate, or the element handlers.
- **Coordinated implementation.** This effort is implemented together with the
  points-render-cost ticket
  [02-colour-column-single-pass](../points-render-cost/issues/02-colour-column-single-pass.md):
  its known-categorical cast at the points renderer factory is the seam the
  render-time categorize passes need, and both rework the same factory code. That
  ticket remains owned by its own effort; this spec covers the two colour contracts
  only.
- Root causes only — no downstream guards or compensating checks at consuming sites.

## Testing Decisions

- A good test asserts **external behaviour at the highest existing seam**: the
  colours actually drawn on the matplotlib axes, the style state produced from user
  kwargs, and the exceptions raised — never the internals of the recoding or the
  conversion arithmetic.
- Boundary agreement pin: through the real `SpatialPlot` → `show()` seam with the
  synthetic SpatialData fixtures, per-geometry fill RGBA equals outline RGBA for a
  categorical column with non-lexicographic category order (the probe pattern
  recorded in triage ticket 03).
- Alpha contract pins: `alpha=1` and `alpha=1.0` resolve to the same style state
  (opaque, 255); fractional and raw `min_alpha` both land in datashader units on both
  style classes; out-of-domain values raise `SidusValueError`.
- Tests are owned by the spatial-plots test suite. Prior art is that suite's existing
  class-grouped behavioural tests: `mock_sdata`-family fixtures, parametrization,
  `caplog` on the `sidus` logger for logger-routed messages, Agg matplotlib backend,
  synchronous dask.
- Warnings are errors in pytest; every command runs through `uv run`. Validation is
  the narrowest pytest nodes covering the change plus `ruff check` /
  `ruff format --check` on changed files.

## Out of Scope

- The points-render-cost tickets themselves (canvas fact caching; the single-pass
  colour-column build). Ticket 02 there is implemented *together with* this effort
  but stays ticketed and tracked under its own effort.
- Deterministic channel colour palettes — the hash-seed-dependent ordering
  originates upstream in the shared colour tools, closed out of the triage's scope
  (triage ticket 05).
- Migrating the plotting subpackage's other bare stdlib raises to the Sidus
  exception pattern (triage ticket 08, closed out of scope). Only raises introduced
  or touched by this effort follow the pattern.
- The `scheme` classification redesign — specced separately at
  `../scheme-classification/spec.md`.
- Renderer lifecycle fixes — their own effort at `../renderer-lifecycle-fixes/`.
- Tutorial, notebook, and documentation updates.

## Further Notes

- The full decision trail, including declined alternatives (documenting ints as raw
  datashader units; keeping the boundary re-coding with a sort fix), lives in the
  triage map at `../plotting-review-triage/map.md` and its resolved tickets 03
  and 04.
- After this spec is implemented, every accepted fix from the 2026-08-25 plotting
  review triage has a live hand-off: renderer-lifecycle-fixes (tickets 01/02/11),
  points-render-cost (ticket 07), scheme-classification (ticket 06), and colour-fixes
  (tickets 03/04).
