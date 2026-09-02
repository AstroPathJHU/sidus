# Colour fixes

Status: in-progress (ticket 01 landed; 02 and 03 open)

Implement the accepted colour-contract fixes from the 2026-08-25 plotting review
triage, together with the renderer-factory restructuring they share code with. The
decisions, live-probe evidence, and rejected alternatives are recorded in the triage's
resolved grilling tickets — read the linked ticket before implementing:

- [Boundary colours agree with fill colours](../plotting-review-triage/issues/03-boundary-colour-agreement.md)
- [Datashader alpha unit semantics](../plotting-review-triage/issues/04-datashader-alpha-units.md)
- [Per-show dask cost](../plotting-review-triage/issues/07-per-show-dask-cost.md) — ticket 03 only

Ticket 03 was moved here from the `points-render-cost` effort so that all three
tickets reworking the shared renderer factory sit under one dependency graph; that
ruling still owns the decision, and its sibling canvas-fact-caching ticket stays in
`points-render-cost`.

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
    the alpha contract at the seams that own those behaviours, so that neither
    contract can regress silently.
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
- **The alpha error is a named plotting exception.** Validation raises a new
  `SidusValueError` subclass added to the plotting exceptions module and exported
  from the exceptions package, following `AxesInputError` — the closest prior art,
  since both report a bad user kwarg passed to a plot. The message constant lives on
  the exception class, not on the style. The alternative idiom — raising
  `SidusValueError` directly with a message `ClassVar` on the style, as the query
  package does — was considered and declined: a named type keeps the failure
  catchable and discoverable alongside the other plotting input errors.
- **Scope fence.** Changes stay inside the plotting subpackage, with one carve-out:
  the plotting exceptions module and its package export, per the decision above. No
  edits to the shared colour helpers, the shared discreteness predicate, or the
  element handlers.
- **The three tickets land as one unit.** No ticket gates another — they touch
  disjoint code (ticket 01 the geopandas boundary path, ticket 02 the datashader
  style classes, ticket 03 the points renderer factory) — so all three carry
  `Blocked by: None`. They share an effort because the factory is reworked once,
  coherently, rather than twice: ticket 03's known-categorical cast is the seam the
  render-time datashader categorize passes need. Land them together, not piecemeal.
- **Ticket 03 keeps its own narrower fence.** Its inherited constraint — no edits to
  the element handlers, the shared utils, or the shared colour tools — is stricter
  than this effort's fence and continues to apply to that ticket.
- Root causes only — no downstream guards or compensating checks at consuming sites.

## Testing Decisions

- A good test asserts **external behaviour at the lowest seam that owns it**,
  internal seams included (current `/tdd` guidance; supersedes the highest-seam rule
  this spec was written under): the colours actually drawn on the matplotlib axes,
  the style state produced from user kwargs, and the exceptions raised — never the
  internals of the recoding or the conversion arithmetic. Exhaustive behaviour
  matrices live at the owning layer; higher entry points are pinned only for the
  delta they add.
- Boundary agreement pins are owned by the shapes-render suite
  (`tests/plotting/_spatial/test__shapes_render.py`), driven through the module's
  stable interface — `ShapesRendererFactory.resolve_renderer` → `render()` — with
  the synthetic SpatialData fixtures: per-geometry fill RGBA equals outline RGBA for
  a categorical column with non-lexicographic category order (the probe pattern
  recorded in triage ticket 03). The plot-level suite carries no boundary matrix;
  its existing pins that a `shapes_kwargs` column reaches the resolved style cover
  the plot seam's delta.
- Alpha contract pins are owned by the shapes-styles suite
  (`tests/plotting/_spatial/test__shapes_styles.py`), the seam that owns style
  construction and validation: `alpha=1` and `alpha=1.0` resolve to the same style
  state (opaque, 255); fractional and raw `min_alpha` both land in datashader units
  on both style classes; out-of-domain values raise the named `SidusValueError`
  subclass. The plot-level suite adds at most one pin that a user kwarg reaches the
  style unchanged.
- **An existing test must be retired, not left green.** The shapes-render suite pins
  the boundary-alpha clamp that exists only because of the `+ 0.1` nudge. Removing
  the nudge leaves that test passing while asserting nothing — a lying test. Delete
  it, and let the new "boundaries draw at exactly the configured edge alpha" pin
  replace it.
- **The lowest owning seam is still an interface, not a private method.** Pins enter
  through `resolve_renderer` → `render()` or style construction and assert observable
  state; calling the renderer's private boundary methods directly remains
  implementation-coupled drift. The one surviving private-seam test predates this
  effort and stays as it is — refactoring it is out of scope.
- Prior art is the class-grouped behavioural tests in the `_spatial` suites:
  `mock_sdata`-family fixtures, parametrization, `caplog` on the `sidus` logger for
  logger-routed messages, Agg matplotlib backend, synchronous dask.
- Warnings are errors in pytest; every command runs through `uv run`. Validation is
  the narrowest pytest nodes covering the change plus `ruff check` /
  `ruff format --check` on changed files.

## Out of Scope

- The canvas fact caching ticket, which stays in the `points-render-cost` effort.
  Only the single-pass colour-column ticket moved here (as ticket 03).
- Deterministic channel colour palettes — the hash-seed-dependent ordering
  originates upstream in the shared colour tools, closed out of the triage's scope
  (triage ticket 05).
- Migrating the plotting subpackage's other bare stdlib raises to the Sidus
  exception pattern (triage ticket 08, closed out of scope). Only raises introduced
  or touched by this effort follow the pattern.
- The `scheme` classification redesign — specced separately at
  `../scheme-classification/spec.md`.
- Renderer lifecycle fixes — handled as their own effort, since completed; its
  ticket directory has been removed.
- Tutorial, notebook, and documentation updates.

## Amendments (2026-08-26)

Ben's bbox-lifecycle refactor (commit `1ba6826` and follow-ups) landed on top of
ticket 01 and touched this effort's ground. Recorded so a later agent does not read
the original text as still current:

- **The scope fence widened, by ruling not by drift.** Ticket 01's own edits stayed
  inside `src/sidus/plotting/`. The refactor around it did not: `tools/spatial.py`
  (`_geom_to_point` defaults to `inplace=False` and returns a copy),
  `tools/handlers/_annotated.py` (`bbox_from_shapes_model`),
  `utils/_spatial.py` (new `bbox_from_shapes_model`), and
  `tools/elements/_request_parsers.py` (a `_validate_coordinate_system` call at
  non-table element parse). Ticket 03's stricter inherited fence — "no edits to
  `tools/handlers/`, `utils/_utils.py`, or `tools/_colors.py`" — is unchanged and
  still applies to that ticket; it was not the thing that moved.
- **`vmin` / `vmax` are now declared `GeomStyle` fields**, not loose kwargs. Ticket
  02's note that "`alpha` is not a field on the shared shape style" still holds for
  alpha, but the same reasoning no longer applies to `vmin`/`vmax`. Their field
  docstrings are placeholders and need writing.
- **`DatashaderStyle.compute_canvas_size` no longer exists.** It was deleted and its
  work moved onto `DatashaderRender` (`n_points`, `_cached_bounds`, `_get_canvas_size`).
  Ticket 03 does not reference it, but any agent picking up ticket 02 will be editing
  the same style classes the refactor just reshaped — re-read them before planning.
- **Ticket 01's "lands as one unit" coordination decision is spent.** Ticket 01
  landed alone; 02 and 03 remain. Land 02 and 03 together if convenient, but the
  factory has already been reworked once, so the original rationale no longer binds.
- **`bbox` tuples are `(ymin, ymax, xmin, xmax)`,** not `(xmin, xmax, ymin, ymax)` —
  `BBox.from_input`'s documented order. Worth checking before writing any extent
  assertion for tickets 02/03; it is easy to write a passing-looking pin with the axes
  transposed.

## Amendments (2026-09-02)

The project's testing guidance changed after ticket 01 landed: pins belong at the
**lowest seam that owns the behaviour** — internal seams included — with exhaustive
matrices at the owning layer and higher entry points pinned only for their delta
(the `/tdd` skill). The Testing Decisions above are rewritten to that rule; the
original text asked for pins at the highest existing seam. Consequences:

- Ticket 01's boundary-agreement pins moved from
  `tests/plotting/test_spatial_plots.py` (`SpatialPlot` → `show()`) into
  `tests/plotting/_spatial/test__shapes_render.py`
  (`TestGeometryRendererBoundaryColors`), driven through
  `ShapesRendererFactory.resolve_renderer` → `render()`. The assertions — drawn
  fill RGBA equals outline RGBA, boundaries at the configured edge alpha — are
  unchanged, and a throwaway probe reintroducing the recoding and the nudge
  confirmed the moved pins still fail against the original defects.
- Tickets 02 and 03 already state their pins at the owning seams (the shapes-styles
  suite; the points factory seam in the shapes-render suite) and needed no edits.
- Ticket 01's outstanding `vmin` / `vmax` field docstrings are written; nothing on
  that ticket remains open.

## Further Notes

- Re-verified live against the current source (2026-08-25, spec readiness check):
  `alpha=1` resolves to 1 while `alpha=1.0` resolves to 255; `alpha=300.0` and
  `alpha=-5` pass through unconverted and unvalidated; `min_alpha=0.2` is never
  converted. A user `alpha=1` travels in the shape style's kwargs and reaches *both*
  style classes — fully opaque under geopandas, ~0.4% opaque under datashader — so
  user story 11's cross-backend divergence is demonstrated, not merely inferred.
- `alpha` is not a field on the shared shape style; it is declared separately on the
  geopandas geometry style and the datashader style. The two contracts therefore do
  not share a field, and `edgealpha` exists only on the geopandas side — so the
  boundary fix and the alpha fix cannot leak into one another.
- The full decision trail, including declined alternatives (documenting ints as raw
  datashader units; keeping the boundary re-coding with a sort fix), lives in the
  triage map at `../plotting-review-triage/map.md` and its resolved tickets 03
  and 04.
- After this spec is implemented, every accepted fix from the 2026-08-25 plotting
  review triage has a hand-off: renderer-lifecycle-fixes (tickets 01/02/11, since
  completed and its ticket directory removed), points-render-cost (ticket 07),
  scheme-classification (ticket 06), and colour-fixes (tickets 03/04).
