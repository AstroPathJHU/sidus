# Boundary colours agree with fill colours

Type: grilling
Status: resolved

## Question

`ShapesGeomRender._column_boundaries` (`_shapes_render.py:90-127`) rebuilds
string-category codes from `sorted(set(colors))` over only the geometries with
non-empty boundaries, while fills are coloured by the column's categorical codes. For
non-lexicographic category order an outline can take another category's colour (probe,
2026-08-25 session: categories `['z','a','m']` → fill and outline colours permuted per
cell). Confirm live; if real, the source is the independent re-coding rather than
reusing the fill's category codes and normalization — decide implement vs superfluous.
Side detail to settle in passing: boundaries draw with
`alpha=min(1.0, edgealpha + 0.1)` — is the `+ 0.1` intended?

## Answer

Real defect; implement the root-cause fix (decided with Ben, 2026-08-25).

- Confirmed live (fixture-backed probe through the real `SpatialPlot` →
  `ShapesGeomRender.render()` seam, `mock_sdata`, this session): a plain string
  column agrees on every category (both paths sort lexicographically — strings are
  converted by `_column_to_category`, which sorts). A pandas `Categorical` with
  categories `['Tumor','CD8','Treg','Macrophage']` permutes three of four outline
  colours against the fills; `Treg` agrees only because it sits at index 2 in both
  orders. Trigger population is the common real input: pre-categorised annotation
  columns with non-lexicographic category order (e.g. natsorted leiden clusters).
- Root cause: `_column_boundaries` (`_shapes_render.py:113-116`) independently
  re-codes with `sorted(set(colors))` over only boundary-bearing geometries instead
  of reusing the coding the fill was coloured by. The same seam also normalizes
  (`set_array` autoscale) over that subset, a latent second divergence on mixed
  point/polygon elements where a category has no polygonal members.
- Fix shape: reuse the fill's coding — take codes from the column itself
  (`data[col].cat.codes`; every discrete column is categorical once
  `resolve_renderer` runs `_column_to_category`), and pin the `LineCollection` norm
  to the full range the fill normalizes over (categorical: `0..n_categories-1`;
  continuous columns: full-column min/max), not the boundary subset.
- Side detail: the `alpha=min(1.0, edgealpha + 0.1)` nudge is not intended — drop
  it; column boundaries use `edgealpha` unchanged, matching the no-column path at
  `_shapes_render.py:141`.
- Pinning test (for the hand-off, owned by `tests/plotting/test_spatial_plots.py`):
  per-geometry fill RGBA equals outline RGBA through the real `SpatialPlot` seam for
  a categorical column with non-lexicographic category order (probe pattern from
  this session).
- Hand-off: a new colour-fixes effort, batched with the outcomes of tickets 04–06
  once they resolve; not `renderer-lifecycle-fixes`. Implementation stays beyond
  this map.

## Comments

- 2026-08-25 (from ticket 07): implement the colour-fixes hand-off together with
  `.agents/issues/colour-fixes/issues/03-colour-column-single-pass.md` — its
  known-categorical cast at the points renderer factory is the seam the render-time
  categorize passes need, and both rework the same factory code.
- 2026-08-25: colour-fixes hand-off specced at `.agents/issues/colour-fixes/spec.md`
  (`ready-for-agent`).
- 2026-08-25: spec readiness check re-verified this defect live against the
  current source; the spec and its ticket carry the decision unchanged.
  A follow-up amendment retires the existing shapes-render test that pins the
  `+ 0.1` clamp, which the fix would leave green but vacuous.
- 2026-08-25: the single-pass colour-column ticket moved from
  `points-render-cost` into `colour-fixes` (as ticket 03), so the three tickets
  reworking the shared renderer factory sit under one effort. This ruling still
  owns its decision; ownership of the canvas-fact-caching ticket is unchanged.
- 2026-09-02: the testing guidance changed from highest-public-seam to lowest owning
  seam (`/tdd`), so the pinning test named in the Answer is now owned by the
  shapes-render suite (`tests/plotting/_spatial/test__shapes_render.py`), driven
  through `ShapesRendererFactory.resolve_renderer` → `render()` rather than
  `SpatialPlot` → `show()`; the fill-RGBA-equals-outline-RGBA assertion is
  unchanged, and `tests/plotting/test_spatial_plots.py` no longer carries it.
