# 01: Cache canvas facts on the renderer at first render

**What to build:** Re-showing an unchanged points plot runs only the datashader
aggregation, and printing it costs nothing. Today the datashader points renderer
recomputes two per-element facts on every render — the element-extent bounds and the
filtered point count — and the repr recounts the points on every print. Both facts are
immutable for the renderer's lifetime (renderers snapshot their frame at build, and
points renderers are deliberately not viewport-dependent per ADR 0006), so compute
them once at first render in a single fused graph execution, cache them on the
renderer, and reuse them on later renders and in the repr.

Ruled boundaries:

- **Fusing widens the fence by one helper.** The bounds half of the compute lives in
  the shared points-bounds helper in the spatial utils, which runs its own
  `dd.compute`. Give that helper an additive fused entry point returning bounds *and*
  row count from one execution (Ben, 2026-08-25). The existing function keeps its
  signature, return type, and behaviour for the element-handler caller, whose tests
  stay green unmodified; only the plotting caller moves to the fused form. Do not
  rebuild the helper's axis-presence handling or bbox construction inside the
  plotting module.
- **The empty-selection short-circuit survives.** Canvas sizing computes the count
  first and skips the bounds compute entirely at zero, returning a degenerate canvas
  so callers skip drawing. Fusing must not turn that into a bounds computation over
  an empty frame.
- **The repr reports the rendered frame** (Ben, 2026-08-25). Its canvas line uses the
  count of the frame the render path draws — the null-dropped frame — not the stored
  frame it counts today. Accepted, deliberate consequence: for a points element whose
  colour column contains nulls the printed `canvas_size` changes, to describe the
  points actually drawn. Before a first render the repr computes that count itself;
  afterwards it reuses the cached one and computes nothing.
- **Only the count is shared with the repr.** The repr keeps estimating against the
  live plot-context bbox and must never be fed the cached element bounds — that
  distinction between render canvas (element extent) and repr estimate (current view)
  is ADR 0006.
- **Canvas semantics unchanged**: element extent, density sizing, ascending
  aggregation ranges, origin-aware extent mapping.

Owned by the plotting-review triage's per-show dask cost ruling
(`../../plotting-review-triage/issues/07-per-show-dask-cost.md`). The colour-column
build passes are not this ticket — they moved to
`../../colour-fixes/issues/03-colour-column-single-pass.md`.

**Blocked by:** None (can start immediately).

**Skills:** `sidus-spatial-coordinate-systems`

**Status:** ready-for-agent

- [ ] A second plain `show()` triggers no bounds computation and no point count for
      points — only the aggregation executes; pinned through the `SpatialPlot` →
      `show()` seam following the suite's existing `mocker.spy` + `assert_not_called`
      pass-count pins.
- [ ] `print(plot)` after a show triggers no dask pass for the canvas-size line.
- [ ] First render computes the bounds and the count once each, in one fused graph
      execution.
- [ ] For a points element with a partially-null colour column, the printed canvas
      line matches the rendered canvas — the new contract, pinned directly.
- [ ] The shared points-bounds helper gains a fused bounds-and-count entry point; its
      existing function is unchanged and its existing spatial-utils tests pass
      unmodified.
- [ ] The empty-selection path behaves exactly as today: no bounds compute, no
      drawing, no new error.
- [ ] `update_points_style` / `add_points` still clear the renderer, and the next show
      recomputes fresh facts.
- [ ] Rendered output identical before and after (existing points smoke tests
      unchanged).
- [ ] Targeted pytest and ruff pass warnings-clean.
