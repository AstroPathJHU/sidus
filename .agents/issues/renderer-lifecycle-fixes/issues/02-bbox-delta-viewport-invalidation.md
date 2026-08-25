# 02: Bbox-delta viewport invalidation

**What to build:** After a plot has been shown, adding an element that widens the
auto bbox makes the next `show()` draw the full new extent: the image and labels
renderers are rebuilt against the new viewport (crop and multiscale choice), and the
shown figure extent reflects the widened union. The invalidation is a bbox-delta
check at the resolve seam — the only place a bbox change is observable — clearing
only the viewport-dependent image/labels layers. Shapes and points renderers are
deliberately untouched: their caches remain valid under every reachable bbox
transition (the auto bbox only widens; a user-supplied bbox never changes), and the
granular per-layer clears are a designed feature of the schema-preview workflow.
Full census and the recorded narrowing caveat in the spec's second linked ticket.

**Blocked by:** None (can start immediately).

**Skills:** `sidus-spatial-coordinate-systems`

**Status:** ready-for-agent

- [ ] After `show()`, an `add_*` that widens the auto bbox causes the next `show()`
      to rebuild image renderers and display the widened extent — pinned in the
      spatial-plots test suite.
- [ ] The clear fires only when the resolved bbox actually changed; a plain re-show
      with an unchanged bbox reuses all cached renderers.
- [ ] Shapes and points renderers are not cleared by bbox changes; the existing
      clear-spy tests pass unchanged.
- [ ] Targeted pytest and ruff pass warnings-clean.
- [ ] Element-owned bounds are cached so a re-resolution with an unchanged element
      set reuses them instead of recomputing per element; design the invalidation
      here — bounds recompute stays coupled to genuine element changes (added
      2026-08-25 from triage ticket 07, see Comments).

## Comments

- 2026-08-25 (from triage ticket 07's probe): census correction — the render-path
  datashader canvas never reads `plot_context.context.bbox` live; only the repr
  passes it in (`_shapes_render.py:187-189`). Render derives the canvas from the
  element's own bounds by design (ADR 0006), so the "canvas reads bbox live" line
  in ticket 02's census does not hold for render. Probe evidence:
  `_resolved_consumed` behaves as designed (handler rebuilt once after each show),
  so consecutive plain shows re-resolve and re-pay the per-element bounds compute
  (`utils/_spatial.py:430`); a show → print → show sequence reuses the resolution.
  Ben's ruling on ticket 07 added the cached-bounds work item above; bounds must
  still be recomputed whenever re-resolution reflects genuine element changes.
