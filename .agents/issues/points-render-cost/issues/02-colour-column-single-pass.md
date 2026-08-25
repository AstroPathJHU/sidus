# 02: One eager pass per colour column at renderer build

**What to build:** `PointsRendererFactory.resolve_renderer`
(`_shapes_render.py:513-532`) runs up to three separate full-graph passes over the
colour column at renderer build: the all-null bail-out (`isnull().all().compute()`,
line 523), the discreteness decision (`series.nunique().compute()` inside the
shared `_is_discrete`, `utils/_utils.py:133-135`, numeric columns only), and the
colour-key uniques (`as_known()` / `dropna().unique()` inside
`validate_dataframe_cmap`, `tools/_colors.py:466-475`). Restructure the factory —
plotting-local only — so the shared helpers' existing fast paths answer without
computing:

- Fuse the null check and discreteness into one graph execution for numeric
  columns: `dd.compute(series.nunique(), series.isnull().all())`.
- For a column resolved discrete, build a known categorical dtype and apply it to
  the frame before `_is_discrete` / `_resolve_cmap` / renderer construction:
  numeric-discrete uses one uniques pass to construct the dtype; string and
  unknown-categorical columns get one `as_known()`-equivalent pass whose empty
  result doubles as the all-null bail-out. `_is_discrete` then short-circuits on
  dtype, `_colors.py` reads categories from the dtype — no further compute — and
  datashader receives known categories.
- Known-categorical columns keep the explicit `isnull().all()` check: dtype
  categories do not prove non-null data.

Pass budget at build (numeric-discrete was 3): numeric-discrete 2, string and
unknown-categorical 1, known-categorical 1, continuous-numeric 1 fused pass plus
the `_colors.py` construct-time uniques pass — that unused continuous pass
originates in `tools/_colors.py` (out of scope here; recorded as an upstream fact
in ticket 07).

**Implement together with the colour-fixes effort** (triage tickets
`../../plotting-review-triage/issues/03-boundary-colour-agreement.md` and
`04-datashader-alpha-units.md`): the known-categories cast is the seam that effort
needs for the render-time datashader categorize passes, and both rework the same
factory code. Cross-referenced from those tickets.

**Blocked by:** None within this effort; coordinate with colour-fixes at
implementation time.

**Status:** ready-for-agent

- [ ] Renderer build for a numeric-discrete colour column runs at most two dask
      passes, string/categorical at most one — pinned in the spatial-plots test
      suite.
- [ ] An all-null colour column still yields no renderer.
- [ ] Discrete/continuous classification unchanged (dtype short-circuits, `< 50`
      threshold) and rendered output identical (existing smoke tests).
- [ ] The frame handed to `DatashaderRender` carries known categories for discrete
      columns.
- [ ] No edits to `tools/handlers/`, `utils/_utils.py`, or `tools/_colors.py`.
- [ ] Targeted pytest and ruff pass warnings-clean.
