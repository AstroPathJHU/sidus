# 03: One eager pass per colour column at renderer build

**What to build:** Resolving a points renderer for a colour column costs at most two
eager dask passes instead of three. Today `PointsRendererFactory.resolve_renderer`
(`plotting/_spatial/_shapes_render.py`) triggers up to three separate full-graph
passes over the colour column at build: the all-null bail-out
(`isnull().all().compute()`), the discreteness decision (`nunique().compute()` inside
the shared `_is_discrete`, numeric columns only), and the colour-key uniques
(`as_known()` / `dropna().unique()` inside `validate_dataframe_cmap`). Restructure the
points factory — plotting-local only — so the shared helpers' existing fast paths
answer without computing:

- Fuse the null check and the discreteness decision into one graph execution for
  numeric columns: `dd.compute(series.nunique(), series.isnull().all())`. Fuse only
  when the discreteness answer actually needs `nunique` — an explicit
  `style.categorical` or a `scheme` kwarg already short-circuits `_is_discrete`
  without compute, and those cases must not start paying for a `nunique` nobody
  reads. In them, the null check runs alone.
- For a column resolved discrete, build a known categorical dtype and apply it to the
  frame before `_is_discrete` / `_resolve_cmap` / renderer construction:
  numeric-discrete uses one uniques pass to construct the dtype; string and
  unknown-categorical columns get one `as_known()`-equivalent pass whose empty result
  doubles as the all-null bail-out. `_is_discrete` then short-circuits on dtype, the
  cmap validator reads categories from the dtype — no further compute — and datashader
  receives known categories.
- Known-categorical columns keep the explicit `isnull().all()` check: dtype categories
  do not prove non-null data.

Ruled boundaries:

- The restructuring lives in the points factory's own resolve path. The shared base
  factory's `_is_discrete` / `_resolve_cmap` keep their present behaviour for the
  geopandas shapes path, which resolves eager GeoDataFrames and pays none of these
  costs. Changing the shared base to serve the points fix is out of scope.
- The re-typed frame is a local rebind handed to `DatashaderRender`; the frame the
  points handler owns is never mutated in place, so repeated `show()` stays pure
  (renderer-lifecycle contract).
- Pass budget at build (numeric-discrete was 3): numeric-discrete 2, string and
  unknown-categorical 1, known-categorical 1, continuous-numeric 1 fused pass plus the
  cmap validator's construct-time uniques pass — that unused continuous pass
  originates in `tools/_colors.py` (out of scope here; recorded as an upstream fact in
  the owning ruling).

Owned by the plotting-review triage's per-show dask cost ruling
(`../../plotting-review-triage/issues/07-per-show-dask-cost.md`), and moved into this
effort from `points-render-cost` so the three tickets that rework the shared renderer
factory sit under one dependency graph. The known-categories cast is the seam this
effort's datashader work builds on.

**Blocked by:** None. No ticket in this effort gates another — the three touch
disjoint code (this one the points factory, `01` the geopandas boundary path, `02` the
datashader style classes). They share an effort because they must land as one unit per
the spec's coordination decision, not because they queue behind each other. Ticket
`02` edits the datashader style classes the same resolve path constructs, so sequence
the edits to avoid collision.

**Skills:** `sidus-dataflow-management`

**Status:** ready-for-agent

- [ ] Renderer build for a numeric-discrete colour column runs at most two dask
      passes, string/categorical at most one — pinned through the `SpatialPlot` →
      `show()` seam following the suite's existing pass-count pins, which spy on the
      named compute with `mocker.spy` and assert `call_count` / `assert_not_called`.
- [ ] A column whose discreteness is already settled by an explicit `categorical` or
      `scheme` kwarg pays no `nunique` pass.
- [ ] An all-null colour column still yields no renderer, for numeric, string, and
      known-categorical dtypes.
- [ ] Discrete/continuous classification unchanged (dtype short-circuits, `< 50`
      threshold) and rendered output identical (existing smoke tests).
- [ ] The frame handed to `DatashaderRender` carries known categories for discrete
      columns, and the handler-owned frame is unchanged after resolution.
- [ ] No edits to `tools/handlers/`, `utils/_utils.py`, or `tools/_colors.py`
      (constraint inherited from the per-show dask cost ruling).
- [ ] Targeted pytest and ruff pass warnings-clean.
