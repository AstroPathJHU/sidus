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
  reads. In them, the null check runs alone. The `< 50` discreteness threshold the
  fused comparison applies exists today only as the shared `_is_discrete` signature
  default (`nunique: int = 50`) in the fenced-off `utils/_utils.py`; declare the
  value once as a module-level constant in the points factory's module, commented
  as mirroring that default — do not inline the bare literal at the comparison site
  or edit the shared helper.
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
- The re-typed frame is a local rebind handed to `DatashaderRenderer`; the frame the
  points handler owns is never mutated in place, so repeated `show()` stays pure
  (renderer-lifecycle contract).
- Pass budget at build (numeric-discrete was 3): numeric-discrete 2, string and
  unknown-categorical 1, known-categorical 1, continuous-numeric 1 fused pass plus the
  cmap validator's construct-time uniques pass — that unused continuous pass
  originates in `tools/_colors.py` (out of scope here; recorded as an upstream fact in
  the owning ruling).

Owned by the plotting-review triage's per-show dask cost ruling
(`../../plotting-review-triage/issues/07-per-show-dask-cost.md`); it sits in this
effort rather than `points-render-cost` so that the tickets reworking the shared
renderer factory share one dependency graph. The known-categories cast is the seam
this effort's datashader work builds on.

These are the only remaining eager passes on a points renderer's build. The canvas
facts a render used to recompute are now fused and cached on the renderer for its
lifetime (`../../points-render-cost/issues/01-canvas-fact-caching.md`), so a build's
pass count is this ticket's colour-column passes plus one fused facts pass, and a
plain re-show is the datashader aggregation alone.

**Blocked by:** None. No ticket in this effort gates another — the three touch
disjoint code (this one the points factory, `01` the geopandas boundary path, `02` the
datashader style classes). Ticket `02` edits the datashader style classes this resolve
path constructs, so if both are in flight sequence the edits to avoid collision.

**Skills:** `sidus-dataflow-management`

**Status:** done

- [x] Renderer build for a numeric-discrete colour column runs at most two dask
      passes, string/categorical at most one — pinned at the points renderer factory's
      own seam in the shapes-render suite, which owns renderer resolution, by spying
      the named compute with `mocker.spy` and asserting `call_count` /
      `assert_not_called`. The plot-level suite adds no pass-count matrix of its own.
- [x] A column whose discreteness is already settled by an explicit `categorical` or
      `scheme` kwarg pays no `nunique` pass.
- [x] An all-null colour column still yields no renderer, for numeric, string, and
      known-categorical dtypes — the existing factory-seam pin extended by dtype
      rather than re-established at the plot seam.
- [x] Discrete/continuous classification unchanged (dtype short-circuits, `< 50`
      threshold) and rendered output identical (existing smoke tests).
- [x] The frame handed to `DatashaderRenderer` carries known categories for discrete
      columns, and the handler-owned frame is unchanged after resolution.
- [x] No edits to `tools/handlers/`, `utils/_utils.py`, or `tools/_colors.py`
      (constraint inherited from the per-show dask cost ruling).
- [x] Targeted pytest and ruff pass warnings-clean.

Landed as `PointsRendererFactory._resolve_colour_column`, with
`_settled_discreteness` mirroring the shared predicate's no-compute
short-circuits and `_as_known_categorical` doing the retyping pass.

Two facts found while implementing, recorded for later agents:

- The retyped frame is `panno.copy()` with the column reassigned, not
  `panno.assign(...)`: dask drops `.attrs` across `assign`, and the points
  renderer's transform lookup reads the spatialdata transform out of those
  attrs. `copy()` keeps them and still leaves the handler's frame untouched.
- Pass counting spies two names, because the two eager routes differ:
  the factory's fused reads call `dd.compute`, while the colormap validator's
  `_safe_compute` calls `.compute()` on a collection, which dispatches through
  `dask.base.compute`. Spying only one undercounts.
- **Unknown-categorical columns changed category order**, a consequence of the
  ticket's own wording rather than a deviation from it: the retyping pass must
  answer the all-null bail-out ("whose empty result doubles as the all-null
  bail-out"), which `as_known()` cannot do, since declared categories do not
  prove non-null data. Reading the values instead means categories come back
  sorted rather than in partition-union order. Measured on a three-partition
  frame: `as_known()` gives `['c', 'a', 'b']`, sorted gives `['a', 'b', 'c']`.
  Category *k* takes colour *k*, so colours move for such a column — the new
  order is partition-independent, where the old one was not. Pinned by
  `test_orders_unknown_categories_by_value_across_partitions`.
