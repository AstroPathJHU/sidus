# Spatial plotting review — findings ledger and staging (2026-08-21)

Review of `src/sidus/plotting/spatial_plots.py`, `src/sidus/plotting/_spatial/*`, and
`tests/plotting/test_spatial_plots.py`, `tests/plotting/_spatial/*` on branch
`plotting-updates` (HEAD `5954f66`). **Findings and plans only — no source changes were made.**
Context/handoff notes live in `context.md` beside this file.
Migration note (2026-08-24): moved from `.agents/plans/` to
`.agents/issues/spatial-plots/` (this ledger = `spec.md`; stages = `issues/NN-*.md`).

Stage files (execute in order; each is independently testable):

- `issues/01-defects.md` — behavioural fixes (B-items below), each with a pinning test.
- `issues/02-docs-types.md` — docstring and type-hint realignment per file.
- `issues/03-tests.md` — test-suite realignment (naming, mocking, ordering, gaps).

Decisions 1–10 in §5 were resolved by Ben on 2026-08-24; each item below carries a
**Decision:** line. Labels rendering (B5, plus the upstream handler work in §6) moved to its
own spec: `.agents/issues/labels-rendering/spec.md`.

**Baseline:** `uv run pytest tests/plotting/test_spatial_plots.py tests/plotting/_spatial`
→ 127 passed (4.7 s); `ruff check`, `flake8`, `pylint` (10.00/10) all clean on these paths.
Every "confirmed" item below was reproduced against the real `mock_sdata*` fixtures with a
scratch pytest module loaded via `uv run python -m pytest -p tests.conftest <scratch.py>`
(probe ids P*/Q*/R* are referenced for traceability; the scratch files were not committed).
Branch note (2026-08-24): HEAD is now `643bedf` — line-ending normalization plus two small
commits; line references may be off by one in `_shapes_styles.py` and `spatial_plots.py`.
B6 is unchanged: the `table_name → tables` alias is committed but `tables` is still not a
parameter.

## 1. Confirmed defects (ordered by user impact)

| id | where | what | evidence |
|----|-------|------|----------|
| B1 | `_shapes_render.py:79-85` (`ShapesGeomRender.resolve_geometries`), `:208-220` (`DatashaderRender.resolve_data_values`), `_shapes_styles.py:417-431` (`PointsGeomStyle._set_markersize_from_radius`) | Renderers are cached on the layer but `render()` re-applies the coordinate transform (and radius buffering) to `style.data` on every call, so a second `show()` compounds them: a ×10 `Scale` became ×100; spot areas 19.6 → 78.5. | P7, P7b, R4 |
| B2 | `_spatial_layers.py:120`, `_base_styles.py:483-490`, `_shapes_styles.py:306-337` | Geopandas legend is unusable end-to-end: (a) `shapes_kwargs={"legend": True}` → `TypeError: got multiple values for keyword 'legend'` (the tutorial notebook cell 33 does exactly this); (b) `GeomStyle.to_kwargs` never forwards `legend`, so geopandas never draws one; (c) `legend=True` builds `legend_kwds` from `asdict(legend_cls(**legend_kwargs))` → unknown kwargs (`loc`, `title`) raise `TypeError`, and base fields `data`/`kwargs`/`legend` leak into `legend_kwds`; user `legend_kwds` are discarded; (d) `show(legend_kwargs=...)` updates `PlotContext.legend_style` only — the shapes layer keeps the construction-time snapshot. | P2, P4, P4c, Q2, P11, R4 |
| B3 | `_shapes_styles.py:341` | `AnnoGeomsStyle(ShapeStyle)` — should be `GeomStyle`. Annotation shapes (any `lname`/`layer_name` column) crash in `ShapesGeomRender.resolve_geometries` with `AttributeError: 'AnnoGeomsStyle' object has no attribute 'set_markersize'` (would also miss `edgecolor`, `legend_kwds`, `to_kwargs` alpha/lw). | P6 |
| B4 | `_base_styles.py:162-168` (`SpatialStyleBase._merge_dicts`) | For keys `where`/`column`/`query` only `Query`-with-labels, non-empty list/tuple, or `Expr` survive; plain `str`/`Mapping` values and where-only `Query` objects are dropped. `from_style` (used by every `update_*_style` and `show(<layer>_kwargs=...)`) therefore silently ignores `column="phenotype"` / `where={...}`. Construction-time kwargs bypass the merge and work, which hides the bug. Related: `SpatialObjectStyle.__post_init__` (`_shapes_styles.py:90-93`) keeps an existing non-empty `query`, so a later `column=` would also be ignored even if merged. | P3, P3b, P17 |
| B5 | `spatial_plots.py:134`, `_spatial_layers.py:84-105`, `_images.py:237-254`; upstream `utils/_images.py:167` | Labels cannot be plotted. `self._labels = ImageLayer(...)` has `ELEMENT_TYPE = IMAGES` and `_get_renderers` iterates `ehandler.images`, so the labels layer re-renders the *images* (with explicit bbox: `_labels.renderers == ['test_hires_image', 'test_lowres_image']`). Without an explicit bbox it never gets that far: `ImageProperties.from_spatial_image` assumes a channel dim (`ndim = image.ndim - 1`) and raises on 2-D labels during `get_global_bounds`. Also no label-appropriate colouring (asinh colour transform of integer ids). *Moved to the `labels-rendering` spec (decision 1).* | Q1, Q1b |
| B6 | `spatial_plots.py:56-70` | Deprecation aliases `"table_name": "tables"` and `"scaling": "gamma"` target parameters that do not exist on `__init__`; the value lands in `**axes_kwargs` and fails at `show()` with `AttributeError: Axes.set() got an unexpected keyword argument 'tables'`/`'gamma'`. (`deprecated_arg_name` nests `{old_name: value}` under `*_kwargs` targets, so `scaling` cannot simply be re-pointed at `imshow_kwargs` — it would arrive as `imshow_kwargs={"scaling": …}`.) Unknown `**axes_kwargs` in general are only validated at `show()`. | P5, P5b |
| B7 | `spatial_plots.py:289-290, 373-404, 421-438` | Re-show lifecycle: once `_rendered` is set, every `show()` calls `reset_axes(ax=None)`, so (a) a constructor `ax` is used for the first `show()` only, (b) each re-show opens a new figure and leaves the old one open, (c) `SubPlots(p)` for an already-shown `p` renders into a brand-new figure instead of the subplot (the `reset_axes` done by `SubPlots` is undone by `p.show()`). | P9, P10, Q10 |
| B8 | `spatial_plots.py:399-402`, `_base_styles.py:280-309` | `handle_fontsizes()` runs before `set_axes_extent()`; `_handle_tick_fontsize` filters ticks to the *autoscaled* limits and pins them with `set_xticks` (FixedLocator). With `bbox=(-50, 50, -50, 50)` over small shapes the final axis is ±50 but ticks are `[2, 4, 6]`. | R8 |
| B9 | `_base_styles.py:309` | `ax.tick_params(axis=…, labelsize=…, color=color)` colours tick *marks*; labels keep the default black → black-on-black on the default black facecolor (`labelcolor=` missing). | P12 |
| B10 | `_shapes_render.py:111, 121` | `_column_boundaries`: `alpha=self.style.edgealpha + 0.1` exceeds 1 for `edgealpha ≥ 0.9` → `ValueError: alpha (1.1) is outside 0-1 range`; `colors[0]` raises `IndexError` when every geometry has an empty boundary. | P8; by reading |
| B11 | `spatial_plots.py:97-111, 240-246` | With `strict=False` the resolver fills unspecified element types with per-type defaults, so `SpatialPlot(data, shapes="test_shapes")` resolves images, points and tables too; the auto bbox (`get_global_bounds()` over *all* handler elements) then spans the images (0..64 × 0..128) rather than the plotted shapes. `elements_to_plot` does not change this. | R1, R1b |
| B12 | `_images.py:66-111` | `scale_from_bbox_and_axes` returns the first scale whose pixel extent is *smaller* than the viewport in either dimension: a 600×600 px viewport over a 2048/1024/512 pyramid renders `/scale2` (512 px). Docstring also stale ("best size around 1024x1024"). | R3 |
| B13 | `_base_styles.py:266-278` | `FontSizeStyle._set_fontsize` forwards `color=None` → matplotlib `ValueError`; the `color: ColorType | None = None` default on `handle_fontsizes` is unusable. `getattr(ax, f"get_{element}", None)()` would call `None` for an unknown key. | Q5 |
| B14 | `_shapes_styles.py:653-654` | `DatashaderStyle` converts fractional alpha with `alpha < 1.0`; `alpha=1.0` stays `1.0` (≈ transparent in datashader's 0–255 scale). | Q6 |
| B15 | `_shapes_render.py:183-189, 222-238` | `DatashaderRender._repr_pretty_` sizes the canvas from the context bbox, `_get_canvas` from the data's own bounds → repr says (9, 6), render uses (5, 5). Rendering ignores the bbox for canvas resolution. *Wontfix — by design (decision 8): repr is an estimate; the canvas spans the data extent.* | Q8 |
| B16 | `_shapes_styles.py:726-727, 801-802` | `get_agg_func`: `if "agg" in ganno: return ganno.get("agg")` returns a *column* (`Series`) of a real frame. Vestigial; only the `_DummyData` test fake exercises it. *Deferred (decision 7).* | P14 |
| B17 | `_shapes_render.py:296-306, 467-468` | `_column_to_category(ganno, …)` is applied to the handler frame, not to `style.data` (`shape_clone`), so the plotted column stays `str`; `scheme == "quantiles"` forces `discrete=True` which would stringify numeric data — and `mapclassify` (needed for `scheme`) is not installed. | P15 |
| B18 | `spatial_plots.py:208`, `_utils.py:67-88` | `DataElementType.spatial()` returns a tuple, so `_element_types_to_plot` is a tuple on the no-selector path (hint says `list`); `_add_layer`'s `.append` only survives because the tuple already holds every type. Sample-mapping `elements:` selections are ignored by `_resolve_elements_to_plot`. | P13, R2 |
| B19 | `spatial_plots.py:148-164` | `str(viz)` / notebook repr resolves the handler **and** loads image data (`get_image` per image) as a side effect of printing. | P18, R12 |
| B20 | `_images.py:155-172`; upstream `ImageHandler.get_image` | A bbox that crops to 0/1 pixel columns: 0-px → `IndexError` deep inside `ColorTransform`; 1-px → `np.median` of an empty diff (`RuntimeWarning`, NaN extent). No guard or clear error. | Q7 |
| B22 | `_base_styles.py:374-382, 578-584` | Constructor `ax` + constructor `fig_kwargs` is accepted silently; `create_axes` then replaces `fig_style` via `from_figure` (figsize `ndarray`, `layout` = engine object/`None`), so the requested `figsize`/`dpi` vanish and type hints no longer hold. | P10b |
| B24 | `_shapes_styles.py:90-93` | See B4: `__post_init__` only rebuilds `query` when it is empty, so element-level queries cannot be overridden by later `column`/`where` style updates. | by reading |

Non-behavioural cleanups bundled into Stage 1 (B21) — *all deferred (decision 7); leave in
place*: dead `ElementRequest` branches in all three
renderer factories (`_images.py:205-226`, `_shapes_render.py:286, 348, 374-381, 489, 498-505`;
`ElementRequest.kwargs` is a `QueryNormalizer`, and requests have no `get_image`, so the branch
cannot run); `SpatialAxes.prop_cycle` never applied; `FontSizeStyle.add_arial`, `TAG`, `cat_type`,
`DEFAULT_GEOM_STYLES`, `SpatialObjectStyle.plot_title` (tested, never called by `show`) unused;
commented-out legend code at `_shapes_render.py:268-272`; duplicated magic numbers
(`datashader_threshold = 5_000` vs `SpatialPlotDefaults.CELLS_AS_POINTS_THRESHOLD` / the tutorial's
"more than 10000 geometries"); `from_element` deep-copies `data` through `asdict` while `from_style`
uses `style_update_kwargs()`.

Performance notes (B23, optional, Stage 1 tail): `PointsRendererFactory.resolve_renderer` +
`compute_canvas_size` make 4–5 separate dask passes (`isnull().all()`, `nunique`, cmap uniques,
`map_partitions(len)`, `bbox_from_points_model`); `DatashaderRender._repr_pretty_` still computes
the partition lengths even though bounds are passed in. *Deferred (decision 8).*

## 2. Docstring drift (summary — details in Stage 2)

- `SpatialPlot` class docstring: missing `scale`, `imshow_kwargs`, `labels_kwargs`, `shapes_kwargs`,
  `points_kwargs`, `elements_to_plot`; documents `axes_visible` default as `True` (real default
  `False`); `**kwargs` vs `**axes_kwargs`; `legend_kwargs` note is wrong; `fig_kwargs` are parsed
  into `SpatialFigure` fields first; no Returns/Raises/Examples; `show()` "current axis" wording is
  wrong; `_resolve` says it returns a handler and that style updates reset it (neither true);
  "constuction" ×4; `SubPlots` documents duck-typed `*args` while hinting `SpatialPlot`.
- `_base_styles.py`: `_merge_dicts` says earlier dicts win — later dicts win (commit `941d6bc`);
  `FontSizeStyle` field docs ("x_large: title and legend", "medium: tick labels") contradict
  `_used_for` (title→small, labels/ticks→xx_small); "Style Style" typos; `reset_axes` docstring
  describes `create_axes`; `label_color` described as derived (it is the override); `PlotContext`
  one-liner omits figure/axes ownership; filler "This method can be extended…" paragraphs.
- `_spatial_layers.py` / `_utils.py`: module docstrings ("visualizing images", "plotting the
  shapes") wrong; `ShapesLayer`/`PointsLayer._get_renderers` say "all images"; `PointsLayer._show`
  says "shapes over the image"; `get_renderer` says "resolve an image by ID";
  `_check_imvisible_deprecation` Returns text inverted; "pritty".
- `_images.py`: `ImageStyle` carries a "Previous defaults:" change-log block; `update_style`,
  `resolve_renderer` docstrings describe other behaviour; scale heuristic docstring stale.
- `_shapes_styles.py`: `where` doc ("values are Query instances") wrong; `DiscreteGeomLegend`
  references `legend_kds`/`self._geom_kwargs`; `SpotsGeomStyle` "adds additional styling options"
  (defaults only) and `:class:`.PointsGeomStyle`` lacks `~`; `spread` has no attribute docstring
  (the one below belongs to `dynspread`); `DatashaderSpread.how`/`DynSpread.how` describe
  `eq_hist` (that is `tf.shade`'s `how`; spread's `how` is a compositing op); stale
  "# 5 * markerscaling" comment; `use_radius` doc duplicated verbatim.
- `_shapes_render.py`: `_column_boundaries` docstring garbled; `_update_shapes_style` /
  `_update_points_style` say "re-resolve image properties"; `_resolve_cmap` mentions 'tab10';
  `_get_shape_key` typos ("geometeries", "defualt") and undocumented NA-row drop.

## 3. Type-hint drift (summary — details in Stage 2)

`SpatialPlot.__init__` (`bbox: tuple | None` → `BBoxInputType | BBox | None`; element selectors →
the established `ElementInputTypes | DataArray | …` aliases; `self.sdata` unannotated);
`_resolve_elements_to_plot` (`sampleid: str | None`, param `image`, returns tuple);
`_repr_pretty_(self: type, …)`; `coordinate_system -> str | None`; `SubPlots._fig_defaults`
`dict[str, object]`; `SpatialStyleBase.data` lacks `| None`; `SpatialFigure.figsize`/`layout`
vs `from_figure` values; `SpatialAxes.origin` → `Literal["upper", "lower"]`; `MutableMapping`
params with `MappingProxyType` defaults → `Mapping`; `renderers: dict[str, Any]`;
`ImageRendererFactory.get_scale -> str` (returns `None`), `resolve_renderer -> None` (returns
`ImageRenderer`); `scale_from_bbox_and_axes -> str` (int/None possible); `plot_title`/
`_get_filter_label -> str` (return `None`); `_get_shape_key -> tuple[GeoDataFrame, str]`;
`shape_type: str` → `SpatialFeatureType | None`; `_resolve_*_style` return instances but yield
classes (`type[...]`); `get_agg_func(ganno: GeoDataFrame)` also receives dask frames, returns
`ds.Reduction`; `_validate_spread -> None`; `DatashaderStyle.alpha: int` (float accepted);
`color_key: str | None` (assigned Colormap/dict); `spread`/`dynspread` `dict[str, str | int]`;
`GeomStyle.edgecolor: ColorType = None`, `edgealpha: float` (None handled); `TAG` ClassVars
inconsistent (`type` / `SpatialFeature` / `str`); `_check_imvisible_deprecation` list vs tuple;
`max_tick: int | None` → `float | None`; `repr_plot_settings(coordinate_system: str)`.

## 4. Test drift (summary — details in Stage 3)

`test_spatial_plots.py` module docstring names `sidus.plotting.viz_base`; redundant
`protected-access` disables; misnamed `test_resolve_in_constructor_…`; duplicated `viz` build in
`test_build_properties_…`; deprecated alias used incidentally in `test_raise_for_nonexistent_image_selector`;
`should_` prefixes across `_spatial` tests; `test__spatial_layers.py` and `test__images.py` mock
sidus handlers/factories/`ColorTransform`/`get_transformation` with `mocker.Mock` and hand-rolled
fakes (`_FakeDataTree`, `_DummyData`) instead of real fixtures; helpers defined mid-module in
`test__shapes_styles.py`; `repr(agg)` string assertions; zero coverage for `SubPlots`, labels,
`ShapesGeomRender` (boundaries), annotation rendering, repeated-`show` idempotency, the legend
path, `show(ax=...)`, `update_*_style` public methods, `_repr_pretty_`, `from_figure`,
`handle_fontsizes` colour, and the `scaling`/`table_name` aliases — every confirmed defect above
had no failing test.

## 5. Decisions (resolved by Ben, 2026-08-24; original recommendation in bold)

1. **B5 labels rendering:** dedicated `LabelsLayer`/labels `ImageRendererFactory` with a
   categorical colour mapping (`interpolation="nearest"`, listed cmap / label→colour dict), and a
   2-D fix in `ImageProperties.from_spatial_image` (channel-less rasters). Alternative: drop
   `labels`/`labels_kwargs` from `SpatialPlot` until the handler supports labels. **Do the former;
   the handler fix is a one-liner (`ndim = len(dims)`), the colouring is the real design choice.**
   *Decision: build it, but as its own spec — extracted to `.agents/issues/labels-rendering/`
   for review (with the upstream handler work from §6). Stage 1 Task 5 is superseded.*
2. **B11 bounds scope:** compute the auto bbox from `_element_types_to_plot` only (via
   `ehandler.elements_for(et)`), or pass only the requested types to the resolver. **Bounds from
   plotted types; keep resolving everything (handlers/tables are needed for annotation joins).**
   *Decision: bounds from plotted types, implemented by passing the requested element types to
   the resolver/handler. `add_*` must update `_element_types_to_plot` when it clears the handler
   so re-resolution picks up the new layer type. (Implementation note: tables must still resolve
   — annotation joins need them.)*
3. **B7 re-show semantics:** reuse the existing axes (`ax.cla()`) unless `fig_kwargs` or a new
   `ax` arrive; keep a constructor `ax` across calls; `SubPlots` passes the subplot axis through
   `pl.show(ax=...)`. **Reuse; new figure only on `fig_kwargs` change.**
   *Decision: every `show()` without an `ax` creates a NEW independent figure and must not close
   or alter earlier figures (users call show in loops and across Jupyter cells; each resolved
   show is independent of the original). A provided `ax` — constructor or `show(ax=...)` — is
   drawn on directly; `SubPlots` passes subplot axes through `show(ax=...)`. No axes reuse.
   B7(b) "old figure left open" is therefore by design; B7(a)/(c) and B22 remain fixes.*
4. **B12 scale choice:** pick the coarsest scale whose pixel extent still covers the viewport in
   *both* dimensions (the scale before the first "smaller" one). **Yes; pin with a multiscale
   fixture (`ImageConfig(multiscale=True)`).** *Decision: yes, as recommended.*
5. **B6 aliases:** add a `tables` parameter to `SpatialPlot` (forwarded to the resolver; the
   tutorial says "specified with the `table_name` input") and either drop `scaling` or teach
   `deprecated_arg_name` a dotted target (`"scaling": "imshow_kwargs.gamma"`). Also: validate
   unknown `**axes_kwargs` eagerly with `ArtistInspector(Axes).get_setters()`? **Add `tables`;
   drop `scaling` (emit the deprecation and ignore with a clear message); eager validation yes.**
   *Decision: drop BOTH aliases outright — no `tables` parameter (`table_name` should already
   have been dropped from the API). Eager axes-kwarg validation stands: stray `table_name=` /
   `scaling=` fail at construction with the clear unknown-kwarg error. Tutorial loses both.*
6. **B19 repr side effects:** resolve but do not build renderers in `_repr_pretty_` (print
   styles/elements only), or keep and document. **Resolve only; never load image data on print.**
   *Decision: yes, as recommended.*
7. **B21 dead code:** remove `ElementRequest` branches, `prop_cycle` (or apply it in
   `create_axes`), `add_arial`, `TAG`, `cat_type`, `DEFAULT_GEOM_STYLES`, `"agg" in ganno` hack,
   commented legend code; wire `plot_title` into `show()` as the default title or delete it.
   **Remove all; apply `prop_cycle` via `ax.set_prop_cycle` since it is documented; decide
   `plot_title` separately (it duplicates the hv title logic).**
   *Decision: defer all of it — leave everything in place (including `plot_title` and the
   `"agg" in ganno` branch). Stage 1 Task 14 shrinks to the threshold constant (decision 9).*
8. **B15/B23 datashader canvas:** size the canvas from the context bbox (consistent with repr and
   the axes extent) and compute dask length/bounds in one pass. **Yes.**
   *Decision: no — leave as is. This is a deliberate design choice: the repr is an estimate and
   the canvas bounds should span the data extent. B15 → wontfix; B23 deferred.*
9. **Thresholds:** move `datashader_threshold` default to `SpatialPlotDefaults` next to
   `CELLS_AS_POINTS_THRESHOLD`; which value (5 000 in code, 10 000 in the tutorial)? **Constant in
   `SpatialPlotDefaults.DATASHADER_THRESHOLD`; value is Ben's call — the tutorial must match.**
   *Decision: 5 000. The tutorial's "more than 10000 geometries" text must change to 5 000.*
10. **B17 `scheme`:** either add `mapclassify` as a dependency and stop treating `scheme` as
    discrete, or remove the `scheme` field. **Remove until there is a use case.**
    *Decision: keep `scheme`; add `mapclassify` as a dependency and stop forcing
    `scheme` → discrete.*

## 6. Out of scope here (record only)

- `ImageProperties.from_spatial_image` channel assumption and `ImageHandler.get_image` empty
  crops (`utils/_images.py`, `tools/handlers/_images.py`) — upstream of B5/B20; now owned by
  the `labels-rendering` spec (decision 1).
- Tutorial `docs/pkg_examples_tutorials/core/plotting_elements.ipynb` uses `sdata=`, `imvisible`,
  `as_datashader`/"as_geometry", `shapes_kwargs={"legend": True}`, `table_name` — it will need a
  pass once Stage 1 lands (use the `create-example-notebook` skill): remove `table_name`/
  `scaling`, and change "more than 10000 geometries" to 5 000 (decisions 5, 9). `xenium.ipynb`
  still calls `pl.ShowImage`.
