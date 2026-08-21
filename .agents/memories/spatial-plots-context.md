---
name: spatial-plots-context
description: Module map, data flow, seams, verified defects, and probe technique for sidus.plotting.spatial_plots + plotting/_spatial (review of 2026-08-21, branch plotting-updates); read before any work on static spatial plots
metadata:
  type: project
---

# `sidus.plotting` static spatial plots — handoff notes

Current as of 2026-08-21 (branch `plotting-updates`, HEAD `5954f66`). Review complete; **no
source changes made**. Plans: `.claude/plans/spatial-plots-review.md` (ledger + decisions) and
`spatial-plots-stage-{1-defects,2-docs-types,3-tests}.md`. Ben must answer review §5
decisions 1–10 before Stage 1 Tasks 5, 6, 7, 10, 11, 13, 14 start; Tasks 1–4, 8, 9, 12 are
decision-free.

## Shape of the module (data flow)

1. `spatial_plots.SpatialPlot.__init__` → `ElementResolver.from_inputs(..., strict=False,
   allow_extras=True)` (no resolution yet); builds `PlotContext(context=resolver.context, ax,
   fig_kwargs, legend_kwargs, axes_kwargs)` and four layers: `_images = ImageLayer(imshow_kwargs)`,
   `_labels = ImageLayer(labels_kwargs)` (**same class, hard-wired to `ehandler.images`**),
   `_shapes = ShapesLayer(legend_kwargs=plot_context.legend_style.to_kwargs(), shapes_kwargs)`,
   `_points = PointsLayer(points_kwargs)`. `_element_types_to_plot` from which selectors were
   passed (`sampleid` adds IMAGES; none → all four, as a **tuple**), then `imvisible` shim.
2. `_resolve()` (lazy; `add_*` sets `ehandler=None`): `resolver.resolve()` → `ElementHandler`;
   `plot_context.context = resolved_context`; auto bbox = `ehandler.get_global_bounds()` over
   **every** resolved element (strict=False fills unrequested types with per-type defaults, so
   shapes-only plots get the image extent — review B11).
3. `show(ax=None, **style_kwargs)` → `_update_styles` (reset axes if rendered or `ax` given;
   `PlotContext.update_styles`; clear raster renderers on figsize/dpi change; per-layer
   `update_style`) → `_resolve()` → `create_axes()` → per type `layer.show(ehandler,
   plot_context)` → `ax.set(**axes_style.kwargs)` → `handle_fontsizes()` →
   `toggle_axes_visibility()` → `set_axes_extent()` → returns `(figure, ax)`.
4. Layers (`_spatial_layers.py`): `get_renderers` caches `renderers[element_id]` from
   `RENDERER_FACTORY(handler, plot_context, style).resolve_renderer(...)`; `_show` calls
   `render()` on each. `update_style` = `style.from_style(style, **kwargs)` + clear cache.
5. Styles (`_base_styles.py`, `_images.py`, `_shapes_styles.py`) are dataclasses built through
   `SpatialStyleBase.from_inputs` (→ `_parse_dataclass_fields`: known names become fields, the
   rest go to `kwargs`; a nested `kwargs` key is flattened first — this is how `legend_cls`
   smuggled through `kwargs` becomes a `GeomStyle` field), `from_element` (element config beats
   layer style; `sub_key` = `"<feature>_kwargs"` per `Annotation/Cell/Spot`), `from_style`
   (user kwargs win). `_merge_dicts`: later mappings win (commit `941d6bc`), but `column`/`where`/
   `query` values pass only as non-empty `Query`/list/tuple/`Expr` — **str/Mapping are dropped**
   (B4).
6. Renderers (`_shapes_render.py`, `_images.py`): `ShapesRendererFactory.resolve_renderer` →
   `_get_shape_key` (feature type from `lname`/`cellid`/`spot_id` columns, drops NA ids) →
   `ShapeStyle.from_element` → `_resolve_column_for_shapes` → backend auto (≥ `datashader_threshold`
   5 000 → datashader) → `_is_discrete` → `validate_dataframe_cmap` → `GeomStyle`-family or
   `DatashaderStyle`-family class `from_inputs(**style_update_kwargs())` → `ShapesGeomRender` /
   `DatashaderRender`. `render()` **mutates `style.data`** (transform/buffer/dropna) every call.
   Points always datashader. Images: `ImageRendererFactory.resolve_renderer` → `update_style`
   (from element) → `get_scale` (viewport heuristic, `PlotContext.viewport_size = (h·dpi, w·dpi)`)
   → `handler.get_image(bbox, scale, cs)` → `ImageRenderer` (extent from pixel centres,
   `bounds_to_extent` honours `origin`).
7. `SubPlots(*plots, columns=2, set_aspect=True, **fig_kwargs)`: adds subplots, `reset_axes` on
   each plot, calls `pl.show()` (broken for already-shown plots — B7).

## Seams worth knowing

- `ElementHandler.labels` is an `ImageHandler`; `handler_for_element_type(et)` is the typed
  accessor; `has_elements(et)`; `elements_for(et)`; `get_global_bounds()`; `_get_element_bounds`
  private per-element bounds.
- `ImageProperties.from_spatial_image` assumes a channel dim (`ndim = image.ndim - 1`) → 2-D
  labels break in bounds computation (`utils/_images.py:167`).
- `deprecated_arg_name` nests `{old: value}` under `*_kwargs` targets, renames otherwise;
  targets must exist on the signature (`tables`, `gamma` don't → B6).
- `DataElementType.spatial()` returns a tuple. `BBox` field order is `(ymin, ymax, xmin, xmax)`;
  `SpatialContext.bbox`/`bounds` setters normalise via `BBox.from_input`.
- `validate_dataframe_cmap(..., plotting_backend)`: geopandas → `ListedColormap`/continuous
  cmap; datashader → dict (categorical) / list / cmap. `mapclassify` is **not** installed
  (`GeomStyle.scheme` unusable).
- Tutorial `docs/pkg_examples_tutorials/core/plotting_elements.ipynb` is the de-facto public
  contract: `sdata=`/`imvisible`/`as_datashader` aliases, `shapes_kwargs={"legend": True}` (cell
  33, currently raises), `shapes_kwargs={"cells_kwargs"/"spots_kwargs": {...}}`, `column=` +
  `where=` + cmap dicts, `elements_to_plot=("images", "shapes")`, `SubPlots(..., columns=3,
  figsize=(4, 4), dpi=300)`, `scale=0`/`"scale0"`.

## Verified defects (probe ids in the review ledger)

B1 re-show compounds transforms (×10 → ×100) and spot buffers; B2 legend path dead end-to-end
(kwarg collision, `legend` never forwarded, `asdict` leak, no `show()` propagation); B3
`AnnoGeomsStyle(ShapeStyle)` crashes annotations; B4 `_merge_dicts` drops str/Mapping column/
where; B5 labels layer renders images + upstream ndim bug; B6 `scaling`/`table_name` aliases →
`Axes.set` AttributeError; B7 ctor `ax` lost / new figure per show / `SubPlots` after show; B8
ticks filtered before extent; B9 tick labels not recoloured; B10 boundary alpha > 1; B11 bbox
from unplotted types; B12 scale heuristic undersamples (512 px for 600 px viewport); B13–B24
minor (see ledger). Lint and 127 tests are green — none of these has a failing test.

## Probe technique (reusable)

Scratch pytest modules outside the repo can use the real fixtures:
`uv run python -m pytest -p tests.conftest -p no:cacheprovider -c pyproject.toml --rootdir .
-s -q -W default <scratch_file.py>` from the repo root (`python -m` puts cwd on `sys.path` so
`tests.conftest` imports; `-W default` overrides `filterwarnings = error`). Build extra elements
with `ShapesModel.parse`, `PointsModel.parse(..., transformations=get_transformation(pts,
get_all=True))`, `Labels2DModel.parse`, `tests._factories.create_image(ImageConfig(shape=(2048,
2048), multiscale=True))`; stamp a scaled cs with `set_transformation(el, Scale([10, 10],
axes=("x", "y")), "scaled")`.

## Open decisions (do not act without Ben)

Review §5 items 1–10: labels colouring design; bounds scope; re-show/axes reuse contract;
multiscale rule; `tables` kwarg + `scaling` alias fate + eager axes-kwarg validation; repr side
effects; dead-code removals (`prop_cycle`, `add_arial`, `TAG`, `cat_type`, `plot_title`,
`"agg" in ganno`); bbox-driven datashader canvas; `DATASHADER_THRESHOLD` home/value (5 000 vs
tutorial's 10 000); `scheme` removal vs `mapclassify` dependency.
