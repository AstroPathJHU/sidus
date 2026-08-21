# Stage 1 — Spatial plotting defects

Part of `spatial-plots-review.md`; read §1 (ledger) and §5 (decisions) there first. Every task
below ends with a pinning test written *before* the fix (red → green), run with
`uv run pytest <node> -q`, then `uv run ruff check src tests`, `uv run flake8 .`,
`uv run pylint src/ tests/` on touched files. Tests follow `sidus-pytest-conventions`
(real fixtures, `mocker` only for plotting-method patches, one-line docstrings,
`test_<behavior>_when_<condition>`). Source edits follow `sidus-python-conventions`
(targeted patches, keep `#` spacers, early returns). Commit per task. Do not touch
docstrings beyond what the fix requires — Stage 2 owns them.

Fixture additions (add once, in Task 0, to `tests/_helpers_tests.py` / `tests/conftest.py`, per
the pytest skill's `test-data.md`): `mock_sdata_anno` (shapes with an `lname` column, built with
`ShapesModel.parse`), `mock_sdata_spots` (Point geometries + `radius` + `spot_id`),
`mock_sdata_labels` (`Labels2DModel.parse(np.zeros((64, 128), dtype=np.int32))` added to
`mock_sdata_image`), `mock_sdata_multiscale` (`create_image(ImageConfig(shape=(2048, 2048),
multiscale=True))`), and a `scaled_cs` helper that stamps `Scale([10, 10], axes=("x", "y"))` as
coordinate system `"scaled"` on an element (`tests/_helpers_tests.py` already has
`_translated_cs`). Prefer extending `_mock_sdata(...)` flags over new builders.

## Task 0 — Fixtures (no source change)

Files: `tests/_helpers_tests.py`, `tests/conftest.py`. Verify: `uv run pytest tests/plotting -q`
still 127 passed.

## Task 1 — B1: make renderers idempotent across `show()` calls

Files: `src/sidus/plotting/_spatial/_shapes_render.py:79-85, 148-153, 208-220, 246-267`;
`src/sidus/plotting/_spatial/_shapes_styles.py:417-431, 461-491`.

Root cause: `render()` mutates `style.data` (transform, `_geom_to_point`, radius buffer, dropna)
and the layer caches the renderer, so each `show()` re-runs the mutation on already-prepared data.

Fix: split preparation from drawing. Move `resolve_geometries()` / `resolve_data_values()` into
the renderer constructor (or a `prepare()` called once from the factory's `resolve_renderer`) and
have `render()` only draw. Guard with a private `_prepared: bool` only if construction-time
preparation is too eager for repr (B19 decides). `set_markersize()` must be called exactly once
per prepared frame; `_set_markersize_from_radius` should not buffer again if geometries are
already polygons (check `_is_point(self.data)` before buffering).

Pin (in `tests/plotting/test_spatial_plots.py::TestSpatialPlotShowAndContext`):
```python
def test_keeps_transformed_bounds_when_show_is_repeated(self, mock_sdata):
    """A second show() draws the same geometry as the first; transforms are not compounded."""
    _scaled_cs(mock_sdata["test_shapes"])
    viz = SpatialPlot(data=mock_sdata, shapes="test_shapes", coordinate_system="scaled")
    viz.show()
    first = viz._shapes.renderers["test_shapes"].style.data.total_bounds.copy()
    viz.show()
    np.testing.assert_allclose(viz._shapes.renderers["test_shapes"].style.data.total_bounds, first)
```
Parametrize over `shapes` / `points` (points: compare `style.data["x"].max().compute()`), and add
a spots case in `tests/plotting/_spatial/test__shapes_styles.py::TestSpotsGeomStyle` asserting
`set_markersize()` twice yields the same `area.sum()`.

## Task 2 — B2: geopandas legend path

Files: `src/sidus/plotting/_spatial/_spatial_layers.py:114-120`;
`src/sidus/plotting/_spatial/_base_styles.py:474-490`;
`src/sidus/plotting/_spatial/_shapes_styles.py:281-337`; `src/sidus/plotting/spatial_plots.py:135-138, 292-305`.

Fix, in order:
1. `ShapesLayer.__init__`: merge as `ShapeStyle.from_inputs(**{**legend_kwargs, **shapes_kwargs})`
   (shapes kwargs win) so a `legend` key in both no longer raises.
2. `GeomStyle.to_kwargs`: include `"legend": self.legend`.
3. `GeomStyle.__post_init__`: build `legend_kwds` as
   `{**legend_cls.from_inputs(**legend_kwargs).to_legend_kwds(), **self.legend_kwds}` where
   `to_legend_kwds()` (new, on `LegendStyle`) returns only the legend fields plus `kwargs`
   (exclude `data`, `kwargs`-as-key, `legend`). Unknown keys therefore flow through `kwargs`
   instead of raising, and explicit `legend_kwds` win.
4. `SpatialPlot._update_styles`: after `plot_context.update_styles(...)`, when `legend_kwargs`
   is non-empty call `self._shapes.update_style(**self.plot_context.legend_style.to_kwargs())`
   so `show(legend_kwargs=...)` reaches the layer (and clears its renderers).

Pins: `test_spatial_plots.py` — `test_draws_legend_when_shapes_kwargs_request_it` (`column=
"phenotype"`, `shapes_kwargs={"legend": True, "legend_kwds": {"loc": "upper left"}}`; assert
`ax.get_legend() is not None` and `ax.get_legend()._loc` matches);
`test_updates_shapes_legend_when_show_receives_legend_kwargs`;
`test__shapes_styles.py::TestGeomStyle` — `legend=True` + `legend_kwargs={"title": "x"}` yields
`legend_kwds` without `data`/`kwargs`/`legend` keys and with `title`; explicit `legend_kwds`
override the class defaults.

## Task 3 — B3: `AnnoGeomsStyle` base class

File: `src/sidus/plotting/_spatial/_shapes_styles.py:341`. Change `class AnnoGeomsStyle(ShapeStyle)`
→ `(GeomStyle)`; add it to the `ShapesGeomRender.__init__` style union and the
`_resolve_geopandas_style` return hint (`_shapes_render.py:51-57, 406-414`).
Pin: `test_spatial_plots.py::test_renders_annotation_shapes_when_lname_column_present`
(`mock_sdata_anno`; assert `len(ax.collections) >= 1` and renderer style is `AnnoGeomsStyle`);
`test__shapes_styles.py::TestAnnoGeomsStyle::test_is_geom_style_with_annotation_defaults`
(`isinstance(style, GeomStyle)`, `alpha == 0.15`, `lw == 1.25`).

## Task 4 — B4/B24: `_merge_dicts` and query rebuild on style updates

Files: `src/sidus/plotting/_spatial/_base_styles.py:153-172`;
`src/sidus/plotting/_spatial/_shapes_styles.py:90-93`.

Fix `_merge_dicts`: keep the "skip empties" intent, drop the type whitelist:
```python
for key, value in config.items():
    if value is None:
        continue
    if key in ("where", "column", "query") and isinstance(value, (Query, list, tuple)) and not value:
        continue
    out[key] = value
```
Fix `SpatialObjectStyle.__post_init__`: when `column` or `where` is not `None`, rebuild
`self.query = Query(column=self.column, where=self.where)` (explicit inputs win over an inherited
`query`); otherwise keep the existing query. `from_style` must then not carry a stale `column`
— `style_update_kwargs()` already returns the stored `column`/`where`, so after the rebuild set
`self.column = self.where = None` *or* make `resolve_column()` read from `query` only (it does).
Pick the first (simplest) and note it in the field docstrings (Stage 2).

Pins: `test__base_styles.py::TestSpatialStyleBase` parametrized over
`("column", "phenotype")`, `("where", {"region": "tumor"})`, `("query", Query(where=...))`,
`("column", [])`, `("column", Query())` → expected kept/dropped;
`test_spatial_plots.py::test_colors_by_column_when_update_shapes_style_sets_it`
(`viz.update_shapes_style(column="phenotype"); viz.show()` → renderer `style.resolved_column ==
"phenotype"`), and the same via `show(shapes_kwargs={"column": ...})`.

## Task 5 — B5: labels layer (after decision 1)

Files: `src/sidus/plotting/_spatial/_spatial_layers.py:84-105`; `src/sidus/plotting/_spatial/_images.py`;
`src/sidus/plotting/spatial_plots.py:133-134`; upstream `src/sidus/utils/_images.py:167`
(`ndim = len(dims)`), with its own pin in `tests/utils/test__images.py`.

Fix: parametrize the raster layer by element type —
`ImageLayer.__init__(self, imshow_kwargs=..., *, element_type: str = DataElementType.IMAGES)`
storing `self.ELEMENT_TYPE`, and `_get_renderers` iterating
`ehandler.handler_for_element_type(self.ELEMENT_TYPE).element_ids()`; `get_renderer` already uses
`handler_for_element_type`. `ImageRendererFactory` then receives the labels `ImageHandler`
(`ElementHandler.labels`). Colouring per decision 1 (a `LabelsStyle(ImageStyle)` with
`ctransform=None`, `interpolation="nearest"`, categorical cmap via `validate_image_cmap`/listed
cmap). Pins: `test_spatial_plots.py::test_renders_labels_layer_when_labels_selected`
(`mock_sdata_labels`, `labels="test_labels"` → `_labels.renderers == ["test_labels"]`, one image on
the axis, `_images.renderers` empty); `test__spatial_layers.py` — layer built with
`element_type="labels"` resolves against `ehandler.labels`.

## Task 6 — B6: deprecation aliases and eager axes-kwarg validation (after decision 5)

File: `src/sidus/plotting/spatial_plots.py:56-70, 94-131`.
Add `tables: ElementInputTypes | AnnData | None = None` forwarded to
`ElementResolver.from_inputs(tables=tables, ...)`; remove `"scaling": "gamma"` from the alias map
and handle `scaling` explicitly in `__init__` (pop from `axes_kwargs`, warn via
`WARN.DEPRECATION % ("scaling", "imshow_kwargs['gamma']")`, and fold into
`imshow_kwargs={"gamma": value, **imshow_kwargs}`) unless decision 5 prefers dotted-alias support
in `deprecated_arg_name` (then add it there with its own test in `tests/logging/`). Validate
`axes_kwargs` keys against `matplotlib.artist.ArtistInspector(Axes).get_setters()` (plus the
`SpatialAxes` field names) and raise `SidusValueError`-style error at construction.
Pins: `test_spatial_plots.py::TestSpatialPlotDeprecationHandling` — `table_name="test_rna"` resolves
the table (`viz.ehandler.tables.element_ids()`), `scaling=2.0` sets `_images.style.gamma == 2.0`
and logs the deprecation; `TestSpatialPlotErrorHandling::test_raises_when_axes_kwarg_is_unknown`.

## Task 7 — B7/B22: show lifecycle, constructor `ax`, `SubPlots` (after decision 3)

Files: `src/sidus/plotting/spatial_plots.py:256-305, 373-404, 421-438`;
`src/sidus/plotting/_spatial/_base_styles.py:578-595`.

Fix: in `_update_styles`, reset only when (a) an `ax` is passed, or (b) `fig_kwargs` change a
figure-level field; otherwise on re-show call `self.plot_context.ax.cla()` and keep the figure.
Keep `self._ctor_ax` so a constructor axis survives. Raise the existing "fig_kwargs cannot be
applied when an existing ax" error from `__init__` too (B22). `SubPlots.__init__`: replace
`pl.plot_context.reset_axes(...); pl.show()` with `pl.show(ax=self.fig.add_subplot(...))`.
Set `self._rendered = True` only after the render loop succeeds.
Pins: `test_spatial_plots.py` — `test_reuses_constructor_axes_when_show_is_repeated`,
`test_reuses_figure_when_only_layer_styles_change` (`plt.get_fignums()` length unchanged),
`test_raises_when_constructor_ax_and_fig_kwargs_combined`; new `TestSubPlots` —
`test_places_shown_plots_in_subplot_figure` (plot shown before `SubPlots`; `p.plot_context.ax.figure
is sub.fig`), `test_lays_out_rows_from_columns` (3 plots, `columns=2` → 2 rows via
`ax.get_subplotspec()`), `test_raises_when_columns_not_positive`.

## Task 8 — B8/B9/B13: fonts, ticks, colours

Files: `src/sidus/plotting/spatial_plots.py:399-402`; `src/sidus/plotting/_spatial/_base_styles.py:266-325`.
Fix: call `set_axes_extent()` before `handle_fontsizes()`; in `_handle_tick_fontsize` stop calling
`set_xticks`/`set_yticks` (let the locator work) and pass `labelcolor=color` alongside `color`;
in `_set_fontsize` build `kwargs = {"fontsize": fontsize}` and add `color` only when not `None`;
fetch `getter = getattr(ax, f"get_{element}", None)` and return early if either accessor is
missing.
Pins: `test__base_styles.py::TestPlotContext::test_colors_tick_labels_from_facecolor`
(black facecolor → tick label colour `"white"`), `TestFontSizeStyle::test_applies_sizes_when_color_is_none`;
`test_spatial_plots.py::test_keeps_ticks_across_bbox_when_extent_wider_than_data`
(bbox ±50 → `ax.get_xticks()` spans beyond the data range).

## Task 9 — B10: boundary line collection

File: `src/sidus/plotting/_spatial/_shapes_render.py:87-125`. Use `alpha=min(1.0, edgealpha + 0.1)`
(or drop the `+ 0.1`; Ben's call — default to clamping) and return early when `lines` is empty.
Pins in new `tests/plotting/_spatial/test__shapes_render.py::TestShapesGeomRender`:
`test_clamps_boundary_alpha_when_edgealpha_near_one` (`edgealpha=1.0` + discrete column renders a
`LineCollection` with alpha 1.0), `test_skips_boundaries_when_all_geometries_are_points`.

## Task 10 — B11: auto bbox from plotted element types (after decision 2)

File: `src/sidus/plotting/spatial_plots.py:240-246`. Replace `get_global_bounds()` with a bounds
union over `self.ehandler.elements_for(et)` for `et in self._element_types_to_plot`
(`ElementHandler._get_element_bounds` is the per-element seam; expose a public
`get_bounds_for(element_types)` on `ElementHandler` rather than reaching into a private). Pin:
`test_spatial_plots.py::test_limits_auto_bbox_to_plotted_types_when_selector_is_partial`
(`shapes="test_shapes"` on `mock_sdata_image` → `plot_context.context.bbox.xmax ==
pytest.approx(shapes total_bounds[2])`, not 128).

## Task 11 — B12: multiscale scale choice (after decision 4)

File: `src/sidus/plotting/_spatial/_images.py:66-111`. Track `previous` in the loop and return it
when the current scale is the first smaller than the viewport in *either* dimension (fall back to
the finest scale when none is larger). Pin: `test__images.py::TestImageStyle::test_picks_coarsest_scale_covering_viewport`
with `mock_sdata_multiscale` and a real `PlotContext(fig_kwargs={"figsize": (3, 3), "dpi": 200})`
→ `"/scale1"` for a 600 px viewport over 2048/1024/512.

## Task 12 — B14/B15/B16/B17/B18/B20 small fixes

- `_shapes_styles.py:653`: `if isinstance(self.alpha, float) and self.alpha <= 1.0:` → int 0–255.
  Pin: `alpha=1.0 → 255`, `alpha=0.5 → 127`, `alpha=200 → 200`.
- `_shapes_render.py:222-238` + `_shapes_styles.py:688-722`: `_get_canvas` takes the context bbox
  (`plot_context.context.bbox`) as `bounds`; `compute_canvas_size` computes dask `n_points` and
  bounds in one `dask.compute(...)`. Pin: repr canvas == rendered canvas size
  (`DatashaderRender._repr_pretty_` vs `_get_canvas()`); `canvas.x_range` equals the bbox.
- `_shapes_styles.py:726-727, 801-802`: delete the `"agg" in ganno` branch; delete `_DummyData`
  and switch those tests to real `pd.DataFrame`s (Stage 3 Task 4 lists them).
- `_shapes_render.py:296-306, 467-468`: apply `_column_to_category` to `self.style.data`; remove
  the `scheme` clause from `_is_discrete` (and the `scheme` field if decision 10 says so).
- `spatial_plots.py:208` and `_utils.py:67-88`: `return list(DataElementType.spatial())`;
  `_check_imvisible_deprecation` returns a new list instead of mutating.
- `_images.py:155-172`: guard `len(x) < 2` / `len(y) < 2` (use the handler spacing, or raise a
  `SidusValueError` "bbox crops image to fewer than 2 pixels"); pin with `bbox=(0, 64, 10.2, 10.8)`
  expecting the clear error (the handler-side empty crop is upstream work).

## Task 13 — B19: repr without data loading (after decision 6)

File: `src/sidus/plotting/spatial_plots.py:152-164`, `src/sidus/plotting/_spatial/_utils.py:26-42`.
`_repr_pretty_` calls `_resolve()` only; `repr_for_element_types` prints the layer style instead of
per-element renderers when `layer.renderers` is empty. Pin: `pretty(viz)` leaves
`viz._images.renderers` empty and `ImageHandler.get_image` uncalled (`mocker.spy`).

## Task 14 — B21 dead code and constants (after decision 7/9)

Remove `ElementRequest` unions/branches and imports (`_images.py:15, 205-226`,
`_shapes_render.py:39, 286, 348, 374-381, 489, 498-505`); `add_arial`, `TAG`, `cat_type`,
`DEFAULT_GEOM_STYLES`, commented legend code (`_shapes_render.py:268-272`), commented colours
(`_base_styles.py:406-411`); apply `prop_cycle` in `PlotContext.create_axes`
(`ax.set_prop_cycle(self.axes_style.prop_cycle)`) with a pin; move `datashader_threshold`
default to `SpatialPlotDefaults.DATASHADER_THRESHOLD`; `from_element` uses
`style.style_update_kwargs()` instead of `asdict(style)`; `plot_title` per decision.
Verify: `uv run pytest tests/plotting -q`, `uv run pytest src/sidus/plotting` (doctests), lint.

Hand-off to Stage 2: the renderer `prepare()`/`render()` split, `LegendStyle.to_legend_kwds`,
`ImageLayer(element_type=...)`, `SpatialPlot(tables=...)`, `ElementHandler.get_bounds_for`, and the
reuse-axes `show()` contract are the new names Stage 2 must document.
