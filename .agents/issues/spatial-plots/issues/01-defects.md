# Stage 1 — Spatial plotting defects

Status: ready-for-agent

Spec §5 decisions 1–10 were resolved 2026-08-24 (see `../spec.md`). Task 5 moved to
`.agents/issues/labels-rendering/`; Task 14 shrank to the threshold constant (decisions 7/9);
task numbering is kept so Stage 2/3 cross-references stay valid.

Part of `../spec.md`; read §1 (ledger) and §5 (decisions) there first. Every task
below ends with a pinning test written *before* the fix (red → green), run with
`uv run pytest <node> -q`, then `uv run ruff check src tests`, `uv run flake8 .`,
`uv run pylint src/ tests/` on touched files. Commit per task. Do not touch
docstrings beyond what the fix requires — Stage 2 owns them.

Fixture additions (add once, in Task 0, to `tests/_helpers_tests.py` / `tests/conftest.py`, per
the pytest skill's `test-data.md`): `mock_sdata_anno` (shapes with an `lname` column, built with
`ShapesModel.parse`), `mock_sdata_spots` (Point geometries + `radius` + `spot_id`),
`mock_sdata_multiscale` (`create_image(ImageConfig(shape=(2048, 2048),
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

## Task 5 — B5: labels layer — MOVED

Moved to `.agents/issues/labels-rendering/spec.md` per decision 1 (own spec, needs Ben's
review). The `mock_sdata_labels` fixture and the upstream `utils/_images.py` /
`ImageHandler.get_image` work moved with it. Do not touch the labels path in this stage;
`update_labels_style` docs stay honest per Stage 2.

## Task 6 — B6: remove dead aliases; eager axes-kwarg validation (decision 5)

File: `src/sidus/plotting/spatial_plots.py:56-70, 94-131`.
Remove both `"table_name": "tables"` and `"scaling": "gamma"` from the alias map — no `tables`
parameter is added (`table_name` should already have been dropped from the API; users select
tables via the sample-mapping configs). Validate `axes_kwargs` keys against
`matplotlib.artist.ArtistInspector(Axes).get_setters()` (plus the `SpatialAxes` field names) and
raise a `SidusValueError`-style error at construction, so stray `table_name=`/`scaling=` fail
eagerly with a clear message instead of surfacing as `Axes.set` errors at `show()`.
Pins: `TestSpatialPlotErrorHandling::test_raises_when_axes_kwarg_is_unknown` (parametrize over
an arbitrary unknown key, `table_name`, and `scaling` — all raise at construction); the
deprecation tests must no longer reference either alias.

## Task 7 — B7/B22: show lifecycle, `show(ax=...)`, `SubPlots` (decision 3)

Files: `src/sidus/plotting/spatial_plots.py:256-305, 373-404, 421-438`;
`src/sidus/plotting/_spatial/_base_styles.py:578-595`.

Contract (decision 3): every `show()` without an `ax` creates a new independent figure and
never closes or redraws earlier figures (loop / multi-cell Jupyter use). A provided `ax` —
constructor or `show(ax=...)` — is drawn on directly instead. A constructor `ax` applies to the
first `show()`; later shows are independent (document in Stage 2).

Fix: keep the new-figure-per-show path but make `show(ax=...)` render onto the given axis;
raise the existing "fig_kwargs cannot be applied when an existing ax" error from `__init__` too
(B22). `SubPlots.__init__`: replace `pl.plot_context.reset_axes(...); pl.show()` with
`pl.show(ax=self.fig.add_subplot(...))` so already-shown plots land in the subplot figure.
Set `self._rendered = True` only after the render loop succeeds.
Pins: `test_spatial_plots.py` — `test_creates_new_figure_when_show_is_repeated`
(`plt.get_fignums()` grows by one and the first figure is still open),
`test_draws_on_external_axes_when_show_receives_ax` (no new figure),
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

## Task 10 — B11: resolver restricted to requested element types (decision 2)

Files: `src/sidus/plotting/spatial_plots.py:97-111, 240-246` (`__init__` resolver call,
`_resolve`, the `add_*` methods).

Fix (decision 2): pass only the requested element types to the resolver/handler instead of
letting `strict=False` fill every type with defaults — the auto bbox
(`ehandler.get_global_bounds()`) then spans only the plotted types with no bounds-side change.
Tables must still resolve regardless of selection: annotation joins need them. `add_image` /
`add_shapes` / `add_points` / `add_labels` must append their `DataElementType` to
`_element_types_to_plot` (if absent) when they clear the handler, so the re-resolve picks up the
newly added layer type (requires the tuple→list fix in Task 12). Pins:
`test_spatial_plots.py::test_limits_auto_bbox_to_plotted_types_when_selector_is_partial`
(`shapes="test_shapes"` on `mock_sdata_image` → `plot_context.context.bbox.xmax ==
pytest.approx(shapes total_bounds[2])`, not 128);
`test_extends_plotted_types_when_add_points_called` (shapes-only plot + `add_points(...)` →
`POINTS in viz._element_types_to_plot` and the re-resolved bbox covers both).

## Task 11 — B12: multiscale scale choice (decision 4: yes)

File: `src/sidus/plotting/_spatial/_images.py:66-111`. Track `previous` in the loop and return it
when the current scale is the first smaller than the viewport in *either* dimension (fall back to
the finest scale when none is larger). Pin: `test__images.py::TestImageStyle::test_picks_coarsest_scale_covering_viewport`
with `mock_sdata_multiscale` and a real `PlotContext(fig_kwargs={"figsize": (3, 3), "dpi": 200})`
→ `"/scale1"` for a 600 px viewport over 2048/1024/512.

## Task 12 — B14/B17/B18/B20 small fixes

(B15 wontfix and B16 deferred per decisions 8/7 — their bullets are gone; the `"agg" in ganno`
branch and `_DummyData` stay.)

- `_shapes_styles.py:653`: `if isinstance(self.alpha, float) and self.alpha <= 1.0:` → int 0–255.
  Pin: `alpha=1.0 → 255`, `alpha=0.5 → 127`, `alpha=200 → 200`.
- `_shapes_render.py:296-306, 467-468`: apply `_column_to_category` to `self.style.data`; remove
  the `scheme` clause from `_is_discrete` (decision 10: `scheme` stays and no longer forces
  discrete) and add `mapclassify` to the project dependencies in `pyproject.toml`. Pin: a
  numeric column + `scheme="quantiles"` renders through geopandas without stringifying the data
  (`style.data[column]` dtype stays numeric).
- `spatial_plots.py:208` and `_utils.py:67-88`: `return list(DataElementType.spatial())`;
  `_check_imvisible_deprecation` returns a new list instead of mutating.
- `_images.py:155-172`: guard `len(x) < 2` / `len(y) < 2` (use the handler spacing, or raise a
  `SidusValueError` "bbox crops image to fewer than 2 pixels"); pin with `bbox=(0, 64, 10.2, 10.8)`
  expecting the clear error (the handler-side empty crop is `labels-rendering`-spec work).

## Task 13 — B19: repr without data loading (decision 6: yes)

File: `src/sidus/plotting/spatial_plots.py:152-164`, `src/sidus/plotting/_spatial/_utils.py:26-42`.
`_repr_pretty_` calls `_resolve()` only; `repr_for_element_types` prints the layer style instead of
per-element renderers when `layer.renderers` is empty. Pin: `pretty(viz)` leaves
`viz._images.renderers` empty and `ImageHandler.get_image` uncalled (`mocker.spy`).

## Task 14 — threshold constant only (decisions 7/9)

Decision 7 deferred every B21 dead-code removal — leave `ElementRequest` branches, `prop_cycle`,
`add_arial`, `TAG`, `cat_type`, `DEFAULT_GEOM_STYLES`, `plot_title`, commented code, and the
`from_element`/`asdict` asymmetry exactly as they are. What remains: move the
`datashader_threshold` default to `SpatialPlotDefaults.DATASHADER_THRESHOLD = 5_000`
(decision 9) and point the field default at it. Pin: the constant exists and
`SpatialObjectStyle().datashader_threshold == SpatialPlotDefaults.DATASHADER_THRESHOLD`.
The tutorial's "more than 10000 geometries" text changes to 5 000 in the §6 tutorial pass.
Verify: `uv run pytest tests/plotting -q`, `uv run pytest src/sidus/plotting` (doctests), lint.

Hand-off to Stage 2: the renderer `prepare()`/`render()` split, `LegendStyle.to_legend_kwds`,
eager axes-kwarg validation, the `add_*` update of `_element_types_to_plot`, the
`SpatialPlotDefaults.DATASHADER_THRESHOLD` constant, and the new-figure-per-show `show()`
contract are the new names/behaviours Stage 2 must document.
