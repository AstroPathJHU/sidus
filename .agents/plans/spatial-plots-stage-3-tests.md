# Stage 3 — Spatial plotting test realignment

Part of `spatial-plots-review.md` (§4). Needs: Stage 1 (its pins land in the files below; this
stage reshapes what already exists and fills the remaining gaps). Load
`sidus-pytest-conventions` + `update-pre-existing-tests.md`, `parametrization.md`, `test-data.md`.
Binding rules: real fixtures/factories (no `mocker.Mock()` stand-ins for sidus handlers or
styles; `mocker` only to patch plotting methods or spy), `test_<behavior>_when_<condition>`
names (no `should_` prefix), one-line docstrings, tests ordered like the source, one home per
behaviour (layer-level behaviour in `_spatial/`, orchestration in `test_spatial_plots.py`),
`assert not x` for empties, numeric assertions with `pytest.approx`. Record every xfail
added/removed. Baseline before starting: 127 passed.

## Task 1 — `tests/plotting/test_spatial_plots.py`

- Module docstring → "Lifecycle, deprecation, error, and show tests for
  :mod:`sidus.plotting.spatial_plots`."; keep one module-level `# pylint: disable=protected-access`
  (drop the duplicates at 108 and 316).
- Reorder classes to source order: request lifecycle (`__init__`, `_resolve_elements_to_plot`,
  `_resolve`, `add_*`), deprecation, show/context, then a new `TestSubPlots` last.
- Rename/merge: `test_resolve_in_constructor_and_keep_resolve_idempotent` →
  `test_reuses_handler_when_resolve_is_repeated` (drop the redundant last assert);
  `test_build_properties_with_copied_kwarg_mappings` → build `viz` once, drop the unrelated
  `axes_visible` assert, name `test_keeps_style_kwargs_when_input_mappings_mutate`;
  `test_raise_for_nonexistent_image_selector` → use `images="nonexistent"`;
  `test_render_smoke_show_with_image_layer` + `test_show_updates_base_styles_from_kwargs` stay but
  rename to `..._when_...` form; `test_call_only_selected_layer_show_methods` and
  `test_call_points_layer_show_when_points_requested` → one parametrized test over
  `(selector kwargs, expected called layers)`.
- Add (beyond Stage 1 pins): `test_plots_all_spatial_types_when_no_selector_given` (list, not
  tuple); `test_adds_images_when_sampleid_given_with_shapes`; `test_parses_elements_to_plot_when_str_or_tuple`;
  `test_raises_when_layer_requested_for_unsupported_type` (`_layer_for_element_type(TABLES)`);
  `test_returns_figure_and_axes_when_show_completes` (types + `ax.figure is fig`);
  `test_draws_on_external_axes_when_show_receives_ax`; `test_resolves_coordinate_system_when_shown`;
  `test_prints_elements_and_settings_when_repr_requested` (`pretty(viz)` contains element ids,
  "Coordinate System", "BBox"); `test_updates_image_style_when_update_images_style_called`
  parametrized over the four `update_*_style` methods (assert the layer style field and that
  `renderers` were cleared after a prior `show()`).
- `TestSubPlots` (new, Stage 1 Task 7 pins plus): `test_applies_figure_kwargs_when_given`
  (`figsize`, `dpi`), `test_sets_equal_aspect_when_enabled` / `when_disabled`.

## Task 2 — `tests/plotting/_spatial/test__spatial_layers.py`

Replace every `mocker.Mock()` handler/factory with real handlers:
- `test_should_delegate_each_image_id_to_renderer` → `test_renders_one_image_per_selected_id`
  using `get_element_handler(mock_sdata_image, images=image_names)` (parametrized 1/2 images via
  the indirect fixture) and asserting `sorted(layer.renderers) == sorted(image_names)` and
  `len(plot_context.ax.images) == len(image_names)`.
- `test_should_skip_empty_shapes_and_render_non_empty` → add an empty `ShapesModel.parse`
  GeoDataFrame to `mock_sdata` as `"empty_shapes"` and a real handler over
  `shapes=["test_shapes", "empty_shapes"]`; assert `"empty_shapes" not in layer.renderers`.
- Same for points (`PointsModel.parse` of an empty frame).
- Keep the three `ElementLookupError` tests (rename without `should_`).
- Add `test_clears_renderers_when_style_updated` and `test_reuses_renderers_when_shown_twice`
  (spy on `get_renderer`).

## Task 3 — `tests/plotting/_spatial/test__images.py`

- Delete `_FakeImageAtScale`, `_FakeDataTree`, and the `get_transformation` /
  `ImageProperties.from_spatial_image` / `ColorTransform` patches; use `mock_sdata_multiscale`
  (Stage 1 Task 0) + a real `ImageHandler.from_inputs(...)`.
- `TestImageStyle`: `test_returns_explicit_scale_when_set` (keep), `test_raises_when_bbox_missing`
  (keep), `test_picks_coarsest_scale_covering_viewport` (Stage 1 Task 11, parametrize viewport
  sizes (3, 3)@200 → `/scale1`; (6, 6)@200 → `/scale0`; (1, 1)@100 → `/scale2`).
- Rename `TestImageRenderer` → `TestImageRendererFactory`; `test_returns_none_scale_when_data_is_dataarray`
  with a real single-scale image; `test_render_image_and_apply_limits` → real handler, real
  `ColorTransform` (assert `image.get_extent()`/`origin` as today plus `len(ax.images) == 1`).
- Add `TestImageRenderer::test_raises_clear_error_when_crop_has_fewer_than_two_pixels` (Stage 1
  Task 12) and `test_computes_extent_from_pixel_centers` (2×3 image at unit spacing → extent
  `(-0.5, 2.5, 1.5, -0.5)` for origin upper).

## Task 4 — `tests/plotting/_spatial/test__shapes_styles.py`

- Move `_unit_square`, `_large_cell_polygons` to the top of the module (or `tests/_factories.py`
  if reused), delete `_DummyData` (Stage 1 Task 12 removes the `"agg"` hack) and feed real
  `pd.DataFrame`s; replace `"count" in repr(agg)` with `isinstance(agg, ds.count)` /
  `isinstance(agg, ds.by) and isinstance(agg.reduction, ds.count)`.
- `TestSpatialObjectStyle` docstring → "Title generation" (or delete the class if `plot_title`
  is removed — decision 7).
- Add `TestAnnoGeomsStyle` (Stage 1 Task 3), `TestGeomStyle` legend cases (Stage 1 Task 2),
  `test_sets_backend_when_as_geopandas_flag_used`, `TestDatashaderStyle::test_converts_alpha_when_float_or_int`
  (parametrized `1.0→255`, `0.5→127`, `200→200`), `test_computes_canvas_size_when_data_is_gdf_or_dask`
  (one `dask.compute` — spy `map_partitions` call count == 1), `TestSpotsGeomStyle::test_buffers_once_when_set_markersize_repeated`.

## Task 5 — `tests/plotting/_spatial/test__shapes_render.py`

- Module docstring → "Renderer factories and datashader/geopandas renderers for shapes and
  points."; `_factory` docstring ("real handlers"); `_datashader_factory` → build the shapes via
  `ShapesModel.parse` instead of assigning `gdf.attrs` by hand; set `plot_context.context.bbox`
  *before* constructing renderers everywhere (after Stage 1 Task 12 the canvas depends on it);
  parametrized docstrings "agg=None" → "Continuous aggregations render without error".
- New `TestShapesGeomRender` (Stage 1 Task 9 pins plus `test_draws_polygons_and_boundaries_when_no_column`,
  `test_colors_boundaries_by_group_when_discrete_column`, `test_skips_boundary_overlay_when_edgecolor_set`).
- `TestShapesRendererFactory`: add `test_applies_category_dtype_to_style_data_when_discrete`
  (Stage 1 Task 12), `test_resolves_anno_style_when_lname_column`, `test_resolves_points_style_when_geometry_is_point`,
  `test_resolves_cells_points_style_when_over_threshold`.
- `TestDatashaderRenderEdgeCases`: add `test_reports_same_canvas_in_repr_and_render`
  (Stage 1 Task 12) and `test_renders_once_per_show_when_repeated` (data unchanged after two
  `render()` calls — Stage 1 Task 1).
- `TestPointsRendererFactory`: add `test_computes_dask_once_when_resolving`
  (count `.compute` calls via `mocker.spy(dd.DataFrame, "compute")` ≤ 2 after Stage 1 Task 12 —
  mark `xfail(strict=True)` until then if Stage 1 ships first without the pass consolidation).

## Task 6 — `tests/plotting/_spatial/test__base_styles.py`

- `test_merge_element_and_style_with_subkey_precedence` → docstring "Element kwargs override the
  base style; style-only keys survive."; Stage 1 Task 4 parametrized merge cases live here.
- Add `TestSpatialFigure::test_reads_style_from_existing_figure` (`figsize` is a tuple, `dpi`,
  `facecolor` rgb), `TestPlotContext::test_derives_label_color_from_facecolor` (parametrized
  `"black"→"white"`, `"white"→"black"`, `"#000"→"white"`), `test_updates_styles_when_kwargs_given`,
  `test_resets_axes_when_called` (figure `None`, `ax` adopted), `TestLegendStyle::test_exports_legend_kwds_without_base_fields`.
- `TestFontSizeStyle`: Stage 1 Task 8 pins; parametrize the derived-size test.

## Task 7 — `tests/plotting/_spatial/test__show_plots.py`

Rename the two tests (`test_logs_deprecation_when_show_image_constructed`, …); otherwise keep.

## Verify

`uv run pytest tests/plotting -q` (expect > 127, all green, no new warnings — `filterwarnings =
error` is on), `uv run pytest tests/plotting --cov=src/sidus/plotting/spatial_plots.py
--cov=src/sidus/plotting/_spatial --cov-report=term-missing` (target: no untested public method
on `SpatialPlot`/`SubPlots`; every renderer `render()` executed once through a real handler),
`uv run ruff check tests`, `uv run pylint tests/plotting`. Report the coverage gaps that remain.
