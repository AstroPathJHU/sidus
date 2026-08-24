# Stage 2 — Spatial plotting docstrings and type hints

Status: ready-for-agent
Blocked by: 01

Part of `../spec.md` (§2, §3). Needs: Stage 1 (names it introduces are documented
here). Load `sidus-documentation` + its `type-hints.md`, `public-docstrings.md`,
`private-docstrings.md`, `sphinx-references.md`, `docstring-substitution-refs.md` before editing.
Rules that bind every item: Google style, ≤ 90-char prose; public = `sidus.plotting.__all__`
(`SpatialPlot`, `SubPlots`, `ShowImage`, `ShowShapes`) and their public methods/attributes;
everything under `_spatial/` is internal (one-line-plus docstrings, no Examples, no change-log);
type hints carry the contract (no types repeated in prose); `**kwargs` unannotated; accept-side
enum params hint `str`; no new one-off aliases — reuse `ElementInputTypes`
(`tools/elements/_input_parsers.py:26`), `BBoxInputType` (`shared/_types.py:25`),
`ColorType`/`ColorInputType`; `%{...}s` substitutions for shared args; internal refs
`:class:`~.Name``, external intersphinx (`:meth:`~geopandas.GeoDataFrame.plot``,
`:func:`~matplotlib.pyplot.figure``, `:func:`~datashader.transfer_functions.shade``).
Verify with `uv run pytest src/sidus/plotting -q` (doctests) and
`uv run pytest tests/shared/_docs/test__docstring.py -q` (placeholder sweep); do **not** build
Sphinx.

## Task 1 — `spatial_plots.py` (public)

- Module docstring → "Static spatial plots for :class:`~spatialdata.SpatialData` elements."
- `SpatialPlot` class docstring: purpose paragraph (layers images/labels/shapes/points of a
  resolved element set onto one matplotlib axes; styles per layer; `show()` renders); Args in
  signature order using existing substitutions (`%{data}s`, `%{sampleid}s`, `%{images}s`,
  `%{labels}s`, `%{shapes}s`, `%{points}s`, `%{column}s`, `%{where}s`, `%{coordinate_system}s`,
  `%{bbox}s`) and new text for
  `scale` ("Multiscale level to render; ``None`` picks the coarsest level that still covers the
  viewport"), `ax`, `imshow_kwargs` (→ `ImageStyle` fields, remainder to
  :meth:`~matplotlib.axes.Axes.imshow`), `labels_kwargs`, `shapes_kwargs` (→ `ShapeStyle` fields,
  per-feature sub-mappings `cells_kwargs`/`anno_kwargs`/`spots_kwargs`, remainder to
  :meth:`~geopandas.GeoDataFrame.plot`), `points_kwargs` (→ `DatashaderStyle` fields),
  `fig_kwargs` (→ `SpatialFigure` fields `figsize`, `dpi`, `facecolor`, `layout`; remainder to
  :func:`~matplotlib.pyplot.figure`), `legend_kwargs` (`legend` flag + :meth:`~matplotlib.axes.Axes.legend`
  kwargs, applied to shapes), `elements_to_plot` (`%{element_type}s` style list; defaults from
  which selectors were passed, `sampleid` adds images), `**axes_kwargs` (`SpatialAxes` fields
  `axes_visible` — **default ``False``** —, `fontsize`, `label_color`, `origin`; remainder to
  :meth:`~matplotlib.axes.Axes.set`). Add `.. note::` on per-feature shapes defaults and a
  `.. seealso::` to :class:`~.SubPlots` and the tutorial; one code-block Example (`SpatialPlot(
  data=sdata, sampleid="pt15", shapes="cells", column="phenotype").show()`).
  Define the repeated per-layer kwargs text once as substitutions
  (`%{imshow_kwargs}s`, `%{shapes_kwargs}s`, `%{points_kwargs}s`, `%{fig_kwargs}s`,
  `%{legend_kwargs}s`) in `shared/_docs/_substitutions.py` so `show()` and `_update_styles`
  reuse them.
- Signature hints: `images`/`labels`: `ElementInputTypes | DataArray | DataTree | None`;
  `shapes`: `ElementInputTypes | GeoDataFrame | None`; `points`: `ElementInputTypes |
  dd.DataFrame | None`; `sampleid`: keep; `bbox: BBoxInputType | BBox | None`;
  `scale: str | int | None` keep; `elements_to_plot: str | Sequence[str] | None`.
- Attributes: `self.sdata: SpatialData` (annotate + keep docstring), `self.ehandler`,
  `self.plot_context: PlotContext` (add attribute docstring).
- `__str__`/`_repr_pretty_`: `self` unannotated; `cycle: bool` with `# noqa: FBT001` as in
  `_base_styles.py:174`; one-line docstrings; mention repr resolves elements (post Stage 1 Task 13).
- `coordinate_system`: Returns + `Raises: ValueError: before elements are resolved`; hint
  `str | None`.
- `_resolve_elements_to_plot`: rename param `image` → `images`; hints `sampleid: str | Mapping[str,
  Any] | Sequence[...] | None`, selector params `Any | None` (only presence matters), return
  `list[DataElementType]`; note that sample-mapping ``elements`` selections are not inspected.
- `_resolve`: "Resolve requests into an :class:`~.ElementHandler` once; ``add_*`` clears it."
  Drop "return idempotent handler", fix "a an", state that the auto bbox comes from the plotted
  element types (Stage 1 Task 10).
- `_update_styles`: Args via the new substitutions; document the new-figure-per-show contract
  (decision 3: constructor `ax` applies to the first show only) and the `ax` + `fig_kwargs`
  `Raises`.
- `update_*_style`: fix "constuction"; public → Args (`**kwargs` described as the same keys as the
  constructor mapping), Returns `Self`, note renderers are rebuilt on next `show()`;
  `update_labels_style` text must not say "image color transformation" until labels colouring
  exists.
- `add_image/add_shapes/add_points/add_labels`: public → describe `*args`/`**kwargs` as forwarded to
  :func:`~.element_request` (`%{request_sampleid}s`, `%{request_name}s`,
  `%{request_coordinate_system}s`, `%{request_config_kwargs}s` substitutions already exist),
  Returns `Self`, one short Example each or a shared `.. seealso::`.
- `show`: Args (`ax`: "Axes to draw on directly. ``None`` creates a new figure from
  ``fig_kwargs``; every show is independent and earlier figures stay open" — decision 3),
  `**kwargs` via substitutions, **Returns**
  `tuple[Figure, Axes]`, **Raises** `ValueError` (ax + fig_kwargs), Example.
- `SubPlots`: class docstring Args (`*args: SpatialPlot` — drop the duck-typing sentence),
  `columns` (must be ≥ 1), `set_aspect`, `**kwargs` (→ :func:`~matplotlib.pyplot.figure`, defaults
  `layout="constrained"`, `figsize=(4, 4)`, `dpi=200`); attribute docstrings for `fig: Figure` and
  `axs: list[Axes]`; Example mirroring the tutorial; `_fig_defaults(self, fig_kwargs: Mapping[str,
  Any]) -> dict[str, Any]` with a one-line docstring (or make it a `@staticmethod`).

## Task 2 — `_base_styles.py` (internal)

- `SpatialStyleBase`: `data: GeoDataFrame | DataArray | DataTree | dd.DataFrame | None = None`;
  seealso block → plain bullet list (current "- " inside a definition list renders oddly);
  `from_inputs`/`from_element`/`from_style`/`to_kwargs`: replace "This method can be extended…"
  filler with what they do (`from_element`: element config beats the layer style; `sub_key`
  selects the per-feature mapping such as ``"cells_kwargs"``); `_resolve_datakey` one-line
  docstring; `_merge_dicts`: "later mappings win; ``None`` and empty query/column/where values are
  skipped" (matches the Stage 1 fix); `style_update_kwargs` fine.
- `FontSizeStyle`: field docstrings must match `_used_for` (title → ``small``, axis labels and
  tick labels → ``xx_small``; `x_large`/`large`/`medium` currently unused by the axes — say so or
  rewire `_used_for`, Ben's call); `fontsize` default → `SpatialPlotDefaults.FONTSIZE`;
  `_set_fontsize(color: ColorType | None)` doc "``None`` leaves the colour unchanged";
  `_handle_tick_fontsize(max_tick: float | None)`; note that it also colours tick labels;
  `handle_fontsizes` Args one line each.
- `SpatialFigure`: "Style Style" → "Figure style"; `figsize: tuple[float, float]` and
  `from_figure` must agree (`tuple(figure.get_size_inches())`); `layout: str | LayoutEngine |
  None` (or normalise to `str | None`); `create_figure` docstring.
- `SpatialAxes`: "Style Style" → "Axes style"; `origin: Literal["upper", "lower"]`;
  `label_color` → "Explicit colour for axis labels and ticks; ``None`` derives it from the figure
  facecolor"; `prop_cycle` → document that it is currently not applied (decision 7 deferred wiring/removal);
  `fontsize_style` fine; keep `bounds_to_extent` docstring (it is correct and valuable).
- `LegendStyle`: `to_kwargs` docstring → what the mapping feeds (`ShapesLayer`); document
  `to_legend_kwds` (Stage 1 Task 2).
- `PlotContext`: class docstring → "Figure, axes, and style state shared by all layers of one
  plot, plus the resolved :class:`~.SpatialContext`."; `figure` → `field(default=None,
  init=False)`; `update_styles` Args; `create_axes` → note it adopts a provided axes' figure and
  re-derives `fig_style` from it; `reset_axes` → "Forget the current figure and adopt ``ax`` (or
  ``None`` so the next :meth:`create_axes` creates a figure)."; `_get_label_color` → use
  `matplotlib.colors.to_rgb` luminance instead of the string list (doc accordingly);
  `handle_fontsizes(xmax_tick: float | None, ymax_tick: float | None)`; `set_axes_extent` Raises
  when `context.bbox` is ``None``; `viewport_size` keep.

## Task 3 — `_spatial_layers.py`, `_utils.py`, `_show_plots.py`

- Module docstrings: "Per-element-type layers that turn resolved elements into renderers." /
  "Pretty-printing helpers and deprecation shims for :class:`~.SpatialPlot`." /
  "Deprecated wrappers kept for :mod:`sidus.plotting` backwards compatibility."
- `SpatialLayer`: inherit `ABC` (keeps `@abstractmethod` honest) or drop the decorators;
  `renderers: dict[str, ImageRenderer | ShapesGeomRender | DatashaderRender]`; `style` initialised
  by subclasses (drop the placeholder or hint `SpatialStyleBase`); `get_renderer` → "Build the
  renderer factory for this layer's element handler; raises :class:`~.ElementLookupError` when
  the handler holds no elements"; `_get_renderers`/`get_renderers` one-liners that differ
  (cache vs. compute); `update_style`, `clear_renderers`, `show` fine.
- `ImageLayer`/`ShapesLayer`/`PointsLayer`: `Mapping[str, Any]` params; docstrings name the right
  element type ("Shapes layer: one renderer per non-empty GeoDataFrame", "Points layer: one
  datashader renderer per non-empty dask frame"). (`element_type` docs belong to the
  `labels-rendering` spec.)
- `_SpatialPlotPrettify`: "pritty" → "pretty"; `repr_plot_settings(coordinate_system: str | None)`.
- `_check_imvisible_deprecation`: Returns → "``elements_to_plot`` without ``IMAGES`` when
  ``imvisible`` is ``False``, with it appended when ``True``; unchanged when ``None``"; hint the
  input as `Sequence[DataElementType]`, output `list[DataElementType]`.
- `_show_plots.py`: class docstrings fine; add `.. deprecated::`-style one-liner pointing at
  :class:`~.SpatialPlot`.

## Task 4 — `_images.py`

- `ImageStyle`: delete the "Previous defaults:" block; one sentence + field docs; `ctransform:
  str | Callable[..., Any] | None`; `scale_from_bbox_and_axes(...) -> str | int | None` with the
  post-Stage-1 rule ("coarsest level whose pixel extent still covers the viewport"), Raises for
  missing bbox.
- `ImageRenderer`: `scale: str | int | None`; `_repr_pretty_` one-liner; `extent_from_center_coords`
  keep the pixel-centre explanation (it is correct) and document the < 2-pixel guard.
- `ImageRendererFactory`: Args (`images: ImageHandler`), `update_style` → "Merge the element's
  config into the base style for ``element_id``"; `get_scale -> str | int | None`;
  `resolve_renderer(element_id: str) -> ImageRenderer` ("Load the image for the plot bbox/scale and
  return its renderer"); drop the unused `image_data` parameter.

## Task 5 — `_shapes_styles.py`

- `SpatialObjectStyle`: `resolved_column` attribute docstring ("column actually used for
  colouring; set from ``query`` by :meth:`resolve_column`"); `backend: Literal[...]` on both it and
  `PointsStyle`; `column` doc → "Column or query projection used to colour geometries"; `where`
  doc → "Filter applied before plotting; mapping of column → values, a predicate, or a where
  expression"; `datashader_threshold` → reference the constant; `_get_filter_label -> str |
  None`; `plot_title(elements: Sequence[AnnotatedSpatialElement], samples: Sequence[str] | None)
  -> str | None` (kept — decision 7 deferred its removal); `resolve_column` fine.
- `DiscreteGeomLegend`: drop the `legend_kds`/`self._geom_kwargs` sentences; say these are the
  :meth:`~matplotlib.axes.Axes.legend` defaults used when ``legend=True``.
- `ShapeStyle`: `as_datashader`/`as_geopandas` docs with double backticks; `TAG` typed
  `ClassVar[type[SpatialFeature]]` consistently (decision 7 keeps it; then `PointsGeomStyle.TAG`
  cannot be `"points"`).
- `GeomStyle`: `edgecolor: ColorType | None`, `edgealpha: float | None` ("``None`` follows
  ``alpha``"), `legend` doc ("geopandas backend only"), `legend_kwargs` InitVar doc, `legend_kwds`
  doc (explicit entries win over the legend class defaults), `legend_cls: type[ContinuousGeomLegend]
  | type[DiscreteGeomLegend]`; `scheme` doc ("classification scheme passed to
  :meth:`~geopandas.GeoDataFrame.plot`; requires ``mapclassify``" — decision 10); `to_kwargs`
  lists the forwarded keys incl. ``legend``.
- `AnnoGeomsStyle`/`CellsPolygonGeomStyle`/`CellsPointsGeomStyle`/`SpotsGeomStyle`: one-line
  purpose + only the overridden defaults; `use_radius` text once on `PointsGeomStyle`, subclasses
  say "Defaults to ``False``: cells plot as sized markers"; `SpotsGeomStyle` → "Spot geometry
  defaults" with `:class:`~.PointsGeomStyle``; remove "# 5 * markerscaling".
- `DatashaderSpread`/`DatashaderDynSpreadStyle`: `how` → "Compositing operator passed to
  :func:`~datashader.transfer_functions.spread` (``'over'``, ``'add'``, ``'saturate'``,
  ``'source'``)"; `mask: np.ndarray | None`.
- `DatashaderStyle`: `alpha: int | float` ("floats ≤ 1 are fractions, ints are 0–255");
  `spread` gets its own docstring; `spread`/`dynspread` hints `int | float | DatashaderSpread |
  Mapping[str, Any] | None`; `color_key: ColorInputType | None`; `_validate_spread(val, cls:
  type[DatashaderSpread] | type[DatashaderDynSpreadStyle], name) -> DatashaderSpread |
  DatashaderDynSpreadStyle | None`; `compute_canvas_size` Args/Returns already good; `get_agg_func(ganno: GeoDataFrame | dd.DataFrame) -> ds.Reduction`
  (import `datashader.reductions.Reduction`); `to_kwargs` fine.
- `DiscreteDatashaderStyle`: `color_baseline: ColorType | int` or explain the ``0``; same
  `get_agg_func` hints.

## Task 6 — `_shapes_render.py`

- `ShapesGeomRender`: style union incl. `AnnoGeomsStyle`; `prepare()`/`render()` split docs (Stage
  1 Task 1); `_column_boundaries` → "Draw boundaries as a :class:`~matplotlib.collections.LineCollection`
  coloured by ``resolved_column``"; `_plot_boundaries` one-liner keeps the skip rules.
- `DatashaderRender`: `_validate_span_for_colorize(agg: xr.DataArray)`; `_render_to_canvas(...,
  agg_function: ds.Reduction) -> xr.DataArray`; `_get_canvas` doc → the canvas spans the data
  extent by design and the repr's canvas is an estimate (decision 8).
- `AnnotatedRendererFactory`: `handler: ShapesHandler | PointsHandler`; `_is_discrete` one-line
  docstring; `_resolve_cmap` → drop 'tab10' sentence (delegates to
  :func:`~.validate_dataframe_cmap`); `_resolve_datashader_style -> type[DatashaderStyle] |
  type[DiscreteDatashaderStyle]`.
- `ShapesRendererFactory`: `_get_shape_key -> tuple[GeoDataFrame, SpatialFeatureType | None]`,
  docstring without typos and stating rows with a null instance id are dropped;
  `_update_shapes_style(..., shape_type: SpatialFeatureType | None)` → "Merge the element config
  and the per-feature ``<type>_kwargs`` into the base style"; `_resolve_geopandas_style -> type[...]`
  incl. `AnnoGeomsStyle`; `resolve_renderer` Returns `None` when the colour column is all null.
- `PointsRendererFactory`: `points: PointsHandler`; `_update_points_style` docstring;
  `resolve_renderer -> DatashaderRender | None`.

Verify: `uv run pytest src/sidus/plotting tests/shared/_docs -q`; `uv run ruff check src`;
`uv run pylint src/sidus/plotting`.
