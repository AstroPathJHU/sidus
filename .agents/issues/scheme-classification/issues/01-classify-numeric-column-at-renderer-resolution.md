# 01: Classify a numeric column at the style's value-resolution seam

**What to build:** Colouring a numeric shapes column with a `scheme` produces a
classified plot instead of being silently ignored, on both backends. The shared
spatial-object style gains a `resolve_values` method, a sibling of `resolve_cmap` and
`resolve_geometries`, that owns making the per-render frame's colour column the known
categorical the backend draws: it classifies when a scheme is set and otherwise performs
the categorical retype `resolve_cmap` does today, which loses that side effect. Both the
geometry renderer and the datashader renderer call it on the per-render frame before
`resolve_cmap`. On its first call it fits mapclassify's functional classify interface on
the frame's non-null values with the class count and any classifier keywords, reads what
it needs off the fitted classifier once, and memoizes it on the renderer's style as plain
data: every bin edge in bin order, the bin edges of the classes with observations, and
the classifier's range labels. Later calls apply only, so a re-show never refits. The
colour column is replaced in place, under its own name, by an ordered categorical whose
categories are all bin edges, taking the class array the fit already produced; the
present edges land in the style's present-categories field, so the existing colormap
validation aligns the colormap to every class while requiring a colour only for present
ones, and an empty class keeps its colour and legend entry. Range labels reach the
geopandas legend through the legend keywords it honours for a categorical column,
injected when the geometry style dumps its backend kwargs rather than by mutating the
stored legend keywords.

Also in this slice:

- **The factory settles discreteness and validates without reading values.** When a
  scheme is set, column validation marks the column discrete without running the
  discreteness discovery, raises the existing named plotting exception when the column's
  dtype is not numeric, and warns through the `WARN` + warnings transport when an
  explicit `categorical=False` contradicts the scheme, then classifies anyway. It keeps
  the existing non-null reduction, so an all-null scheme'd column still yields no
  renderer.
- **Scheme'd elements route to datashader** (folded in from ticket `03`): backend
  auto-selection considers only the geometry count, so a scheme'd shapes element above
  the datashader threshold resolves the datashader renderer and the discrete datashader
  style, one below it stays on geopandas, and an explicit backend is honoured in both
  directions. Nothing in backend selection references the scheme.
- **Deletions, not repairs.** The dead classification step on the renderer factory, the
  unused private column prefix in the plot constants, and the datashader gate are
  removed.
- **`scheme` with an explicit colour, or with no resolved column, is inert**, preserving
  the rule that an explicit colour supersedes a column.
- **Nothing outside the per-render frame changes.** The frame handed to the renderer is
  the handler's own frame with its colour column's dtype unchanged, and the SpatialData
  element is untouched.
- **Fitted facts are render-time facts.** Bin edges, present classes, and labels exist
  on the renderer's style only after its first render, and a style update rebuilds the
  style from its declared fields only.

Scope of this slice is the in-memory frame: shapes through geopandas, and shapes through
datashader once the gate is gone, both of which draw a per-render GeoDataFrame. The
lazy-frame branch of the apply is ticket `04`; until it lands, a scheme on a points
element is no worse off than today, where points cannot be classified at all.

**Blocked by:** None (can start immediately). Scheme'd boundary colour agreement falls
out of the geometry renderer's existing "boundaries reuse the fill's coding" contract,
so there is no scheme-specific boundary work here.

**Skills:** `sidus-dataflow-management`, `sidus-exceptions`, `sidus-documentation`,
`sidus-pytest-conventions`

**Status:** done

- [x] A numeric column with a scheme renders the requested number of classes, coloured
      in class order, lowest class first, with a discrete legend, pinned at the renderer
      seam through a directly constructed geometry renderer holding a style with
      `scheme` set, following the shapes-render suite's renderer-class tests that inject
      resolved style facts.
- [x] After a render the resolved style carries every bin edge in bin order and the bin
      edges of the present classes; the per-render column is an ordered categorical of
      all bin edges under its own name; an empty class keeps its legend entry.
- [x] Legend text shows each class's numeric range by default, read off the axes the
      render drew; outlines match fills for a classified column.
- [x] Classifier names are accepted in the forms mapclassify's registry normalizes, and
      classifier-specific keywords reach mapclassify, asserted against mapclassify's own
      fit on the same values.
- [x] Two renders of one renderer fit once, pinned with the shapes-render suite's
      `mocker.spy` pattern.
- [x] The datashader renderer draws one image from a classified in-memory frame through
      the discrete datashader style.
- [x] At the shapes factory's renderer-resolution seam: a scheme'd column resolves with
      the discrete legend class and discrete style classes; `scheme` with
      `categorical=False` warns through the logger and still resolves as discrete; a
      non-numeric column raises the named plotting exception, asserted by its own type;
      a scheme alongside an explicit colour, or with no resolved column, is inert; an
      all-null column yields no renderer; the frame handed to the renderer is the given
      frame with its dtype unchanged.
- [x] Routing at the same seam, beside its existing backend-threshold pin: a scheme'd
      element above the datashader threshold resolves the datashader renderer and the
      discrete datashader style, one below it stays on geopandas, and an explicit backend
      is honoured in both directions.
- [x] `resolve_cmap` no longer retypes the frame; `resolve_values` is the documented
      owner of that step for classified and plain categorical columns alike, and the
      shapes-styles suite pins that `scheme` stays absent from the kwargs the geopandas
      backend receives while the range labels are present in them.
- [x] The plot-level suite gains only its delta: a `scheme` in `shapes_kwargs` reaches
      the resolved style and yields the requested class count after a show, and the
      existing re-show pin gains a class-count assertion so it cannot pass on an
      unclassified column.
- [x] The dead factory classification step, the private column prefix constant, and the
      datashader gate are deleted; backend selection references no scheme.
- [x] `scheme`, the class count, and the classifier keywords remain documented,
      type-hinted options on the shared spatial-object style base, with docstrings that
      describe the classified column's categories and the render-time facts.
- [x] No edits outside the plotting subpackage beyond removing the prefix constant from
      the plot constants; the shared discreteness predicate, the shared colour tools,
      the series utilities, and the element handlers are untouched.
- [x] Targeted pytest and ruff pass warnings-clean, with test data that avoids the tied
      values that make mapclassify warn.

## Comments

- Implemented. `scheme`, `k`, and `classification_kwds` moved from `GeomStyle` to the
  shared `SpatialObjectStyle` base; `GeomStyle.to_kwargs()` no longer forwards `scheme`
  to geopandas. Classification lives in
  `AnnotatedRendererFactory._classify_column` (`_shapes_render.py`), called from
  `ShapesRendererFactory.resolve_renderer` after the resolved-column null check and
  before backend selection; it fits `mapclassify.classify` on the non-null values only
  (mapclassify silently mis-classifies unfiltered NaNs) and writes an ordered
  categorical, coded in bin order, onto a per-render copy under a
  `plotconst.SpatialPlotDefaults.SCHEME_COLUMN_PREFIX`-prefixed column name.
- The backend auto-select gate at the old `self.style.kwargs.get("scheme")` site was
  repointed to the new `self.style.scheme` field to preserve its current behaviour
  (scheme'd shapes stay off datashader) — the field promotion would otherwise have
  silently made that check dead code, since `scheme` no longer lands in `.kwargs` once
  it is a declared field. Ticket `03` still owns removing the gate itself.
  `self.style.scheme` is deliberately never cleared after classification, precisely so
  that gate keeps seeing whether a scheme was requested.
  `shared/_constants/plotconst.py` (the prefix) and `logging/_log_constants.py` (the
  `WARN` conflict message) were touched under the ticket's own carve-outs — "a
  sidus-private prefix in the plot constants" and "the WARN + warnings transport" name
  these modules directly, even though they sit outside `src/sidus/plotting/`.
- Reopened 2026-09-29. The two comments above describe the first implementation, which
  the later rework of plotting column handling unwound: the factory's classification
  step is no longer called, the prefixed derived column and its constant are unused,
  and the render-suite and plot-suite scheme pins were removed. The ticket body was
  rewritten to the spec's re-chosen seam, where the fit and the apply live together in
  the style's `resolve_values` method that both renderers call, and ticket `03`'s gate
  removal and routing pins were folded in. The field promotion, the geopandas
  non-forwarding, the named exception, the `WARN` conflict constant, and the
  shapes-styles pins from the first implementation still stand.
- Landed 2026-09-29 as commit `7b67c01` on the scheme-classification integration
  branch, with ticket `03`'s routing pins; code-review fixes in `966d10c`.
