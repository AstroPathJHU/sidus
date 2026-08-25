# `scheme` and discrete-column coupling

Type: grilling
Status: resolved

## Question

`AnnotatedRendererFactory._is_discrete` (`_shapes_render.py:303-313`) treats any
`scheme` in `style.kwargs` as discrete, so a numeric column with `scheme="quantiles"`
is routed through `_column_to_category` and stringified before geopandas sees it — and
`mapclassify`, which geopandas needs for `scheme`, is not a dependency. Decide the
intended `scheme` contract at the source: pass numeric data + `scheme` through to
geopandas (letting it raise about `mapclassify`, consistent with the
no-entry-validation decision), drop `scheme` support, or keep the current coupling as
intended behaviour.

## Answer

The feature is fundamental and cannot be dropped; it is redesigned in its own spec
(decided with Ben, 2026-08-25): `.agents/issues/scheme-classification/spec.md`.

- Evidence (probes, this session): a numeric column + `scheme="quantiles"` through
  the real `SpatialPlot` seam crashes — `_is_discrete` treats `scheme` as discrete,
  `_column_to_category` stringifies the values, and mapclassify's quantile math dies
  on the strings deep in scipy (`TypeError: can't multiply sequence by non-int of
  type 'float'`). The ticket's premise that mapclassify is not a dependency is
  stale: `mapclassify >= 2.11.0` is in pyproject and installed. A direct geopandas
  pass-through of the same numeric data works (4 quantile bins, range-labelled
  legend), and the legend routing half of the coupling is actually right — geopandas
  emits a patch legend for scheme, so `DiscreteGeomLegend` applies.
- History (Ben): the original contract routed category codes passed as columns and
  coloured them categorically — data values and colours both categorical. The
  scheme→discrete coupling was a hack for one specific use case; it broke and was
  never fixed.
- Decided contract: `scheme` keeps the geopandas meaning but sidus executes it.
  Run `mapclassify.classify(values, scheme, k…)` on the resolved column before
  backend dispatch, materialize the `.yb` class ids as a derived categorical
  column, and swap `resolved_column` to it. Downstream then needs no special
  cases — an ordinary discrete column (categorical cmap, `DiscreteGeomLegend`,
  ticket-03 boundary coding, `DiscreteDatashaderStyle`) — and the `scheme is None`
  datashader gate (`_shapes_render.py:454`) disappears, so scheme'd plots route
  over dask. Use the newer `classify()` API; valid scheme names come from the
  `mapclassify._classify_API._classifiers` registry (probe-verified on 2.11.0).
- Interim: current behaviour stays as-is (known broken) until the spec lands; a
  stopgap would be throwaway work on a seam the redesign replaces.
- The colour-fixes hand-off proceeds with the 03/04 decisions only; everything
  scheme-related, including boundary reuse of binned codes, is owned by the new
  spec.

## Comments
