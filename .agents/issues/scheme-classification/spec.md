# Scheme classification

Redesign `scheme` for spatial shape/point colouring as a sidus-native classification
step. Decided in the 2026-08-25 plotting review triage; the decision, evidence, and
history are recorded in
[`scheme` and discrete-column coupling](../plotting-review-triage/issues/06-scheme-discrete-coupling.md)
— read it before working here. The feature is fundamental to active analysis work
and must not be dropped.

## Contract

`scheme` follows the geopandas meaning — a mapclassify classification of a numeric
column into k classes — but sidus executes it, before backend dispatch:

1. Run `mapclassify.classify(values, scheme, k…)` on the resolved column.
2. Materialize the per-observation class ids (`.yb`) as a derived categorical
   column on the data.
3. Swap `resolved_column` to the derived column.

From there the pipeline requires minimum settings: the derived column is an
ordinary discrete column — categorical cmap resolution, `DiscreteGeomLegend`,
boundary coding per the colour-fixes contract, and `DiscreteDatashaderStyle` all
apply unchanged. Because classification is intercepted upstream of backend routing,
the `scheme is None` datashader gate (`_shapes_render.py:454`) is removed: scheme'd
plots route over dask/datashader like any discrete column.

The old scheme→discrete coupling in `AnnotatedRendererFactory._is_discrete`
(`_shapes_render.py:303-313`) is replaced by this interception; stringifying the
numeric column is what breaks today (mapclassify receives strings and crashes in
scipy).

## API notes (verified against mapclassify 2.11.0, already a dependency)

- Use the newer functional interface: `bp = mapclassify.classify(y, "box_plot")` —
  returns a classifier with `.yb` (bin id per observation), `.k`, and `.bins`
  (class boundaries, usable for legend labels).
- Valid scheme names live in the `mapclassify._classify_API._classifiers` registry
  (normalized: lowercase, underscores ignored — `"box_plot"` resolves to
  `BoxPlot`); classifiers include quantiles, equalinterval, fisherjenks,
  naturalbreaks, boxplot, stdmean, percentiles, and sampled variants.
- `classify()` also takes `k`, `pct`, `pct_sampled`, `truncate` — decide which are
  plumbed through the style.

## Open questions

- Dask cost: `classify()` needs materialized values, so the points path computes
  the column once at classification time. Acceptable at 100M+ points, or reach for
  `pct_sampled` / `FisherJenksSampled` above a threshold?
- Non-numeric column + `scheme`: error policy (today an inscrutable scipy
  `TypeError`; triage ticket 10 precedent is "backends raise their own errors").
- Legend labels: bare class ids from `.yb`, or range labels derived from `.bins`?
- Boundary colours reuse the derived class codes (extends the colour-fixes
  "boundaries reuse the fill's coding" principle to scheme).
- Where exactly the interception lives so shapes and points factories share it
  (`AnnotatedRendererFactory` seam), and the derived column's name/lifetime on the
  clone.

## Constraints carried from the triage map

Root causes only, no downstream guards; every verification command goes through
`uv run`; warnings are errors in pytest. Interim behaviour stays as-is (known
broken) until this spec lands — no stopgap patches on the old seam.
