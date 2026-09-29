# Scheme classification

Status: ready-for-agent

Redesign `scheme` for spatial shape and point colouring as a sidus-native
classification step.

Broken into tickets under `issues/`: `01` classifies a numeric column at the style's
value-resolution seam (the tracer bullet, including datashader routing), then `02`
legend label modes and `04` points classification each depend on `01` alone. `03` folded
into `01` and is closed as wontfix.

Vocabulary (renderer, resolved state, selection, plot schema) is defined in
`.agents/CONTEXT.md`. Constraints: root causes only, no downstream guards; changes stay
inside the plotting subpackage; every verification command goes through `uv run`;
warnings are errors in pytest.

## Problem Statement

`scheme` is the geopandas-standard way to colour a numeric column by classifying it
into k classes: quantiles, natural breaks, equal intervals. It is fundamental to active
analysis work. In sidus it does nothing, and does nothing in a way that is hard to
diagnose:

1. A numeric column plotted with a `scheme` is silently ignored. The scheme, the class
   count, and the classifier keywords are accepted as documented style options, but no
   classification runs. The column resolves like any other numeric column: a
   low-cardinality column is coloured by its raw values, a high-cardinality one
   continuously, the class count has no effect, and the legend shows raw values.
   Nothing tells the user that the request was not honoured.

2. `scheme` silently disables the datashader backend. Backend auto-selection refuses
   to pick datashader whenever a scheme is set, so a scheme'd element above the
   datashader threshold falls back to geopandas rendering, the one path that cannot
   carry it at scale, and the same request that works on 5,000 geometries becomes
   unusable on millions.

3. A points element cannot be classified at all, even though the points style declares
   the same options as the shapes style.

4. The pieces of an earlier attempt are still in the code: a classification step on the
   renderer factory that nothing calls, a private column prefix that nothing uses, and
   a backend gate that reads the scheme. They were written for a column-handling design
   the plotting subpackage no longer follows, so the seam has to be re-chosen rather
   than the old call restored.

The result is that a standard, documented colouring option is accepted and ignored, and
the classification feature the analysis work depends on is unavailable.

## Solution

`scheme` keeps its geopandas meaning, a mapclassify classification of a numeric column
into k classes, but sidus executes it. Each renderer classifies the values it actually
draws, once, the first time it renders: the resolved colour column of the per-render
frame is classified, and the column is replaced in place by an ordered categorical whose
categories are the classifier's bin edges, lowest class first. Later renders of the same
renderer reuse the fitted classes rather than refitting.

From there the pipeline needs no special cases. The classified column is an ordinary
categorical with known categories, so categorical colormap resolution, the discrete
geopandas legend, boundary colour coding, and the discrete datashader aggregation all
apply unchanged. Because classification is a value-resolution step that both renderers
perform, a scheme'd plot routes over dask/datashader exactly like any other discrete
column, and works on points elements as well as shapes.

The classifier's bin edges are the categories so that the classifier's bounds stay
visible on the plot, and every class is a category whether or not an observation falls
in it, so the colormap and the legend align to the whole classification and empty
classes are not lost.

Legend labelling is a user choice, because both readings are wanted at different times:
the classified column can present as its numeric ranges (the geopandas-parity default,
labels derived from the classifier's bin boundaries) or as bare class ids. The choice
changes only the text in the legend, never the colour any observation receives.

A `scheme` on a non-numeric column raises a clear sidus error naming the column and the
scheme before any data is read.

## User Stories

1. As a spatial-omics analyst, I want to colour a numeric column with
   `scheme="quantiles"` and get a classified plot, so that the standard geopandas
   colouring option works in sidus instead of being silently ignored.
2. As a spatial-omics analyst, I want every classifier in the mapclassify registry
   available by name, quantiles, equal interval, natural breaks, Fisher-Jenks, box plot,
   standard-mean, percentiles, and the sampled variants, so that I am not restricted to
   a sidus-curated subset.
3. As a spatial-omics analyst, I want scheme names to be accepted in the same
   normalized forms mapclassify accepts, so that `"natural_breaks"` and
   `"naturalbreaks"` behave identically.
4. As a spatial-omics analyst, I want to set the number of classes `k`, so that I
   control the granularity of the classification.
5. As a spatial-omics analyst, I want to pass classifier-specific parameters through to
   mapclassify, so that percentile, sampling, and truncation options stay reachable
   without sidus enumerating every classifier's signature.
6. As a spatial-omics analyst, I want the legend to show the numeric range of each
   class by default, so that a classified plot reads the same way it does in geopandas
   and I can see what the colours mean.
7. As a spatial-omics analyst, I want to switch the legend to bare class ids, so that I
   can present the classification compactly when the ranges are not the point.
8. As a spatial-omics analyst, I want the two legend label modes to produce identical
   colours for identical data, so that switching the label mode is a labelling change
   and never a silent recolouring.
9. As a spatial-omics analyst, I want classes coloured in class order, lowest class to
   highest, so that a classification reads as ordered rather than as an arbitrary
   categorical shuffle.
10. As a spatial-omics analyst, I want every class to keep its colour and its legend
    entry even when no observation falls in it, so that the same classification reads
    the same way across plots and an empty class is visible rather than collapsed away.
11. As a spatial-omics analyst, I want the classified column's categories to be the
    classifier's bin edges, so that the classifier's bounds are clear from the plot and
    from the resolved style.
12. As a spatial-omics analyst, I want a scheme'd shapes element above the datashader
    threshold to render with datashader, so that classification is usable at the scale
    my data actually has.
13. As a spatial-omics analyst, I want to classify a points element, so that the same
    colouring option is available for points as for shapes.
14. As a spatial-omics analyst, I want scheme'd polygon outlines to take the same
    colour as their own fill, so that a classified plot follows the same boundary
    contract as every other discrete column.
15. As a spatial-omics analyst, I want an explicit `backend="geopandas"` or
    `backend="datashader"` to be honoured for a scheme'd element, so that classification
    never overrides a backend I chose.
16. As a spatial-omics analyst, I want `scheme` on a non-numeric column to raise a
    clear sidus error naming the column and the scheme, so that I can fix my input
    without decoding a mapclassify traceback.
17. As a spatial-omics analyst, I want an unknown scheme name to fail with
    mapclassify's own message listing the valid classifiers, so that the error tells me
    what I can use.
18. As a spatial-omics analyst, I want a `scheme` set alongside an explicit `color` to
    be inert, so that the existing rule that colour supersedes column is not changed by
    classification.
19. As a spatial-omics analyst, I want to be told when I combine `scheme` with an
    explicit `categorical=False`, so that a contradictory request surfaces rather than
    resolving silently.
20. As a spatial-omics analyst, I want classification on a points element to cost one
    materialization of the colour column, so that classifying a large points element
    does not multiply my compute.
21. As a spatial-omics analyst, I want the class boundaries to depend only on my data
    and my parameters, so that the same request classifies the same way regardless of
    how many points the element has or which backend renders it.
22. As a spatial-omics analyst, I want the classified column to exist only on the frame
    a renderer draws, so that plotting never mutates my SpatialData element or the
    frame the handler returned.
23. As a spatial-omics analyst, I want repeated `show()` calls on a scheme'd plot to
    draw the same classification without refitting it, so that re-showing a plot stays
    stable and cheap in the way the renderer lifecycle work established.
24. As a spatial-omics analyst, I want a colormap I supply to align to the whole
    classification while only the classes present in my data need a colour, so that
    mapping and list colormaps behave for a classified column the way they do for any
    other categorical column.
25. As a sidus user, I want `scheme`, its parameters, and the legend label mode to be
    documented, type-hinted style options on both the shapes and points styles, so that
    they are discoverable the way every other style option is.
26. As a sidus user, I want the plot schema to show the scheme options I declared before
    anything renders, and the resolved style to show the fitted bin edges and present
    classes after a render, so that I can inspect a classification the way I inspect
    any other resolved plotting fact.
27. As a sidus maintainer, I want the presence of a scheme to settle a column as
    discrete without reading its values, so that the factory's discreteness discovery
    is skipped for a column whose discreteness is decided by construction.
28. As a sidus maintainer, I want the classification to live in one method on the
    shared spatial-object style that both renderers call, beside the existing colormap
    and geometry resolution hooks, so that the contract exists once and the factory
    stays a pure style-and-backend chooser.
29. As a sidus maintainer, I want the per-render colour column to keep its name after
    classification, so that no downstream seam has to learn a derived column name.
30. As a sidus maintainer, I want the classified column to be a categorical with known
    categories, so that the discrete datashader path aggregates it without an
    additional pass to discover its categories.
31. As a sidus maintainer, I want the fitted classes carried as plain data read off the
    fitted classifier once, so that nothing downstream recomputes from raw values what
    the classifier already knew, and nothing ships a classifier object into a dask graph.
32. As a sidus maintainer, I want `scheme` to stop being forwarded to geopandas, so
    that an already-classified column is not classified a second time by the backend.
33. As a sidus maintainer, I want the dead classification step, the unused column
    prefix, and the datashader gate deleted rather than repaired, so that there is one
    place classification happens and nothing left over from the earlier design.
34. As a sidus maintainer, I want the error raised as a named plotting exception
    through the Sidus log-then-raise pattern, so that failures match the package's
    exception style, stay catchable alongside the other plotting input errors, and are
    traceable in logs.
35. As a sidus maintainer, I want pinning tests for the classification contract, the
    backend routing change, and the label modes at the seams that own those
    behaviours, so that none of them can regress silently.
36. As an AFK implementation agent, I want every open question in this spec closed
    before I start, so that I am not inventing public behaviour mid-implementation.

## Implementation Decisions

- **Classification is a value-resolution step owned by the style and called by the
  renderers.** The shared spatial-object style base gains a `resolve_values` method,
  a sibling of the existing `resolve_cmap` and `resolve_geometries` hooks, that owns
  one job: make the per-render frame's colour column the known categorical the backend
  draws. It classifies when a scheme is set and otherwise performs the categorical
  retype that `resolve_cmap` performs today, which loses that side effect. Both the
  geometry renderer and the datashader renderer call `resolve_values` on the per-render
  frame before `resolve_cmap`. There is no new public API: `scheme` remains a style
  option. No classification helper is added to the shared tools or utils subpackages
  for a plotting-only concern.

- **The factory settles discreteness and validates without reading values.** When a
  scheme is set, the renderer factory's column validation marks the column discrete
  without running the discreteness discovery, raises the named error when the column's
  dtype is not numeric, and warns when an explicit `categorical=False` contradicts the
  scheme. The one data read it keeps is the existing non-null reduction that every
  declared-continuous column already pays, so an all-null scheme'd column still yields
  no renderer. Backend auto-selection considers only the geometry count; the gate that
  blocked datashader whenever a scheme was set is deleted, and an explicitly requested
  backend is always honoured.

- **The fit runs once per renderer, on the values it draws.** On its first call,
  `resolve_values` fits mapclassify's functional classify interface on the per-render
  frame's non-null colour values with the class count and the classifier keywords the
  user supplied. It reads what it needs off the fitted classifier once and memoizes it
  on the renderer's own style as plain data: every bin edge in bin order, the bin edges
  of the classes with at least one observation, and the classifier's range labels.
  Later calls apply only. Because the fit runs on the per-render frame, the class
  boundaries depend only on the selection's values and the user's parameters, never on
  element size or backend choice. Sidus never swaps in a sampled classifier on the
  user's behalf; mapclassify's sampled schemes remain available by name. mapclassify is
  already a declared dependency; valid scheme names come from its own registry, which
  normalizes case and underscores.

- **The colour column is replaced in place, under its own name, by an ordered
  categorical of all bin edges.** The categories are every bin edge in bin order, so
  the categorical codes are the class ids and every class is a category whether or not
  it is present. An in-memory frame takes the class array the fit already produced,
  with no second pass. A lazy frame applies a partition-wise lookup of each value
  against the bin edges, right-inclusive as mapclassify's own lookup is, with an
  explicit ordered categorical dtype, so the column carries known categories and no
  extra pass is needed. Missing values are already dropped from the per-render frame
  before classification. The column name does not change, so no derived-column prefix
  exists and the private prefix constant is removed.

- **Present classes drive colour resolution; all classes drive the dtype.** The style's
  present-categories field holds the bin edges of the classes with observations. The
  existing colormap validation then aligns the colormap to the column's full category
  list while requiring a colour only for the present classes, exactly as it does today
  for a pre-categorical column with unused categories. Empty classes therefore keep
  their place in the dtype, the colormap, and the legend.

- **Legend labelling is a style option with two modes, defaulting to ranges.**
  `scheme_labels` takes `"ranges"` or `"classes"`. Range mode labels every class with
  the classifier's range text, matching what geopandas emits today; class mode labels
  every class with its bare class id. Both modes pass their labels through the legend
  keywords geopandas honours for a categorical column, injected when the geometry style
  dumps its backend kwargs rather than by mutating the stored legend keywords. Category
  order, codes, and therefore every rendered colour are identical in both modes.

- **`scheme`, `k`, `classification_kwds`, and `scheme_labels` live on the shared
  spatial-object style base.** They are declared and documented once, so they apply to
  both shapes and points styles. The classifier-keyword mapping follows the existing
  `*_kwds` passthrough convention. Sidus supplies no default class count; omitted
  parameters fall through to mapclassify's own defaults.

- **`scheme` is not forwarded to the geopandas backend.** Sidus has already classified
  the column; passing the scheme on would ask geopandas to classify a categorical column
  a second time.

- **Fitted facts are render-time facts.** Bin edges, present classes, and labels exist
  on the renderer's style only after its first render, the same way the datashader
  renderer's canvas facts do, and the style repr shows them from then on. The plot
  schema shows the declared scheme options before any render. A style update rebuilds
  the style from its declared fields only, so fitted facts never leak into a rebuilt
  style, and a rebuilt style clears its renderers as it does today.

- **A non-numeric colour column with a `scheme` raises a named plotting exception at
  the factory's column validation**, through the log-then-raise pattern, naming the
  column and the scheme. It is the existing `SidusValueError` subclass in the plotting
  exceptions module, exported from the exceptions package, with the message constant on
  the exception class following the other plotting input errors. This does not reopen
  the standing decision against eager entry validation of backend kwargs: that decision
  governs kwargs sidus passes through to a backend, and sidus owns the classify call
  itself. Unknown scheme names, and mapclassify's own warning when a column has too few
  unique values for the requested class count, are left to mapclassify and surface at
  the first render.

- **`scheme` with an explicit `categorical=False` warns and classifies anyway**,
  through the `WARN` + warnings transport with the existing conflict message, naming
  the column.

- **A `scheme` with no resolved colour column is a silent no-op**, preserving the
  existing rule that an explicit colour supersedes a column.

- **Nothing outside the per-render frame changes.** The frame handed to a renderer is
  the handler's own frame, its colour column keeps its dtype, and the SpatialData
  element is untouched, keeping the copy-on-write purity the renderer lifecycle work
  established and leaving repeated `show()` stable.

- **No scheme-specific boundary work.** Boundary colour agreement for scheme'd elements
  follows from the geometry renderer's existing "boundaries reuse the fill's coding"
  contract.

- **Scope fence.** Changes stay inside the plotting subpackage, with two carve-outs: the
  plotting exceptions module already carries the named error, and the plot constants
  module loses the unused prefix constant. The shared discreteness predicate, the
  shared colour tools, the series utilities, and the element handlers are not edited.
  Root causes only: no downstream guards or compensating checks at consuming sites.

## Testing Decisions

- A good test asserts **external behaviour at the lowest seam that owns it**, internal
  seams included: the colours and legend text a render draws, the facts a resolved
  renderer's style carries, the style state produced from user kwargs, and the
  exceptions and warnings raised, never the internals of the classify call or the label
  construction. Exhaustive behaviour matrices live at the owning layer; higher entry
  points are pinned only for the delta they add.
- **Classification is owned by the renderer seam**, because the fit and the apply run
  when a renderer resolves its values. The shapes-render suite carries the matrix
  through a directly constructed renderer holding a style with `scheme` set, following
  that suite's existing renderer-class tests that inject resolved style facts: a
  numeric column with a scheme renders the requested number of classes in class order,
  the resolved style carries every bin edge and the present edges after the render,
  range labels are read off the axes the render drew, outlines match fills, an empty
  class keeps its legend entry, mapclassify's name normalization and classifier
  keywords take effect, two renders of one renderer fit once, and the datashader
  renderer draws one image from a classified frame through the discrete style. Prior
  art for reading drawn colours off the axes is that suite's boundary-colour helper;
  fit counts follow the `mocker.spy` pattern the suite's canvas-facts tests use.
- **The factory seam owns what resolution decides without data.** Pinned at the shapes
  factory's renderer-resolution seam: a scheme'd column resolves with the discrete
  legend and style classes, `scheme` with `categorical=False` warns through the logger
  and still resolves as discrete, a non-numeric column raises the named exception
  asserted by its own type, a `scheme` alongside an explicit colour or with no resolved
  column is inert, an all-null column yields no renderer, the frame handed to the
  renderer is the given frame with its dtype unchanged, and routing: a scheme'd element
  above the datashader threshold resolves the datashader renderer and the discrete
  datashader style, one below it stays on geopandas, and an explicit backend is honoured
  in both directions, beside that suite's existing backend-threshold pin.
- **The points factory and the datashader renderer are pinned for the lazy path's delta
  only.** Classification of a lazy points frame materializes the colour column once,
  pinned with a spy on compute; the classified column carries known categories; the
  same data and parameters classify identically regardless of partition count; the
  handler's frame is handed over untouched. The in-memory matrix is not restated.
- **The style options are owned by the shapes-styles suite**, the seam that owns style
  construction and the backend kwargs dump: `scheme`, the class count, the classifier
  keywords, and `scheme_labels` are declared on the shared spatial-object style base
  with their documented defaults, they reach the shapes and points styles alike, and
  `scheme` is absent from the kwargs the geopandas backend receives.
- **Label modes are pinned at the renderer seam**, where the geopandas legend is drawn:
  the two modes differ in legend text and agree exactly in per-geometry RGBA, with no
  label-mode matrix at the plot-level suite.
- **The plot-level suite gains only its delta.** One pin that a `scheme` passed in
  `shapes_kwargs` reaches the resolved style and yields the requested class count after
  a show, following that suite's existing column-reaches-the-style pins, and the
  existing pin that two successive `show()` calls draw the same classification, which
  gains a class-count assertion so it cannot pass on an unclassified column.
- Prior art is the class-grouped behavioural tests in the spatial plotting suites:
  the synthetic SpatialData fixtures and the modules' factory helpers, parametrization,
  `mocker` rather than `monkeypatch`, `caplog` on the `sidus` logger for logger-routed
  messages, Agg matplotlib backend, synchronous dask.
- Warnings are errors in pytest, so test data avoids the tied values that make
  mapclassify warn; every command runs through `uv run`. Validation is the narrowest
  pytest nodes covering the change plus `ruff check` and `ruff format --check` on
  changed files.

## Out of Scope

- The boundary colour agreement and datashader alpha unit contracts, which this effort
  relies on but does not implement or modify.
- Renderer lifecycle and points render cost behaviour: separate concerns on the same
  subpackage.
- A legend for the datashader backend, which draws none today; the label modes affect
  the geopandas legend only.
- Eager entry validation of backend kwargs, which remains unwanted. The only validation
  added here is the colour column's dtype at the factory's column validation.
- Classification anywhere outside spatial plotting: no classification is exposed on the
  handlers, the analysis subpackage, the series utilities, or the interactive holoviews
  plots.
- Sidus-side mirroring of the mapclassify registry: no curated scheme list, no name
  pre-validation, no per-classifier parameter enumeration.
- Migrating the plotting subpackage's other bare stdlib raises to the Sidus exception
  pattern.
- Automatic sampling or downsampling policies for large elements.
- Deterministic channel colour palettes.
- Tutorial, notebook, and documentation updates beyond the docstrings for the style
  options.

## Further Notes

- Declined alternatives: dropping `scheme` support; passing numeric data plus `scheme`
  straight through to geopandas; fitting at the renderer factory and carrying the
  fitted facts through resolution, which would read the column at resolution and copy
  a further resolved field per renderer; writing the classes to a separately named
  derived column, which would teach every downstream seam a second column name; and
  present-only categories on the classified column, which would drop empty classes from
  the colormap and the legend.
- Historical context from Ben: the original contract routed category codes passed as
  columns and coloured them categorically, data values and colours both categorical.
  The scheme-to-discrete coupling was a hack for one specific use case; it broke and was
  never fixed. This spec replaces it rather than restoring it.
- The classifier-keyword mapping is the local analogue of geopandas's
  `classification_kwds`, named to match this package's existing `*_kwds` convention.
- The four questions this spec first left open, legend labels, non-numeric error
  policy, dask cost, and the interception seam, were closed with Ben on 2026-08-25.
- Testing Decisions follow the guidance adopted on 2026-09-02: pin at the lowest seam
  that owns the behaviour, internal seams included, with higher entry points pinned only
  for their delta.
- The seam was re-chosen with Ben on 2026-09-29, after plotting column handling moved to
  discovering column facts at resolution, carrying them on the style, and applying them
  to a per-render frame. Classification now follows that idiom, with the fit and the
  apply together on the style, and the decisions above record the choices made: the
  sibling `resolve_values` method, the null check kept at the factory, all bin edges as
  categories with present edges driving colour resolution, `scheme_labels` as the option
  name, ticket `03` folded into `01`, and ticket `04` kept as the lazy-path delta.
