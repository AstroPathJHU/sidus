# Scheme classification

Status: ready-for-agent

Redesign `scheme` for spatial shape and point colouring as a sidus-native
classification step. The decision, live-probe evidence, and history are recorded in the
2026-08-25 plotting review triage's resolved grilling ticket — read it before
implementing:

- [`scheme` and discrete-column coupling](../plotting-review-triage/issues/06-scheme-discrete-coupling.md)

Broken into four tickets under `issues/`: `01` classifies a numeric column at
renderer resolution (the tracer bullet, and the only one with a blocking edge — it
waits on the colour-fixes effort), then `02` legend label modes, `03` datashader
routing, and `04` points classification each depend on `01` alone.

Vocabulary (renderer, resolved state, selection, plot schema) is defined in
`.agents/CONTEXT.md`. Constraints carried from the triage map: root causes only, no
downstream guards; changes stay inside the plotting subpackage; every verification
command goes through `uv run`; warnings are errors in pytest.

## Problem Statement

`scheme` is the geopandas-standard way to colour a numeric column by classifying it
into k classes — quantiles, natural breaks, equal intervals — and it is fundamental to
active analysis work. In sidus it is broken, and broken in a way that is hard to
diagnose:

1. A numeric column plotted with a `scheme` crashes. The renderer factory treats the
   presence of `scheme` as proof the column is discrete, so the column is stringified
   before geopandas sees it, and the classifier then dies deep inside scipy on a
   `TypeError` about multiplying a sequence by a float. Nothing in that message names
   the column, the scheme, or sidus.

2. `scheme` silently disables the datashader backend. Backend auto-selection refuses
   to pick datashader whenever a scheme is set, so a scheme'd element above the
   datashader threshold falls back to geopandas rendering — the one path that cannot
   carry it at scale — and the same request that works on 5,000 geometries becomes
   unusable on millions.

3. `scheme` is declared only on the geopandas geometry style, so it is invisible as a
   documented, type-hinted option on the points path even though the factory that
   reads it is shared. Users cannot classify a points element at all.

The result is that a standard, documented colouring option either crashes with an
unreadable error or quietly downgrades the backend, and the classification feature the
analysis work depends on is unavailable.

## Solution

`scheme` keeps its geopandas meaning — a mapclassify classification of a numeric
column into k classes — but sidus executes it, once, before backend dispatch. The
resolved colour column is classified, the per-observation class ids are materialized as
a derived ordered categorical column, and the colour column is swapped to it.

From there the pipeline needs no special cases: the derived column is an ordinary
discrete column, so categorical colormap resolution, the discrete geopandas legend,
boundary colour coding, and the discrete datashader style all apply unchanged. Because
classification happens upstream of backend routing, a scheme'd plot routes over
dask/datashader exactly like any other discrete column, and works on points elements as
well as shapes.

Legend labelling is a user choice, because both readings are wanted at different times:
the classified column can present as its numeric ranges (the geopandas-parity default,
labels derived from the classifier's bin boundaries) or as bare class ids. The choice
changes only the text in the legend — never the colour any observation receives.

A `scheme` on a non-numeric column raises a clear sidus error naming the column and the
scheme, instead of the scipy `TypeError`.

## User Stories

1. As a spatial-omics analyst, I want to colour a numeric column with
   `scheme="quantiles"` and get a classified plot, so that the standard geopandas
   colouring option works in sidus instead of crashing.
2. As a spatial-omics analyst, I want every classifier in the mapclassify registry
   available by name — quantiles, equal interval, natural breaks, Fisher-Jenks,
   box plot, standard-mean, percentiles, and the sampled variants — so that I am not
   restricted to a sidus-curated subset.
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
9. As a spatial-omics analyst, I want classes coloured in class order — lowest class to
   highest — so that a classification reads as ordered rather than as an arbitrary
   categorical shuffle.
10. As a spatial-omics analyst, I want a scheme'd shapes element above the datashader
    threshold to render with datashader, so that classification is usable at the scale
    my data actually has.
11. As a spatial-omics analyst, I want to classify a points element, so that the same
    colouring option is available for points as for shapes.
12. As a spatial-omics analyst, I want scheme'd polygon outlines to take the same
    colour as their own fill, so that a classified plot follows the same boundary
    contract as every other discrete column.
13. As a spatial-omics analyst, I want an explicit `backend="geopandas"` or
    `backend="datashader"` to be honoured for a scheme'd element, so that classification
    never overrides a backend I chose.
14. As a spatial-omics analyst, I want `scheme` on a non-numeric column to raise a
    clear sidus error naming the column and the scheme, so that I can fix my input
    instead of decoding a scipy traceback.
15. As a spatial-omics analyst, I want an unknown scheme name to fail with
    mapclassify's own message listing the valid classifiers, so that the error tells me
    what I can use.
16. As a spatial-omics analyst, I want a `scheme` set alongside an explicit `color` to
    be inert, so that the existing rule that colour supersedes column is not changed by
    classification.
17. As a spatial-omics analyst, I want to be told when I combine `scheme` with an
    explicit `categorical=False`, so that a contradictory request surfaces rather than
    resolving silently.
18. As a spatial-omics analyst, I want classification on a points element to cost one
    materialization of the colour column, so that classifying a large points element
    does not multiply my compute.
19. As a spatial-omics analyst, I want the class boundaries to depend only on my data
    and my parameters, so that the same request classifies the same way regardless of
    how many points the element has or which backend renders it.
20. As a spatial-omics analyst, I want the derived class column to exist only for the
    plot, so that plotting never mutates my SpatialData element or the frame the
    handler returned.
21. As a spatial-omics analyst, I want repeated `show()` calls on a scheme'd plot to
    draw the same classification, so that re-showing a plot stays stable in the way the
    renderer lifecycle work established.
22. As a sidus user, I want `scheme` and its parameters to be documented, type-hinted
    style options on both the shapes and points styles, so that they are discoverable
    the way every other style option is.
23. As a sidus maintainer, I want the scheme-to-discrete coupling in the renderer
    factory's discreteness check deleted rather than repaired, so that the defect is
    fixed at its root and there is one place classification happens.
24. As a sidus maintainer, I want the classification step to live on the factory base
    both the shapes and points factories inherit, so that the contract exists once
    instead of being duplicated per element type.
25. As a sidus maintainer, I want the derived column to be a categorical with known
    categories, so that the discrete datashader path aggregates it without an
    additional pass to discover its categories.
26. As a sidus maintainer, I want `scheme` to stop being forwarded to geopandas, so
    that an already-classified column is not classified a second time by the backend.
27. As a sidus maintainer, I want the new error raised as a named plotting exception
    through the Sidus log-then-raise pattern, so that failures match the package's
    exception style, stay catchable alongside the other plotting input errors, and are
    traceable in logs.
28. As a sidus maintainer, I want pinning tests for the classification contract, the
    backend routing change, and the label modes at the seams that own those
    behaviours, so that none of them can regress silently.
29. As an AFK implementation agent, I want every open question in this spec closed
    before I start, so that I am not inventing public behaviour mid-implementation.

## Implementation Decisions

- **Classification is intercepted once, on the shared renderer-factory base.** The
  factory base that both the shapes and points renderer factories inherit gains a
  classification step, run during renderer resolution after the colour column is
  resolved and before backend selection and the discreteness decision. There is no new
  public API: `scheme` remains a style option. This is the single seam; neither factory
  gets its own copy, and no classification helper is added to the shared tools
  subpackage for a plotting-only concern.

- **Classification is executed with mapclassify's functional interface.**
  `mapclassify.classify(values, scheme, ...)` returns a fitted classifier exposing the
  per-observation class id array, the class count, and the class boundaries. mapclassify
  is already a declared dependency (>= 2.11.0, probe-verified); no dependency change is
  needed. Valid scheme names come from mapclassify's own classifier registry, which
  normalizes case and underscores.

- **The derived column is an ordered categorical whose codes are the class ids.**
  Category order is bin order, lowest class first, so the categorical codes equal the
  class ids. This is what makes the colour assignment independent of the label text,
  keeps classes coloured in order, and gives the frame a categorical with known
  categories.

- **Legend labelling is a style option with two modes, defaulting to ranges.** Range
  mode builds each category's label from the classifier's class boundaries, matching
  what geopandas emits today; class mode labels categories by bare class id. The mode
  selects the category *labels* only — category order, codes, and therefore every
  rendered colour are identical in both modes.

- **The colour column is swapped to the derived column, and nothing downstream is
  special-cased.** Categorical colormap resolution, the discrete geopandas legend,
  boundary colour coding, and the discrete datashader style all see an ordinary
  categorical column.

- **`scheme` is promoted to the shared spatial-object style base**, alongside the class
  count, the label mode, and a classifier-keyword mapping for classifier-specific
  parameters (following the existing `*_kwds` passthrough convention used for legend
  keywords). It is declared and documented once, so it applies to both shapes and points
  styles rather than only to the geopandas geometry style. Sidus supplies no default
  class count — omitted parameters fall through to mapclassify's own defaults.

- **`scheme` is no longer forwarded to the geopandas backend.** Sidus has already
  classified the column; passing the scheme on would ask geopandas to classify a
  categorical column a second time.

- **The scheme-to-discrete coupling in the factory's discreteness check is deleted, not
  repaired.** A scheme'd column is discrete because the derived column is categorical,
  which the existing shared discreteness predicate already recognizes. An explicit
  `categorical=False` combined with a `scheme` is contradictory: the classification
  wins and sidus warns through the `WARN` + warnings transport, naming the conflict.

- **The backend gate that blocked datashader whenever a scheme was set is removed.**
  Auto-selection considers only the geometry count, so a scheme'd element routes to
  datashader on the same terms as any other column, and an explicitly requested backend
  is always honoured.

- **A non-numeric colour column with a `scheme` raises a named plotting exception at
  the classification step**, through the log-then-raise pattern, naming the column and
  the scheme. It is a new `SidusValueError` subclass added to the plotting exceptions
  module and exported from the exceptions package, following `AxesInputError` — the
  closest prior art, since both report a bad user input reaching a plot — with the
  message constant on the exception class rather than on the factory. This is the same
  idiom the `colour-fixes` effort adopted for its alpha-domain error, so the plotting
  input errors stay discoverable in one place. This does not reopen the triage's
  no-entry-validation decision: that decision governs kwargs sidus passes through to a
  backend, and sidus now owns the classify call itself. Unknown scheme *names* are left
  to mapclassify, whose error already lists the valid classifiers.

- **A `scheme` with no resolved colour column is a silent no-op**, preserving the
  existing rule that an explicit colour supersedes a column.

- **Classification costs one materialization on the points path.** The classifier is fit
  on the materialized colour column once. The per-observation class assignment is then
  applied through the frame's own idiom — directly for an in-memory frame, and
  partition-wise against the fitted class boundaries for a lazy frame — so the derived
  column is built without a second pass and carries known categories. Sidus never swaps
  in a sampled classifier on the user's behalf: mapclassify's sampled schemes remain
  available by name, and class boundaries stay a function of the data and parameters
  only, never of element size or backend choice.

- **The derived column is per-render and non-mutating.** It is written onto the
  renderer's own frame via a non-mutating assignment, never onto the handler's frame or
  the SpatialData element, keeping the copy-on-write purity the renderer lifecycle work
  established and leaving repeated `show()` stable. Its name is deterministic, derived
  from the source column with a sidus-private prefix defined in the plot constants.

- **Sequencing.** This effort lands after `../colour-fixes/spec.md`. Boundary colour
  agreement for scheme'd elements then follows from that spec's "boundaries reuse the
  fill's coding" contract, with no scheme-specific boundary work in this effort.

- **Scope fence.** Changes stay inside the plotting subpackage, with one carve-out:
  the plotting exceptions module and its package export, for the named error above.
  The shared discreteness predicate, the shared colour tools, and the element handlers
  are not edited. Root causes only — no downstream guards or compensating checks at
  consuming sites.

## Testing Decisions

- A good test asserts **external behaviour at the lowest seam that owns it**, internal
  seams included (current `/tdd` guidance): the classification a resolved renderer
  carries, the colours and legend text a render draws, the style state produced from
  user kwargs, and the exceptions and warnings raised — never the internals of the
  classify call or the label construction. Exhaustive behaviour matrices live at the
  owning layer; higher entry points are pinned only for the delta they add.
- **Classification is owned by the factories' renderer-resolution seam** — the
  interface over the shared factory base where the step runs — so the shapes-render
  suite (`tests/plotting/_spatial/test__shapes_render.py`) carries the matrix, driven
  through `ShapesRendererFactory.resolve_renderer` → `render()` with the synthetic
  SpatialData fixtures: a numeric column with a scheme resolves a renderer and renders
  (today it crashes), the resolved renderer's frame carries an ordered categorical with
  the requested class count, classes draw in class order, and mapclassify's name
  normalization and classifier keywords take effect.
- **The two factories share the step, so each is pinned for its own delta.** The shapes
  factory carries the in-memory matrix; the points factory is pinned only for what the
  lazy path adds — one materialization of the colour column, known categories on the
  derived column, and class boundaries that do not vary with element size or backend.
- **Legend text and drawn colour are both observable at the renderer's render**, since
  the geopandas legend is drawn from the resolved style's kwargs during the render, so
  the label-mode pins sit in the shapes-render suite beside the classification matrix:
  the two modes differ in legend text and agree exactly in per-geometry RGBA. Prior art
  for reading drawn colours off the axes is that suite's boundary-colour helper.
- **The style options are owned by the shapes-styles suite**
  (`tests/plotting/_spatial/test__shapes_styles.py`), the seam that owns style
  construction and the backend kwargs dump: `scheme`, the class count, the classifier
  keywords, and the label mode are declared on the shared spatial-object style base
  with their documented defaults, they reach the shapes and points styles alike, and
  `scheme` is absent from the kwargs the geopandas backend receives.
- **Routing pins sit at the shapes-factory seam**, alongside that suite's existing
  backend-threshold pin: a scheme'd element above the datashader threshold resolves the
  datashader renderer and the discrete datashader style, one below it stays on
  geopandas, and an explicit backend is honoured in both directions.
- **Error and warning pins sit where the classification runs** — the same factory seam:
  a non-numeric column with a scheme raises the named plotting exception, asserted by
  its own type rather than by base class or message match, `scheme` with
  `categorical=False` warns through the logger and still classifies, and a `scheme`
  alongside an explicit colour or with no resolved column is inert.
- **Non-mutation is pinned at the factory seam, re-show stability at the plot seam.**
  The factory pins that the handler's frame and the SpatialData element are unchanged
  after a renderer resolves and renders; the plot-level suite
  (`tests/plotting/test_spatial_plots.py`) adds one pin that two successive `show()`
  calls draw the same classification, which is that entry point's own delta.
- **The plot-level suite gains nothing else.** One pin that a `scheme` passed in
  `shapes_kwargs` reaches the resolved style covers the entry point's delta, following
  that suite's existing column-reaches-the-style pins; the classification, legend, and
  routing matrices are not duplicated there.
- Prior art is the class-grouped behavioural tests in the `_spatial` suites:
  `mock_sdata`-family fixtures and the modules' factory helpers, parametrization,
  `mocker` rather than `monkeypatch`, `caplog` on the `sidus` logger for logger-routed
  messages, Agg matplotlib backend, synchronous dask. Pass counts follow the
  `mocker.spy` pattern the renderer suite's canvas-facts tests already use.
- Warnings are errors in pytest; every command runs through `uv run`. Validation is the
  narrowest pytest nodes covering the change plus `ruff check` and
  `ruff format --check` on changed files.

## Out of Scope

- The colour-fixes effort's two contracts (boundary colour agreement, datashader alpha
  units) — specced at `../colour-fixes/spec.md`. This effort depends on the boundary
  contract landing but does not implement or modify it.
- The renderer lifecycle fixes (their own effort, since completed and its ticket
  directory removed) and the points render cost tickets (`../points-render-cost/`)
  — separate efforts on the same subpackage.
- Eager entry validation of backend kwargs, closed as unwanted in the triage. The only
  validation added here is the colour column's dtype at the classification step sidus
  itself executes.
- Classification anywhere outside spatial plotting: no classification is exposed on the
  handlers, the analysis subpackage, or the interactive holoviews plots.
- Sidus-side mirroring of the mapclassify registry — no curated scheme list, no name
  pre-validation, no per-classifier parameter enumeration.
- Migrating the plotting subpackage's other bare stdlib raises to the Sidus exception
  pattern (closed out of scope in the triage). The exceptions carve-out above covers
  only the classification error this effort introduces.
- Automatic sampling or downsampling policies for large elements.
- Deterministic channel colour palettes, closed out of the triage's scope.
- Tutorial, notebook, and documentation updates beyond the docstrings for the new and
  moved style options.

## Further Notes

- A `scheme` kwarg on a continuous points column now costs more than it did
  (noticed while implementing `colour-fixes` ticket 03, 2026-09-02). `scheme`
  settles discreteness to `True` without reading the data, so the points factory
  retypes the column onto a known `CategoricalDtype` — for a continuous column
  that is a category per distinct value, embedded in the graph and shipped per
  task, where before only a sorted list of the same values reached the colormap
  validator. The coupling this spec removes is what makes a continuous column
  take that path at all, so the amplification goes away with it; no interim
  patch is wanted on the old seam.
- The full decision trail, including the declined alternatives (dropping `scheme`
  support, and passing numeric data plus `scheme` straight through to geopandas), lives
  in the triage map at `../plotting-review-triage/map.md` and its resolved ticket 06.
- Historical context from Ben: the original contract routed category codes passed as
  columns and coloured them categorically — data values and colours both categorical.
  The scheme-to-discrete coupling was a hack for one specific use case; it broke and was
  never fixed. This spec replaces it rather than restoring it.
- Interim behaviour stayed as-is, known broken, while this spec was pending; there are
  no stopgap patches on the old seam to unwind.
- The classifier-keyword mapping is the local analogue of geopandas's
  `classification_kwds`, named to match this package's existing `*_kwds` convention.
- The four questions this spec previously left open — legend labels, non-numeric error
  policy, dask cost, and the interception seam — were closed with Ben on 2026-08-25 and
  are recorded above as decisions.
- The Testing Decisions were rewritten on 2026-09-02, after the project's testing
  guidance moved from "pin at the highest existing seam" to "pin at the lowest seam
  that **owns** the behaviour, internal seams included, with higher entry points pinned
  only for their delta". Nothing had been implemented, so the section was rewritten in
  place rather than amended; the behaviours pinned are unchanged, only where they are
  pinned. The `colour-fixes` effort records the same move as an amendment because a
  ticket there had already landed and its pins had to be physically relocated.
