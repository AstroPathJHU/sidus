# 01: Classify a numeric column at renderer resolution

**What to build:** Colouring a numeric column with a `scheme` produces a classified
plot instead of crashing. Sidus classifies the resolved colour column itself, once,
during renderer resolution — before backend selection and before the discreteness
decision — using mapclassify's functional classify interface with the class count and
any classifier-specific keywords the user supplied. The per-observation class ids
become a derived ordered categorical column whose category order is bin order, so the
categorical codes *are* the class ids; categories are labelled with the classifier's
class ranges, matching what geopandas emits today. The colour column is swapped to the
derived column, after which nothing downstream is special-cased: categorical colormap
resolution, the discrete geopandas legend, and boundary colour coding all see an
ordinary categorical column.

Also in this slice:

- **The scheme-to-discrete coupling is deleted, not repaired.** The factory's
  discreteness check no longer treats the presence of a scheme as proof a column is
  discrete. A scheme'd column is discrete because the derived column is categorical,
  which the shared discreteness predicate already recognizes.
- **`scheme` is no longer forwarded to the geopandas backend**, which would otherwise
  classify an already-classified categorical column a second time.
- **A non-numeric colour column with a `scheme` raises a named plotting exception** at
  the classification step through the log-then-raise pattern, naming the column and the
  scheme, in place of the scipy `TypeError`. It is a new `SidusValueError` subclass in
  the plotting exceptions module, exported from the exceptions package and carrying its
  own message constant, following `AxesInputError`. Unknown scheme *names* are left to
  mapclassify, whose own error lists the valid classifiers.
- **`scheme` with an explicit `categorical=False` warns** through the `WARN` +
  warnings transport, naming the conflict, and classifies anyway.
- **`scheme` with no resolved colour column is a silent no-op**, preserving the rule
  that an explicit colour supersedes a column.
- **The derived column is per-render and non-mutating** — assigned onto the renderer's
  own frame, never the handler's frame or the SpatialData element — with a
  deterministic name derived from the source column using a sidus-private prefix in
  the plot constants.
- **Prefactor:** `scheme`, the class count, and the classifier-keyword mapping move
  from the geopandas geometry style up to the shared spatial-object style base that
  both the shapes and points styles inherit, declared and documented once, following
  the existing `*_kwds` passthrough convention. Sidus supplies no default class count;
  omitted parameters fall through to mapclassify's own defaults.

Scope of this slice is the in-memory path — scheme'd *shapes* rendering through
geopandas. The promotion above means the points style declares `scheme` before ticket
`04` makes it work on a lazy frame; that window is not a regression, because points
cannot be classified at all today, but ticket `01` is not "scheme works everywhere".

**Blocked by:** The `colour-fixes` effort (`../../colour-fixes/spec.md`) landing. This
effort is sequenced after it, and scheme'd boundary colour agreement then falls out of
that effort's "boundaries reuse the fill's coding" contract with no scheme-specific
boundary work here. Ticket `03` of that effort reworks the same renderer factory.

**Skills:** `sidus-dataflow-management`, `sidus-exception`, `sidus-documentation`

**Status:** done

- [x] A numeric column plotted with a scheme resolves a renderer and renders (today
      it crashes), producing the requested number of classes and a discrete legend —
      pinned at the shapes factory's renderer-resolution seam, through
      `resolve_renderer` → `render()`.
- [x] Classifier names are accepted in the forms mapclassify's registry normalizes
      (case and underscore variants behave identically), and classifier-specific
      keywords reach mapclassify.
- [x] Legend text shows each class's numeric range by default, read off the axes the
      render drew.
- [x] Classes are coloured in class order, lowest class first.
- [x] The discreteness check no longer references `scheme`, and `scheme` is absent from
      the kwargs the geopandas backend receives — the latter pinned at the style seam.
- [x] A scheme on a non-numeric column raises the new named plotting exception naming
      the column and the scheme, via log-then-raise; the exception is exported from the
      exceptions package and pinned by its own type.
- [x] `scheme` with `categorical=False` warns and still classifies; `scheme` alongside
      an explicit colour, or with no resolved column, is inert.
- [x] The handler's frame and the SpatialData element are unchanged after a renderer
      resolves and renders, and two successive `show()` calls draw the same
      classification — the first pinned at the factory seam, the second as the
      plot-level suite's own delta.
- [x] `scheme`, the class count, and the classifier keywords are documented,
      type-hinted options on the shared spatial-object style base.
- [x] Test coverage at the owning seams: the shapes-render suite carries the
      classification, legend, error, and warning matrix; the shapes-styles suite owns
      the promoted style options and the geopandas kwargs dump; the plot-level suite
      gains only its delta pins — a `scheme` in `shapes_kwargs` reaching the resolved
      style, and a stable re-show.
- [x] No edits outside the plotting subpackage beyond the plotting exceptions module
      and its package export; the shared discreteness predicate, the shared colour
      tools, and the element handlers are untouched.
- [x] Targeted pytest and ruff pass warnings-clean.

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
