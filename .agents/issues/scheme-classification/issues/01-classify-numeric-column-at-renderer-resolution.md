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
- **A non-numeric colour column with a `scheme` raises a sidus error** at the
  classification step through the log-then-raise pattern, naming the column and the
  scheme, in place of the scipy `TypeError`. Unknown scheme *names* are left to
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

**Status:** ready-for-agent

- [ ] A numeric column plotted with a scheme renders through the real `SpatialPlot` →
      `show()` seam (today it crashes), producing the requested number of classes and
      a discrete legend.
- [ ] Classifier names are accepted in the forms mapclassify's registry normalizes
      (case and underscore variants behave identically), and classifier-specific
      keywords reach mapclassify.
- [ ] Legend text shows each class's numeric range by default.
- [ ] Classes are coloured in class order, lowest class first.
- [ ] The discreteness check no longer references `scheme`, and `scheme` is not passed
      to geopandas.
- [ ] A scheme on a non-numeric column raises the sidus error naming the column and
      the scheme, via log-then-raise.
- [ ] `scheme` with `categorical=False` warns and still classifies; `scheme` alongside
      an explicit colour is inert.
- [ ] Two successive `show()` calls draw the same classification, and the source
      element and the handler's frame are unchanged afterwards.
- [ ] `scheme`, the class count, and the classifier keywords are documented,
      type-hinted options on the shared spatial-object style base.
- [ ] No edits outside the plotting subpackage; the shared discreteness predicate, the
      shared colour tools, and the element handlers are untouched.
- [ ] Targeted pytest and ruff pass warnings-clean.
