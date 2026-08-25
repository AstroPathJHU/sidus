# Sidus

Core, modality-agnostic spatial analysis on `SpatialData`, built to scale past 100M
cells. This glossary records the project's canonical vocabulary; terms scoped to a
subsystem are grouped under it.

## Language

### Spatial plotting

**Renderer**:
A cached, per-element drawing artifact derived from a plot's resolved state. Specific
to plotting; renderers persist until the state they derive from is invalidated.
_Avoid_: artist, plotter

**Resolved state**:
The element handler and spatial context a plot resolves its requests into; the source
renderers derive from.

**Plot schema**:
The declared set of elements and styles a plot will draw, inspectable via repr before
anything is rendered.
_Avoid_: plot spec

**Viewport**:
The extent a plot draws into — figure size, resolution, and bounding box. Renderers
that capture the viewport are stale when it changes.
_Avoid_: view

**Auto bbox**:
The plot bounding box computed as the union of resolved element bounds when the user
supplies none. It only ever widens as elements are added; a user-supplied bbox never
changes after construction.
_Avoid_: computed bbox, global bounds

**Canvas**:
The raster grid one points element is datashaded onto. Its extent comes from the
element's own bounds and its pixel dimensions from that element's point density; it
is per-element, deliberately not the viewport (ADR 0006).

**Selection**:
The rows of one element that survive a plot's filters (`where`, bbox); what a layer
actually draws. Distinct from the element itself: a selection can be empty while its
element is not, and emptiness is a property of the whole selection, never of a piece
of it.
_Avoid_: filtered element, subset
