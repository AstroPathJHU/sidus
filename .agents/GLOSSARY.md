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

**Spatial extent**:
The plot extent resolved as the union of element bounds when the user supplies none.
Resolved once and then carried: adding elements does not widen it, and changing it is
a deliberate spatial-context update (which invalidates renderers) or a context reset.
A user-supplied bbox is kept and takes precedence over the resolved union.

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

**Feature type**:
The primitive spatial kind (cells, spots, annotations, ...) a layer styles an element
as, read from the element's own key columns. A key an annotation relation contributes
through a join never changes it.
_Avoid_: shape type, anno type

### Query and relations

**Relation**:
A table-shaped query result — produced by structured Sidus IR (`Select`) or by an SQL
statement. What a Join relates.
_Avoid_: table (reserved for SpatialData/AnnData tables), dataframe

**Plan**:
The relational root of a query: a projection, an optional filter, grouping, and an
optional join. The only expression an engine's selection entry points accept; a
**bare node** is any expression that is not a plan, such as a lone predicate or
column, and is refused there rather than wrapped. Loose grammar becomes a plan at the
public query surface, never inside an engine.
_Avoid_: query (when the root object is meant), select expression

**Spatial relation**:
The relation backing a resolved spatial element (a shapes or points frame) on the
requested query axis.

**Annotation relation**:
The relation derived from a SpatialData annotation table that decorates a spatial
relation's instances: the table's rows for the spatial relation's sample and, when the
table declares the spatial relation as a region, for that region alone.

**Annotated frame**:
A spatial relation's selection carrying the labels its annotation relation contributes,
aligned on the binding; what the shapes and points handlers return and what a layer
draws from.
_Avoid_: annotated table, table annotation

**Grouped relation**:
The relation a grouped plan returns: one row per group, the grouping keys leading as
columns and the reduced values after. A reduced spanning or wide read contributes a
**block** of columns named for its features or store columns, one block per grouped
relation. Its grain is the key, so it is neither an annotated frame nor a spatial
relation, and it carries no geometry or position. Across a join it forms at instance
grain over flat columns of either side. Several elements' or tables' grouped relations
concatenate into one, led by a column naming the element or table.
_Avoid_: aggregated table, grouped dataframe, pseudobulk (when the relation is meant)

**Grouping key**:
A column a grouped plan groups on. It is one value per row of the plan's axis (a
metadata column, a pinned feature, or a ragged field at record grain), never a block,
a whole layer, or a column of the opposite axis, and never floating-point. A key may
carry an alias, which names its column in the grouped relation; a key projected under
an alias carries that alias in the grouping.
_Avoid_: group column, by column

**Group step**:
The engine-owned operation that forms a grouped plan's groups from its key reads after the
restriction and the filter, nests each operand read by group so the reducer the ungrouped
path uses reduces it (a sparse block, never densified, reduces from its stored triplets
instead), and returns the grouped relation. It is the last step of the select node's
lowering, so the engines agree on the plan's unwrapping, identities, and order by sharing
them and differ only in the reduction routes.
_Avoid_: aggregation layer, grouped return kind

**Record grain**:
The per-record granularity inside a ragged field, finer than the instance grain. A
plan groups at record grain when a bare ragged field is a key or is reduced once
(the reduction pools every record of the group); a query-axis column keyed or reduced
beside it is broadcast to that grain by repeating each row's value over its records. A
ragged field already reduced to a per-row value takes part at instance grain.
_Avoid_: list grain, nested grain

**Instance grain**:
The per-instance granularity intrinsic to an annotation relation, named by its
`instance_key`. Never "the right side of a particular join": a row-preserving
expression keeps its source grain; an aggregation may change it and must expose the
new output key.

**Join**:
The relationship between two relation results: relations, alignment keys, and policy.
Owns no SpatialData metadata (no table identity, region, or instance key).

**Implicit join**:
Shorthand synthesized by the resolver when the relationship is uniquely determined
from resolved information. Converges on the same resolved Join as an explicit one.

**Elements spine**:
The resolution path that turns loose selectors into resolved elements, spatial and
table alike, and carries each element's bound query. A query attaches to its spatial
relation here, so a Join never names an element.
_Avoid_: element pipeline

**Annotation match**:
The resolver's ranked estimate that a table annotates a spatial element, from region
membership and shared key names. It picks the table and proposes a binding; it does
not guarantee the rows align.
_Avoid_: key matching, flexible matching, key correspondence

**Binding**:
The `left_on`/`right_on` pair a Join aligns on. Proposed by an annotation match or
supplied explicitly, and verified at execution. Each side's key is a field of that
side's relation. Distinct from instance grain.
_Avoid_: join key (when the grain is meant), key mapping

**Restriction**:
A cut applied to the relation a plan runs on before its filter, projection, and grouping
read it, so every form reads the cut relation. Two sources: a filter conjunct whose mask
aligns to the axis opposite the plan's, which vanishes from the plan; and the sample and
region the element resolved to, which stand down when the plan already filters that
column. On a spatial relation the element is already one sample and one region, and a
joined plan's sample and region cut the annotation relation before the join. A
restriction never adds an implicit grouping key: a merged table grouped without the
sample keyed or restricted pools its samples.
_Avoid_: other-axis filter, pre-filter, scope, subset (when the conjunct is meant)

**Filter**:
The plan's row predicate, evaluated on the restricted relation before any grouping. A
reduction inside it ranges over that whole relation and broadcasts per row, so a filter
never cuts groups.
_Avoid_: having, group filter, where (when the clause rather than the node is meant)

**Grain rule**:
The requirement that an annotation relation carry at most one row per binding after
the sample and region restrictions, so that annotating a spatial relation never
multiplies its rows. A
violation is an error, never a silent reduction; a semi-join is exempt because it
attaches no labels.
_Avoid_: uniqueness check, many-to-one validation

**Coordinator**:
The single entry above the query engines for executing any resolved plan over a
spatial frame. A joined plan it splits into per-engine sub-plans and recombines by
asking the frame engine to merge; a join-free plan runs on the frame engine alone. A
joined grouped plan groups the annotated frame after the merge, so the group step sees
one relation. Engines only ever see join-free sub-plans.
_Avoid_: orchestrator, executor

**Spatial frame engine**:
The query engine adapter over spatial frames (GeoDataFrame, dask DataFrame).
_Avoid_: dataframe backend, frame engine

**Missing**:
A value a relation does not carry at a position: a nullable `NA`, a float `NaN`, a
category with no code, a ragged `None`, or an entry an earlier subset masked. A predicate
never matches it, `not` of missing is missing, and as a grouping key it names no group.
_Avoid_: null, NaN (when the general case is meant), hidden (except for a masked read)

### Rasters

**Label image**:
An integer raster element whose pixel values are instance ids, one id per segmented
object. Segmentation mask is acceptable in prose.
_Avoid_: labels raster, label map, label layer

**Unlabeled**:
The pixels of a label image holding id `0`, which belong to no instance. Not the
background: that word names an image's signal floor, dark in fluorescence and bright in
brightfield, and means something else.
_Avoid_: background (for a label image), null label, label zero

### Loading

**XOA output**:
The folder of files Xenium Onboard Analysis (or a xeniumranger rerun) writes for one
sample, identified by its `experiment.xenium` manifest. "Dataset" is acceptable for
the same thing in prose.
_Avoid_: bundle, outs folder, output folder

**XOA version**:
The version of the analysis software that produced an XOA output, read from its
manifest with a xeniumranger rerun's version taking precedence over the original
run's. The loader's supported range is stated in these terms.
_Avoid_: xenium version, format version, bundle version

**Element label**:
The name an element or table carries inside a `SpatialData`: `sampleid_<id>_<label>`,
where `<label>` is the shared sidus vocabulary for what the element holds (`image`,
`cells_boundaries`, `cells_labels`, `nucleus_boundaries`, `nucleus_labels`,
`transcripts`, or a datatype such as `rna` for a table). Lookups match on the label
suffix, so one label addresses the same kind of element across modalities.
_Avoid_: element name, element id (for the full key), key

**Default label**:
The label a typed selection looks up when the caller names no element: `image` for
images and `labels` for label images. It is matched as a suffix, so every element of
the sample carrying it qualifies, and a sample holding several label images yields
them all. Shapes, points, and tables have none and yield every element of the sample.
_Avoid_: default name, default element, fallback label

**Annotation target**:
The element whose instances a table's rows describe, named by the table's region. A
table with no annotation target is *unannotated*: it carries no region and no instance
key, and its rows are addressed by their own columns only.
_Avoid_: target element, region element, annotated element

**Raster store**:
A sidus-written zarr holding a sample's raster pyramids (the focus image and label
images), read in place of the XOA rasters on later loads. The caller owns it: sidus
writes what is missing, trusts what is present, and never evicts it.
_Avoid_: cache, backing, image backing, backing store

**Unassigned transcript**:
A transcript whose `cell_id` is the `UNASSIGNED` marker: segmentation placed it in no
cell. It stays in the transcripts element and matches no table row.
_Avoid_: orphan transcript, extracellular transcript (a biological claim the marker
does not make)

**Sample tree**:
The on-disk per-sample directory a paths class resolves: `<sampleid>/spatial_rna/`
holding the modality's output (for xenium, the XOA output). The test builders write
one and the paths class reads one.
_Avoid_: sample folder, sample directory

**Cells table files**:
The XOA files the cells table is built from: the feature matrix (`cell_feature_matrix.h5`),
the cell summary (`cells.parquet`), and the cell segmentation (`cells.zarr.zip`). Any
subset builds a table; each file contributes its own columns, and the absence of one
found by default search is never a refusal.
_Avoid_: companion file, sidecar, auxiliary file, table inputs
