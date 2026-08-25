# Sidus

Core spatial-omics analysis on `SpatialData`, scaling past 100M cells. This glossary
records the canonical vocabulary; see `.agents/docs/adr/` for decisions.

## Language

### Query and relations

**Relation**:
A table-shaped query result — produced by structured Sidus IR (`Select`) or by an SQL
statement. What a Join relates.
_Avoid_: table (reserved for SpatialData/AnnData tables), dataframe

**Spatial relation**:
The relation backing a resolved spatial element (a shapes or points frame) on the
requested query axis.

**Annotation relation**:
The relation derived from a SpatialData annotation table that decorates a spatial
relation's instances.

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

**Coordinator**:
The module above the query engines that consumes a resolved Join and combines labeled
per-engine results. Engines only ever see join-free sub-plans.

**Frame engine**:
The query engine adapter over spatial frames (GeoDataFrame, dask DataFrame).
_Avoid_: spatial engine, dataframe backend
