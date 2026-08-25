# Frame engine interface

Type: grilling
Status: open

## Question

What is the spatial frame engine's interface as a `QueryEngine` adapter
(`src/sidus/tools/query/backends/_base.py`) over GeoDataFrame and dask DataFrame?

- One engine over pandas-API-compatible frames, or separate geopandas/dask adapters?
  Is dask-geopandas in play?
- Protocol fit: `QueryEngine.axis` is `Literal["obs", "var"]` — frames have only rows.
  Loosen the protocol, or fix an axis meaning for frame relations?
- What its compiler produces (`CompiledExpr` closures like the AnnData backend, or a
  frame-native artifact), and which IR nodes it supports vs. refuses (`Agg`? ragged
  fields have no frame representation).
- The labeled-container contract it exposes to the coordinator: what `select_masks` /
  `select_data` results are keyed by (index vs. key column) so cross-engine joins can
  align them.
- Scope per charting: frame-column `Where` filtering plus its side of join execution;
  no bbox.
