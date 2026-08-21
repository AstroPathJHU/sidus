# Stage 6 — optional `mask=` API cleanup (compatibility-gated)

Part of the annotated-query-join plan; read `annotated-query-join.md` §0 Orientation and
§1 Decisions first (risks: §12; append the hand-off note to §13 there). Needs: Stage 5.

This stage is **not required** for the annotation-join feature. Before changing the surface, search internal
callers and apply Sidus' compatibility/release policy to decide whether `mask=` can be removed immediately or
should first be deprecated. Do not rely on this stage to create line-count headroom needed by Stages 1–5.

If removal is approved: remove `mask=` from `QueryEngine.select_data` (`_base.py:59-62`),
`AnnDataEngine.select_data` (`_anndata.py:918-957`, incl. the hold-over comment),
`SpatialFrameEngine.select_data`, `Query.data_from_query` (`_query.py:409-445`), and
`TablesHandler.get_data` (`_tables.py:245-289`); delete/update
`test__query.py::test_a_supplied_mask_narrows_the_selection` (`:247-251`) and
`test__anndata.py::test_a_mask_narrows_a_whole_layer_read_along_the_join_axis` (`:789-800`); re-check
`test__base.py` parity and all external/public documentation. If compatibility requires deprecation, keep the
parameter and warning in this stage instead of deleting it.

Verify: full query/handler suite plus the Stage 5 repository-wide checks appropriate to the changed files.

Hand-off: either `mask=` remains as a documented compatibility surface, is deprecated, or is removed by an
explicit API decision; no join feature behavior depends on this outcome.
