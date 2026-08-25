# Probe current annotation behavior

Type: task
Status: open

## Question

Pin the actual current behavior of `AnnotatedHandler.get_table_annotation`
(`src/sidus/tools/handlers/_annotated.py`) as the compatibility baseline, via
fixture-backed probes (see the `fixture-backed-probe-runs` skill):

- Does the dask points path really run `.loc`-label assignment against a dask frame
  (supported? eager compute? error?), or does an earlier step materialize to pandas?
- Confirm the effective join semantics of assign-then-`dropna(subset=labels)`
  (inner-on-annotation), including duplicate-instance-key behavior (raise? silent
  duplication?).
- Record row-order and index expectations downstream plotting relies on.

The answer is a factual baseline; the handler conversion contract ticket depends on it.
