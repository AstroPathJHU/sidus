# Points render cost

Implement the accepted restructuring from the plotting-review triage's per-show dask
cost decision. The rulings, probe evidence, and out-of-scope boundaries are recorded
in the resolved ticket — read it before starting either implementation ticket:

- [Per-show dask cost](../plotting-review-triage/issues/07-per-show-dask-cost.md)

Canvas semantics are fixed by ADR 0006
(`.agents/docs/adr/0006-datashader-canvas-derives-from-element.md`): extent from the
element's own bounds, pixel dimensions from its point density. This effort changes
*when* facts are computed, never what they mean. Vocabulary (renderer, resolved
state, viewport, auto bbox, canvas, plot schema) is in `.agents/CONTEXT.md`.

Constraints carried from the triage: changes stay inside `src/sidus/plotting/`
(`spatial_plots.py`, `_spatial/`) — no edits to `tools/handlers/`,
`utils/_utils.py`, or `tools/_colors.py`; renderer caches deliberately survive plain
re-show; root causes only, no downstream guards; every verification command goes
through `uv run`; warnings are errors in pytest.
