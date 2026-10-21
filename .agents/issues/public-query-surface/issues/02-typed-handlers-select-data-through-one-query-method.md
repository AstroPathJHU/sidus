# Typed handlers select data through one `query(element_id=None)` method

Type: build
Status: done
Blocked by: 01
Skills: sidus-dataflow-management, sidus-documentation, sidus-pytest-conventions, sidus-uv-commands

## What to build

A developer holding any typed handler asks `handler.query()` and receives a dict keyed by
element id holding the selected, filtered result for every element the handler was
resolved to; asking `handler.query(element_id)` returns that one element's result alone.
The shapes handler, the points handler, the tables handler, and the image handler (which
also serves labels) all answer the same way, so a caller learns one method instead of
six. Each kind's result is what its getter produces today: the annotated frame for a
shapes element, the lazy annotated frame for a points element, the projected values for
a table on the requested axis, and the transformed raster for an image or label element.
The getters `get_shape`, `get_shapes`, `get_points_table`, `get_points_tables`,
`get_data`, and `get_image` are removed, not aliased.

The tables handler's `masks_from_query` folds into the same method as `as_mask=True`:
the call then returns the boolean mask the filter produces on the requested axis
(`None` when there is no filter) instead of the projected values, and keyword extras
fold into the added predicate as they do for `masks_from_query` today. Without
`as_mask`, a filter with no projection keeps today's behavior and returns the primary
matrix restricted by the filter. `masks_from_query` is removed.

Only the names, the no-id shape, and the mask flag change. Shapes and points keep their
current dict order, smallest frame first. The tables method keeps its `sampleid`
argument, still accepts a bare `AnnData` in place of the element id, and keeps `column`,
`axis`, and the query keywords; with no id and a `sampleid` the dict holds that sample's
tables. The image method keeps `channels`, `scale`, `coordinate_system`, `bbox`, and the
transform keywords. The annotated-frame method on the shapes and points base becomes
private: the shapes and points `query` methods are its only callers, and nothing outside
the typed handlers reaches it.

Two call sites rely on the no-id form resolving to a single element today, the image
and table reads in the SpaGCN clustering method; they pass the element id. The remaining
callers, the spatial tools module, the cluster metrics, and the spatial plot layers for
shapes, points, and images, move to the new name. The selecting-data notebook is left
on the old names and is rewritten by ticket 06.

This is the prefactor that lets `ElementHandler.query` (ticket 04) loop over the typed
handlers' `query(element_id)` instead of dispatching to six differently shaped getters.

## Acceptance criteria

- [ ] `ShapesHandler`, `PointsHandler`, `TablesHandler`, and `ImageHandler` each expose
      `query` whose first parameter is `element_id` defaulting to `None`, with a
      Google-style docstring describing the dict and the single-element return shapes.
- [ ] Without `element_id`, each returns a dict with one entry per element the handler
      was resolved to, keyed by element id; shapes and points keep the smallest-first
      order; the tables dict is narrowed by `sampleid` when one is given.
- [ ] With `element_id`, each returns that element's result alone, equal to what the
      removed getter returned for the same inputs; an id outside the resolved elements
      raises through the existing element lookup.
- [ ] `TablesHandler.query` accepts a bare `AnnData` as the first argument and keeps
      `sampleid`, `column`, `axis`, and the query keywords; `ImageHandler.query` keeps
      `channels`, `scale`, `coordinate_system`, `bbox`, and the transform keywords.
- [ ] `TablesHandler.query` takes keyword-only `as_mask=False`; `True` returns what
      `masks_from_query` returned for the same inputs, including `None` with no filter
      and the `sampleid` restriction, with keyword extras folded into the added
      predicate; `False` with a filter and no projection returns the filtered primary
      matrix as `get_data` does today.
- [ ] The annotated-frame method on the shapes and points base is private, called only
      by the shapes and points `query` methods, and is not referenced from any other
      module or public docstring.
- [ ] The seven removed names (`get_shape`, `get_shapes`, `get_points_table`,
      `get_points_tables`, `get_data`, `get_image`, `masks_from_query`) and the old
      public annotated-frame name appear nowhere in `src` or `tests`; docstring
      cross-references to them point at `query`; the notebook is the only remaining
      user.
- [ ] Every source caller is moved: the spatial tools module, the cluster metrics, the
      SpaGCN method (passing the element id where it relied on the single-element
      no-id form), and the spatial plot layers for shapes, points, and images.
- [ ] Tests at the shapes, points, tables, and image handler seams are renamed to the
      new method, with new cases pinning the no-id dict on the tables and image handlers
      (the shape that is new for those two), the single-id return, and `as_mask` on the
      tables handler; the `Query` wrapper's own mask tests are untouched; the
      `tests/tools/handlers`, `tests/tools/cluster`, and `tests/plotting` selections pass
      under `uv run pytest`.
- [ ] `uv run ruff check` and `uv run ruff format --check` pass on every touched path.
