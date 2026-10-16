# 19: Renderer keeps the frame's own feature type

**What to build:** Plotting a spots element joined to a per-cell table still styles it
as spots: a key the annotation relation contributes never changes the element's
feature type. The renderer's feature-type scan drops the annotation-only key names of
the element's resolved Join before its unchanged scan, and nothing else in plotting
changes: joined dtypes take the frame-column branches, renderer-side `dropna` stays the
only NaN handling, and no renderer path computes or persists the dask frame. Spec:
Implementation Decisions → Renderer; Testing Decisions seam 7.

**Blocked by:** 18 (handlers annotate through the coordinator).

**Skills:** sidus-dataflow-management, sidus-pytest-conventions

**Status:** done

- [x] The feature-type scan excludes every `right_on` name of the element's resolved Join
      that is not also in `left_on`, then scans index names and columns against
      `(Annotation, Cell, Spot)` exactly as today; precedence among the frame's own
      columns is unchanged.
- [x] The renderer resolver fetches the element once and hands its Join to the scan;
      join-free plans, unresolved joins, and the request-only branch scan as today.
- [x] No dtype normalization is added (a joined categorical keeps its declared
      categories); `dropna` on the resolved column remains the only NaN handling; no
      `compute` or `persist` is introduced.
- [x] Tests on the shapes renderer factory: a new case on the style-class
      parametrization where the frame key is `spot_id` and a joined `cell_id` arrives
      under a differing-name Join resolves the spots style; the where-only counterpart
      shows a joined `lname` does not trigger the annotation default column.
- [x] The dtype-parametrized renderer tests still pass on both backends; ruff check and
      format pass; targeted pytest nodes pass with warnings as errors.

## Comments

### Landing note (ticket 19)

Code: `AnnotatedRendererFactory` in `src/sidus/plotting/_spatial/_shapes_render.py`.
`_resolve_renderer` fetches the element once (`_get_element`, the former fetch branch of
`_update_style`), passes `element.query.join` to `_get_anno_key`, and hands the same element
to `_update_style`. Tests in `tests/plotting/_spatial/test__shapes_render.py`
(`TestShapesRendererFactory`):

- Annotation-only `right_on` names are dropped before the unchanged scan:
  `test_resolves_the_spots_style_when_a_joined_cell_id_differs_from_the_frame_key` (fails
  without the change).
- Where-only joined key does not trigger the annotation default column:
  `test_leaves_the_column_unset_when_a_where_only_join_brings_an_lname_key` (fails without
  the change).
- Join-free plans scan as today: the five cases of `test_resolves_the_style_class_when_shape_id_columns_vary`.
- Dtype-parametrized tests on both backends and the rest of `tests/plotting` pass unchanged;
  no normalization, `compute`, `persist` or NaN handling was added.

Readings where the ticket and spec were silent:

- Unresolved joins (`Join.is_resolved` false, including the request-only branch whose
  element is not resolved) are ignored; the drop applies only to a resolved Join.
- A compound (tuple) `left_on` / `right_on` contributes each of its names to the sets.
- The where-only case: a `where` projects no table column, so the frame carries only the
  join key. "Joined `lname`" is realised as a table `lname` column used as `right_on`
  (`left_on` the frame's `spot_id`), the one way `lname` reaches a where-only frame.
- `_update_style` now takes the fetched element instead of fetching it (private; no other
  callers).

Code review changes (2026-10-16): the joined case left the style-class parametrization for its
own test and the `_spot_keyed` helper is the `spot_keyed` class fixture; the scan converts
`left_on` / `right_on` with `_as_list`; the `_get_anno_key` docstring says "is excluded from
classification"; `_resolve_renderer` hands the Join to the scan only for an element fetched
through a handler, so the request-only branch scans exactly as before. That branch is not
reachable from the factory tests: `_get_element` unpacks `**request.kwargs`, a
`QueryNormalizer`, which is not a mapping (existing behaviour, left unchanged), so the guard
is unpinned.
