# The grain rule is a property of the annotation relation, checked before the merge

The coordinator enforces the grain rule on the annotation relation alone: the `right_on`
column(s) of the relation it is about to merge, after sample restriction and the user's
filter, checked eagerly before the frame engine's `merge` and never against the frame's
key set. Null binding keys are dropped from the annotation relation first (a null names
no instance), and a where-only annotation side is deduplicated instead of checked (a
semi-join attaches no labels; `any` semantics, as the baseline `isin` had). A dask
annotation relation is materialized once by the coordinator so the engine's `merge` sees
pandas only, and the frame-key `isin` pushdown is dropped so pandas and dask frames run
one sub-plan and the rule has one outcome.

Chosen because the frame side cannot be read on dask (ADR 0008), so "no row
multiplication in this merge" is not checkable uniformly, while "one row per binding" is
frame-independent and is the seed spec's wording; because the coordinator is the only
layer holding both the declared grain (`get_table_keys`, ADR 0007) and the binding, so
only it can say "grained by `spot_id`, bound on `cell_id`"; and because pandas matches
null keys to each other, which would turn unassigned rows into a grain violation with
the wrong remedy. Rejected: pandas `validate="many_to_one"` inside the engine's merge
chunk (a pandas error raised inside a datashader reduction, per partition, three to four
times per draw, with no grain to name); keeping the pushdown and accepting a more lenient
pandas path; raising on null keys; deferring the check into the dask graph (Ben,
2026-10-06).

Amended (ticket 20, 2026-10-16): the relation the rule checks is also restricted to the
element's region when the table declares the element as a region, by the AnnData engine's
`on_region` beside `on_sampleid`, before the user's filter and the check. A table
annotating several regions of one sample is grained per region, so without the
restriction reused instance ids across regions raised a false violation and disjoint ids
overlapping the element's own annotated silently from the wrong region. The Join and the
plan stay free of region metadata (ADR 0007); the restriction stands down when the table
has no region key, does not declare the element, or the plan already filters the region
column (Ben, 2026-10-16).
