# The annotation side is the broadcast side of a frame merge

When the spatial frame engine merges annotation labels onto a spatial frame, the frame
(points at 100M-row scale) is never shuffled, re-indexed, or computed: the merge runs
per partition with the annotation relation broadcast to every partition as one lazy
graph key, concatenated to a single partition when it arrives as a dask collection.
Chosen because the frame is the large side by orders of magnitude and the handler
contract requires a lazy result; a shuffle join would sort 100M rows to annotate them,
and a lazy pushdown would scan the frame to shrink the annotation side. Consequence:
every annotation engine (AnnData today, SQL or dask-backed later) must produce a
relation that fits in one partition's memory, and a large annotation relation is that
engine's problem to reduce (sample restriction, projection), not the frame engine's to
shuffle. Rejected: dask-dask `merge(broadcast=True)` (a second mechanism, and it
shuffles the small side for `left`), literal pandas arguments to `map_partitions`
(serialized per task under the distributed scheduler), and computing the frame key set
for a pushdown (Ben, 2026-10-06).
