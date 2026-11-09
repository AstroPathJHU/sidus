# Grouped reductions collapse the group's rows and keep a labeled nested axis

A reduction under a `groupby` collapses the group's rows along the query axis. A nested
axis that carries labels is kept as columns: a spanning read (`X` or a layer) yields one
row per group and one column per feature of the restricted opposite axis, and a wide
store yields one column per store column. A ragged field has no labeled nested axis, so
a bare ragged field reduced once pools at record grain (every record of every row in the
group is one observation), and the per-row level is spelled by nesting,
`mean(mean(col))`, whose inner reduction is the ungrouped per-row value and whose outer
reduction collapses the group's rows. Ungrouped, the same spellings are row-preserving
(a ragged or wide reduction collapses what is nested inside each row) or a whole-matrix
scalar (ADR 0002), so grouped and ungrouped forms of one spelling collapse different
axes; the asymmetry is stated, not hidden.

Chosen because the useful grouped results (the pseudobulk relation, the cluster centroid,
a true mean over records) all collapse rows and keep labels, and because the per-row
level then needs no new field or operator: it is the composition of two reductions that
already exist, consistent with its ungrouped reading as a scalar over per-row values.
Rejected: collapsing both axes for consistency with the ungrouped scalar, which yields
one number per group that nobody asked for; refusing spanning and wide reads under a
groupby, which leaves pseudobulk to ad hoc utilities the package already carries; a
`level` field or distinct operator names for the ragged level, which add vocabulary for
a meaning nesting already has (Ben, 2026-11-05).
