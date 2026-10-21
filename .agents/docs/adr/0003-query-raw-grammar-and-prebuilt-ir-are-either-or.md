# Raw query grammar and prebuilt IR nodes are either-or per entry

Query entry points accept raw input grammar (str / mapping / list) or prebuilt
dsl/IR nodes, never a mix: prebuilt + field inputs, prebuilt `Agg` + a requested
reduction, or a prebuilt inside a mapping input raise `_PREBUILT_CONFLICT`.
Merging the two forms was rejected because precedence between a built node and
overlapping raw inputs is ambiguous.

Two deliberate openings: a prebuilt `Projection` passed alone to a raw entry
point passes through, and a non-`Agg` prebuilt may be wrapped by a requested
reduction. `agg(prebuilt_agg)` still raises — the factory's `all` default would
compete with the prebuilt's own operator (D1, accepted limitation).

Amendment (2026-10-21): the either-or rule is per node. At the plan level a prebuilt
`Select` given as `select` merges additively with clause keywords (projections and
grouping append, filters AND, a join on both sides raises), since no precedence is
ambiguous there. A `Select` inside a single clause slot raises.
