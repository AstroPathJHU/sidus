# Assemble spec and handoff tickets

Type: task
Status: resolved
Blocked by: 05, 06, 07, 09, 10, 11

## Question

Fold the resolved decisions into the destination artifacts: rewrite
`.agents/annotated-updates.md` (or a successor `spec.md` in this effort's directory)
as the single authoritative design, and write the implementation tickets build
sessions will execute — IR migration, resolver synthesis, coordinator, frame engine,
handler conversion, tests and docs. Follow `writing-for-agents` for the spec and the
repo's issue-tracker conventions for the tickets.

Note (from [Dask merge execution strategy](09-dask-merge-execution-strategy.md),
2026-10-06): the spec gains a "Dask execution" subsection under the frame engine
(two-branch `merge` over one pandas chunk function, `other` carriage as one `Delayed`
key, key dtype promotion, the no-compute rule, output shape, verification obligations);
ticket 02's frame-side labeling wording softens to "key addressable by name"; ADR 0008
is referenced. The frame-engine merge implementation ticket carries four tests
(no-shuffle expr walk, raising-scheduler guard, end-to-end handler laziness, dask-`other`
laziness) and no benchmark gate.

Note (from [Grain rule enforcement](06-grain-rule-enforcement.md), 2026-10-06; ADR 0010):
the spec gains a "Grain rule" section under the coordinator — the relation-unique-on-
binding rule, the semi-join exemption (`any` semantics), null-key dropping, the two
messages and their honest V1 remedies, and the removal of ticket 04's `isin` pushdown
paragraph; the frame engine's `merge` contract reads `other: pd.DataFrame`, with the
dask-relation materialization documented on the coordinator. The coordinator
implementation ticket carries ticket 06's nine test obligations (including the one moved
from ticket 09); ADR 0010 is referenced beside 0007–0009.
