# Assemble spec and handoff tickets

Type: task
Status: open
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
