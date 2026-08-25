# Spatial plotting review triage — map

Label: wayfinder:map

## Destination

Every proposed change from the 2026-08-25 three-axis review of
`src/sidus/plotting/_spatial/` and `spatial_plots.py` is either (a) verified as a real
defect against the current code with its root cause located, ready to implement, or
(b) explicitly dropped as superfluous — each recorded as a closed decision ticket.
Implementation of the accepted fixes is a hand-off beyond this map.

## Notes

- Decisions are made with Ben (HITL); verification probes inside a ticket session run
  AFK first, then the decision is discussed with the evidence in hand.
- Root causes only: locate the seam a defect originates at; no downstream guards or
  compensating checks for upstream problems.
- Absence of behaviour is presumed intentional; only behaviours verified defective
  against the current working tree count as defects.
- Do not consult or cite the deleted spatial-plots ledger; all evidence is re-derived
  live against the working tree.
- Skills to consult per ticket: `diagnosing-bugs`, `fixture-backed-probe-runs`
  (probes without committing files), `sidus-spatial-coordinate-systems`
  (bbox/transform tickets), `sidus-exception` (exception-style ticket).
- Every verification command goes through `uv run`; warnings are errors in pytest.

## Decisions so far

- [Eager entry validation of backend kwargs](issues/10-entry-validation.md): not
  wanted — backends raise their own errors; findings premised on entry validation are
  superfluous.

## Not yet specified

- Pinning tests for whichever defects are confirmed (which suite owns re-show
  idempotence, fill/boundary colour agreement, alpha semantics) — specifiable once the
  corresponding tickets resolve.
- Whether render idempotence becomes a documented contract of the renderer lifecycle —
  depends on the repeated-show and bbox-lifecycle outcomes.

## Out of scope

- Implementing the accepted fixes — this map ends at decisions; execution is a
  follow-on effort (amend Notes if Ben wants fixes made inside ticket sessions).
- Labels rendering — has its own spec at `.agents/issues/labels-rendering/spec.md`.
- Tutorial/notebook and docs updates.
