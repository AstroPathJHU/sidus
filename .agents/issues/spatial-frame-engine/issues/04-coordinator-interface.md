# Coordinator interface

Type: grilling
Status: open
Blocked by: 01, 02

## Question

Design the coordinator — the module above the engines that consumes a resolved `Join`
and orchestrates `select_masks`/`select_data` across the frame engine and the AnnData
engine (`BaseQueryCompiler.refuse_join` already pins that engines receive join-free
sub-plans).

- Its interface: what a caller hands it (resolved Join plus engines? a Query plus
  resolved elements?) and what it returns (a labeled frame?).
- Where it lives (query package vs. handlers) and what it is named.
- How it splits a joined plan into per-engine sub-plans and recombines labeled results
  (the labeled-container hook documented in `backends/_base.py`).
- Error modes: an unresolved/unbound join reaching execution; join keys missing from a
  relation's output at runtime.
