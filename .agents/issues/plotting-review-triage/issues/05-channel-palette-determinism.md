# Deterministic channel colour palettes

Type: grilling
Status: closed (out of scope)

## Question

When an image has more channels than the colour mixing matrix, `ImageRenderer.render`
→ `ColorTransform` reaches `tools/_colors.py`, where `_unique_hex` returns a `set` and
candidates are sliced as `list(candidate_colors)[:n]` (`_colors.py:100,138,151`) —
palette order depends on `PYTHONHASHSEED` (probe, 2026-08-25 session: four seeds gave
four different palettes). Channel→colour assignment is therefore unreproducible across
runs. The source is upstream of the plotting module: decide whether to fix the
ordering in `tools/_colors.py` now (deterministic ordering of the candidate colours)
or rule it out of this effort's scope as an upstream ticket.

## Comments

Closed out of scope (Ben, 2026-08-25): the non-determinism originates upstream of
the plotting module, in shared `tools/_colors.py` — beyond this map's destination
(triage of the `_spatial/` + `spatial_plots.py` review). If pursued, it is a fresh
upstream effort, not a resumption here. See the map's Out of scope section.
