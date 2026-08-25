# Deterministic channel colour palettes

Type: grilling
Status: open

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
