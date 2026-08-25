# Exception style for plotting raises

Type: grilling
Status: closed (out of scope)

## Question

About fourteen sites in the module raise bare stdlib
`ValueError`/`TypeError`/`RuntimeError` (`_base_styles.py:432`, `_images.py:90`,
`_shapes_render.py:208,480`, `_shapes_styles.py:661,667,685,752,760,821,830`,
`spatial_plots.py:178,232,430`) while AGENTS.md specifies the
`SidusTypeError`/`SidusValueError` log-then-raise pattern from `logging/exceptions/`.
Decide per class of site: which are user-facing (should conform) vs internal
invariants (bare raise acceptable), and whether conformance is worth a pass now.
Consult the `sidus-exception` skill.

## Comments

Closed out of scope (Ben, 2026-08-25): conforming the bare stdlib raises to the
`SidusTypeError`/`SidusValueError` log-then-raise pattern is a repo-standards
migration, not a defect to verify — beyond this map's destination. If pursued, it
is a fresh effort. See the map's Out of scope section.
