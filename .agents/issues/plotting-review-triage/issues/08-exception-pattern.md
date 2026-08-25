# Exception style for plotting raises

Type: grilling
Status: open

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
