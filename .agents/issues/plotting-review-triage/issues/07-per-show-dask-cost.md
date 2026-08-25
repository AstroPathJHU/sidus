# Per-show dask evaluation cost for points

Type: grilling
Status: open
Blocked by: 01, 02

## Question

Each `show()` triggers eager dask passes per points element (`__len__`, `head`,
`isnull().all()`, `map_partitions(len)`, plus the datashader aggregation), and
`_repr_pretty_` recounts partitions on print. At the target scale (>100M cells) these
are repeated full-graph evaluations. Decide: acceptable cost for now (superfluous to
change), or worth restructuring so per-element facts are computed once per resolution?
Blocked on the renderer-lifecycle decisions (repeated-show stability, bbox lifecycle)
because any restructuring should fall out of the lifecycle those tickets settle.

## Comments
