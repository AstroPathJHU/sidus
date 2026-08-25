# Eager entry validation of backend kwargs

Type: grilling
Status: resolved

## Question

Should `SpatialPlot` validate backend-bound kwargs (axes, imshow, shapes, points)
eagerly at construction or entry?

## Answer

No — decided by Ben, 2026-08-25. Eager validation begins an unbounded support pattern
(where does it end: every imshow kwarg, every shape kwarg, every backend). Matplotlib,
geopandas, and the other backends raise their own errors; let them. Consequence for
this triage: any review finding premised on eager entry validation is superfluous and
will not be implemented.

## Comments
