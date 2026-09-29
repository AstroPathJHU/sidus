# Datashader canvases derive from the element, not the viewport

Ben-approved, 2026-08-25 (ticket 07 of the plotting-review triage). A points
element's datashader canvas takes its extent from that element's own bounds and its
pixel dimensions from that element's point density — deliberately not from the
plot's viewport bbox. In spatial data the capture area of an element is often a
small region of the full imaging area; a viewport-derived canvas would spend its
raster on empty space and flatten per-element density scaling, so each element
rasterizes at its own extent and is placed into the viewport through its imshow
extent. The density-based sizing knobs (scaling method, resolution, exponent, max
points) are deliberately exposed; the optimal settings are unverified.

Consequences: the repr's canvas-size line is an estimate against the plot bbox, not
the render-time canvas, and that difference is intentional. Per-element canvas facts
(extent, point count) are element-owned — cacheable on the renderer, but the cached
extent is internal to the render path and is never substituted into the viewport
bbox or the repr.
