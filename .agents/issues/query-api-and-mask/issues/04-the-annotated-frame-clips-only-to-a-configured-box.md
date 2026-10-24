# The annotated frame clips only to a configured bounding box

Type: build
Status: ready-for-agent
Blocked by: 01
Skills: sidus-dataflow-management, sidus-spatial-coordinate-systems, sidus-pytest-conventions, sidus-uv-commands

## What to build

An analyst queries a points element with no bounding box and gets a lazy frame back:
the element's extent is not computed to clip with. The annotated frame clips to a
bounding box only when one has been supplied at element or context scope; with none the
frame is read whole, for points and shapes alike. The rows returned without a box equal
the rows returned with the element's own extent as the box, so no selection changes.
The bounds setters a plot uses to resolve its spatial extent are untouched.

## Acceptance criteria

- [x] The annotated-frame path on the shapes and points handlers skips the clip when no
      bounding box is configured at element or context scope, and never calls the
      element's default-bounds setter to obtain one.
- [x] On the annotated frame, a multi-partition points query with no box stays lazy under
      the `refuse_compute` scheduler, and the rows without a box equal the rows with the
      element's own extent given as the box; the existing points laziness test drops its
      box.
- [x] On the element handler, the test that every element's result comes back lazily
      drops its box and its "the bbox spares the points extent" note.
- [x] A user-supplied box at element or context scope still clips, pinned by the existing
      bbox tests on the shapes and points handlers continuing to pass.
- [x] Targeted pytest on the annotated handler, element handler, and plotting shapes
      tests passes; ruff check and format pass on every touched file.
