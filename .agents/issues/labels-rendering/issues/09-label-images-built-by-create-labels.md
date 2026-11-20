# 09: Label images are built by `create_labels` in `sidus.testing`

**Status:** ready-for-agent

## Parent

The labels-rendering spec, `spec.md` in this feature directory. Its sections "Test builders"
and "Selection", and seam 6 of "Testing Decisions", hold the decisions this ticket
implements.

## What to build

Every test in this effort builds its label images from one factory, so dependent packages
can build theirs the same way.

Today there is no labels builder. The root conftest's `labels` fixture parses a hand-drawn
raster through the SpatialData labels model itself, and the `ElementHandler` test module
holds a private raster helper of its own.

After the change:

- `LabelsConfig` and `create_labels` sit beside the image config and builder in the testing
  factories and are exported from `sidus.testing`. The options are the shape; the set of
  label ids to place as blocks; `multiscale`; `transform`; `chunks`; an explicit raster
  passthrough, mirroring the image config's explicit-data option, so a hand-drawn raster is
  built through the factory; and `as_spatialdata`, keyed `test_labels`.
- The output parses through the SpatialData labels model: 2-D, no channel dimension, integer
  dtype. It keeps the pixel-centre coordinates that model assigns, the first centre half a
  pixel in, which is the package convention. The image builder assigns integer-origin
  coordinates and is not changed here, so default outputs of the two builders sit half a
  pixel apart; later tickets account for that where they compare the two.
- The root conftest's `labels` fixture is rebuilt on `create_labels` through the explicit
  raster, keeping its raster values and its three chunkings. `labels_multiscale` and
  `sdata_labels` are new and unparametrized, built from block-placed ids that are not
  consecutive, such as 1 and 9: non-consecutive ids are what make a blended id visible.
- The `ElementHandler` test's private raster helper goes; its `as_sdata` crop test builds
  its label images from the factory and keeps its expected ids.
- The resolver gains its label-image pin, the builders' first new consumer. Through
  `resolve_elements` on a `SpatialData` holding two label images for one sample (a cell and
  a nucleus label image, named by the element label convention) and one for another, a
  sample-only typed selection yields both label images of the first sample and the single
  one of the second, and an explicit label yields exactly one.

The resolver pin is expected to pass on the current code: the default label `labels` is
matched as a suffix, which a probe confirmed when the spec was written. If it fails, the
reading is wrong: leave the resolver unchanged and record what the test showed in a comment
on this ticket.

The builders are not tested directly; the fixtures and tests above pin them.

## Blocked by

None (can start immediately)

## Prior art

`ImageConfig` and `create_image` in the testing factories, and the root conftest's image
fixtures built on them.

## Acceptance criteria

- [ ] `LabelsConfig` and `create_labels` are exported from `sidus.testing` with the options
      above, and their docstrings follow the image config's and builder's
- [ ] `create_labels` returns a 2-D integer label image parsed through the SpatialData
      labels model, a multiscale tree when `multiscale` is set, and a `SpatialData` keyed
      `test_labels` when `as_spatialdata` is set
- [ ] A label image from the builder carries pixel-centre coordinates, and the image
      builder is unchanged
- [ ] The `labels` fixture is built through `create_labels` from the same raster with the
      same three chunkings, and every test that takes it (the `label_bounds` tests and the
      spatial tools tests) passes unchanged
- [ ] `labels_multiscale` and `sdata_labels` exist in the root conftest, unparametrized,
      built from block-placed non-consecutive ids
- [ ] The `ElementHandler` test module holds no private raster helper, and its `as_sdata`
      crop test passes on factory label images with the same expected ids
- [ ] A resolver test pins the sample-only and explicit-label selections described above
      and passes with no change to the resolver, the loader, or the lookup
- [ ] No test is written against the builders themselves

## Skills

sidus-pytest-conventions, sidus-spatial-coordinate-systems, sidus-documentation
