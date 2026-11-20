# 30: Aligned images load, registered or unregistered

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its sections "Aligned images",
"Coordinate systems", and "Raster store" hold the decisions this ticket implements, with the
writer's part under "Test builders" and the tests under "Testing Decisions" (the aligned
image cases of the *Rasters and raster store* class). Ticket numbers below 18 that the spec
cites are the map's decision tickets; decision ticket 15 holds the probe and the check
against 10x's public files.

## What to build

With `aligned_images` on, `io.load_xenium` returns each aligned H&E, IF, or IHC image the
paths class resolved, as `sampleid_<id>_image_<kind>`, placed over the cells when an
alignment file says where it goes.

- **Read route.** The focus image's: the levels stored in the file, opened lazily, with the
  axes and channel names read from it. Interleaved RGB gives channels `r`, `g`, `b` after
  one lazy axis move; a channel-first image takes its OME channel names. A single-level file
  loads with its one level and nothing computes a pyramid. Aligned images take no parse
  kwargs.
- **Coordinate systems.** Every aligned image carries the identity into a coordinate system
  of its own, `sampleid_<id>_<kind>`. With an alignment file it also carries the affine into
  `sampleid_<id>`, listed first. An image with no alignment file loads unregistered and with
  no message.
- **Transform.** The affine is the file's 3 × 3 matrix as written, on x and y, mapping
  aligned-image pixels to focus-image pixels. No inversion, unit conversion, decomposition,
  half-pixel correction, or resampling. The matrix may carry a reflection.
- **Raster store.** An aligned image is a raster the store holds. The store supplies pixels
  only: the transforms are built from the files on every load, and the store's copy is
  rewritten when it differs, so an image whose alignment file has changed or gone is never
  left with the old affine.
- **Refusals at read.** The aligned-image error gains two messages: an alignment file that
  is not a 3 × 3 numeric matrix ending `[0, 0, 1]` with an invertible linear part, and an
  image whose axes are neither interleaved RGB nor channel-first.

The writer gains three `XeniumConfig` fields: `aligned_images` (a tuple of kinds, empty by
default; `he` and `ihc` are interleaved RGB `uint8`, `if` is two-channel, channel-first
`uint16` with channel names in its OME metadata), `alignment_files` (on by default; off
writes no alignment file), and `aligned_levels` (3 by default; 1 writes a single level). The
files go at the root of the XOA output under 10x's image and alignment names, tiled as the
focus image is. Each image is drawn from the grid rectangles on a grid of its own, related
to the focus image by one fixed matrix that swaps the axes, scales by 2, and translates by
whole pixels, so every expected coordinate is an integer. Each stored level is stamped as
the focus image's are.

Malformed inputs are not writer options. A test overwrites the alignment file, or adds one
image with unsupported axes, after the writer runs.

## Blocked by

- 22: The focus image from its stored pyramid levels. This ticket generalises its reader to
  the file's own axes.
- 25: The raster store. Aligned images join it, and their transforms are rewritten in it.
- 29: Aligned images are found and pinned. This ticket loads what that one resolves.

## Prior art

Ticket 22's stored-level reader and hand-built multiscale. The AstroPath loader's H&E and
IHC images, each with the identity into a coordinate system named for its kind.

## Acceptance criteria

- [ ] A registered image loads as `sampleid_<id>_image_<kind>` with two coordinate systems,
      the sample's first, the affine equal to the config's matrix, and the identity into
      `sampleid_<id>_<kind>`
- [ ] An RGB image has channels `r`, `g`, `b`, and a channel-first image has its OME channel
      names
- [ ] A crop of a coarse level equals the writer's stamped value, so no pyramid was
      recomputed
- [ ] With no alignment file the image loads with its own coordinate system only, and
      nothing is logged or warned
- [ ] A single-level file loads with one level
- [ ] The image survives the raster store round trip, and after a test changes the alignment
      file the next load returns the new affine and the store holds it
- [ ] A malformed alignment matrix and an image with unsupported axes each raise the
      aligned-image error when read, matched on a short message fragment
- [ ] The default label `image` still finds the focus image alone
- [ ] The cases are `XeniumConfig` values through the `xenium_sample` fixture, in the
      rasters class, with only the two malformed inputs made by the test
- [ ] The image is read through ticket 22's reader and not a second route, so an unstored
      aligned image keeps that reader's handle and pickling behaviour
- [ ] The `load_xenium` docstring states the keyword and its mapping, the element name, the
      unregistered case, and that the matrix is stored as written with the possible
      pixel-origin error noted

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, sidus-spatial-coordinate-systems, sidus-exceptions,
fixture-backed-probe-runs
