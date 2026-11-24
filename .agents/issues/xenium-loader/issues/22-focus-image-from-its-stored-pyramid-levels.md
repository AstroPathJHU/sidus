# 22: The focus image from its stored pyramid levels

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its sections "Focus image" and
"Coordinate systems" hold the decisions this ticket implements, with the writer's part under
"Test builders" and the tests under "Testing Decisions" (the *Rasters and raster store*
class and the laziness claims). Ticket numbers below 18 that the spec cites are the map's
decision tickets; decision ticket 03 holds the measurements and the tifffile findings.

## What to build

`io.load_xenium` returns the focus image by default as `sampleid_<id>_image`, built from the
pyramid levels the OME-TIFF already stores. This ticket covers the single-file layout and
the unstored image; ticket 23 adds the other layouts and ticket 25 the raster store, so the
tests here pass `raster_store=False`.

- Each stored level is opened lazily through tifffile's zarr view and the levels are
  assembled into a hand-built multiscale. Nothing decodes level 0 to make a coarser level
  and no pyramid is computed, so the coarse levels hold the file's own values.
- The multiscale carries what the image model's parse would give it: levels named `scale0`
  onward from fine to coarse, a variable named `image` on each level, `y` and `x` coordinate
  arrays, and the channel names in `c`, read from the file.
- It maps into `sampleid_<id>` by identity.
- The unstored image closes its tifffile handle when the element is collected, never
  computes against a closed file, raises no `ResourceWarning`, and pickles by path,
  reopening on unpickle. If this costs more than a small wrapper, stop and return to
  decision ticket 08.
- A constraint to design around: a dask array built directly over tifffile's zarr store
  cannot be pickled and breaks spatialdata's path introspection once the `SpatialData` has a
  path.

The writer gains the focus directory holding one tiled, multi-level, single-channel OME-TIFF
under the XOA 2 and 3 file name. The image is drawn from the grid (background low, cytoplasm
mid, nucleus bright). Each stored level is stamped with a value offset that no downsample of
level 0 produces, so a loader that recomputes the pyramid shows by value. The compression
need not be JPEG2000.

## Blocked by

- 20: Sample construction, the version gate, and the writer's foundation. The grid, the
  fixture, and the sample's coordinate system come from it.

## Prior art

The NDPI reader in the image loaders, which opens a TIFF through the same tifffile zarr
view. The `image` element the Visium and AstroPath loaders emit. The multiscale structure
`Image2DModel.parse` builds is the shape to reproduce.

## Acceptance criteria

- [ ] A load with `morphology_focus` on and `raster_store=False` holds `sampleid_<id>_image`
      with as many levels as the file stores
- [ ] The levels are named `scale0` onward, each has a variable named `image`, `y` and `x`
      coordinate arrays, and channel names in `c`
- [ ] A crop of `scale1` equals the writer's stamped value
- [ ] The element maps into `sampleid_<id>` by identity and not to `global`
- [ ] With the flag off the element is absent
- [ ] The laziness test turns the focus image on: a load with the raster store, the table,
      and the boundaries off runs under the compute-refusing scheduler. Create that test if
      it does not exist yet
- [ ] Each test that reads the image computes a small crop from it, so a warning raised at
      compute is seen
- [ ] A `deepcopy` and a pickle round trip of the unstored image each give an element that
      still computes, and collecting the element leaves no open handle. Checked once by
      probe and reported in this ticket's completion comment; no test is added for it
- [ ] The `load_xenium` docstring states the keyword and that the image is read from the
      file's stored levels

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, sidus-spatial-coordinate-systems, fixture-backed-probe-runs
