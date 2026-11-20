# 25: The raster store

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its section "Raster store"
holds the decisions this ticket implements, with the tests under "Testing Decisions" (the
*Rasters and raster store* class and the laziness claims). Ticket numbers below 18 that the
spec cites are the map's decision tickets; decision ticket 08 holds the reasoning and the
measurements.

## What to build

With the raster store on, which is the default, `io.load_xenium` writes the rasters the
caller asked for into a zarr inside the XOA output and returns the store's rasters, so every
later full-resolution read is fast.

- The store holds rasters only: the focus image and either label image. Tables, shapes, and
  points are never written to it. Aligned images join it in ticket 30.
- A load writes the requested rasters the store lacks, trusts those present by element
  label, and returns the store's rasters for only the elements this call asked for. A store
  holding label images from an earlier load does not return them when the label flags are
  off.
- The focus image is written from its stored levels, so the store keeps the file's own
  coarse-level values.
- `raster_store=False` writes nothing and returns the unstored rasters. A path writes the
  store there.
- There is no staleness check and sidus never evicts the store. On a read-only tree a
  default load surfaces the store writer's own error, with no fallback.
- For the duration of its read-back the loader raises the level of the ome-zarr reader's
  logger and restores it after, so the `no parent found for <Label ...>` line does not
  appear. This is the one loader-side exception to "never filter in the loader".

## Blocked by

- 22: The focus image from its stored pyramid levels. The store writes and returns it.
- 24: Cells and nucleus label images. The store writes and returns them, and
  `labels_models_kwargs` is pinned here on the written store.

## Prior art

The Visium loader, which raises spatialdata's logger level around its upstream read and
restores it after. The old loader's write-then-read-back of its zarr is the behaviour this
replaces.

## Acceptance criteria

- [ ] A first load with the store on writes the requested rasters into the store and nothing
      else
- [ ] A second load reads them back and returns only the elements that call asked for
- [ ] A load asking for a raster the store lacks adds it to the store
- [ ] `raster_store=False` loads with nothing written
- [ ] A crop of the focus image's `scale1` equals the writer's stamped value after the store
      round trip
- [ ] `labels_models_kwargs` overriding `chunks` and `scale_factors` shows on the written
      store's label image
- [ ] A second load from an existing store runs under the compute-refusing scheduler
- [ ] The loader restores the ome-zarr reader logger's level after its read-back, and no
      test asserts on that logger
- [ ] The tests sit in the rasters class and go through `io.load_xenium` on the per-test
      `xenium_sample` fixture
- [ ] The `load_xenium` docstring states `raster_store` in its three forms, where the store
      is written by default, and that a store is trusted as found and deleted by hand when
      stale

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, sidus-spatial-coordinate-systems
