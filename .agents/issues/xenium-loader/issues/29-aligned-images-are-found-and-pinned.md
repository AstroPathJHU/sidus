# 29: Aligned images are found and pinned

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its section "Aligned images"
holds the decisions this ticket implements (discovery, the pin mapping, the alignment file,
and the refusals at construction), with the tests under "Testing Decisions" (the paths class
seam). Ticket numbers below 18 that the spec cites are the map's decision tickets.

## What to build

Constructing `XeniumSpatialPaths` with `aligned_images` on resolves every aligned image the
caller means, each with its alignment file or none. Ticket 30 loads what this ticket
resolves.

- **Discovery.** `True` searches the root of the XOA output, not its subdirectories. A
  directory path searches that directory instead. A search recognises three kinds by file
  name, `*_he_image`, `*_if_image`, and `*_ihc_image`, each ending `.ome.tif` or
  `.ome.tiff`.
- **Pinning.** `aligned_images_kwargs_io` maps a kind to an `image` path and an optional
  `alignment` path. It applies only while the flag is on and replaces the search for that
  kind. Its key may be any lowercase token. A relative path inside it resolves against the
  sample path.
- **Alignment file.** For a searched image, or a pinned image with no `alignment` entry, it
  is the file beside the image whose name is the image's with the `.ome.tif` or `.ome.tiff`
  ending replaced by `alignment.csv`. With none, the image resolves with no alignment file.
- **Refusals at construction.** A named path that does not exist, and a flag that is on with
  no image found or pinned, each raise the existing `FileNotFoundError`. Two images of one
  kind found by a search raise the aligned-image error, whose message tells the caller to
  pin.

The resolved attribute holds, per kind, the image path and the alignment path or `None`, and
holds nothing when the flag is off. Its exact shape is this ticket's to choose.

The aligned-image error class is created here with this one message; ticket 30 adds its
other two.

## Blocked by

- 19: The paths class resolves the new keyword surface. This ticket turns its plain
  `aligned_images` bool into discovery.

## Prior art

The cells table file search and `cells_table_kwargs_io` from ticket 19, whose "applies only
while the flag is on and replaces the search for that key" rule this mapping repeats. The
OME-Zarr read error for one exception class holding a message constant per condition.

## Acceptance criteria

- [ ] `aligned_images=True` resolves each recognised image at the root of the XOA output,
      with its alignment file when one sits beside it
- [ ] A directory path searches that directory and not the XOA output
- [ ] A pin resolves an image under any file name and any lowercase kind, with its
      `alignment` entry or, when omitted, the file found by name beside it
- [ ] A relative path inside `aligned_images_kwargs_io` resolves against the sample path
- [ ] A named path that does not exist raises `FileNotFoundError`
- [ ] The flag on with no image found or pinned raises `FileNotFoundError`
- [ ] Two images of one kind found by a search raise the aligned-image error, matched on a
      short message fragment
- [ ] With the flag off the attribute holds nothing and the mapping is ignored
- [ ] The aligned-image error is one `SidusValueError` subclass, re-exported from the public
      exceptions package
- [ ] Each paths test touches the image and alignment files it needs inline;
      `create_xenium_tree` gains nothing for them
- [ ] The class docstring states where a search looks, the three recognised kinds, and how an
      alignment file is paired with its image

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, sidus-exceptions
