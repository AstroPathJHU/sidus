# Aligned images discovery and transform contract

Type: grilling
Status: resolved
Blocked by: 11

## Question

How does `aligned_images=True` find the H&E or IF images an XOA output may carry
beside it, what element label does each take, and how does its alignment become the
element's transform?

Ticket 06 fixed the flag (bool, off by default) and the label pattern (`image_<kind>`
after AstroPath); ticket 08 fixed that an aligned image, once on, is a raster element
the raster store holds like the focus image. The tiny Ileum output has no aligned
image, so the discovery rule rests on the XOA documentation and on upstream's
`xenium_aligned_image`, which takes one image path and one alignment CSV. Decide:

- The discovery rule: which file names and locations count as an aligned image and
  its alignment CSV, whether discovery is automatic or the caller names the pair, and
  what one refusal covers a missing CSV.
- The `<kind>` suffix: derived from the file name, from the image's channel count, or
  caller-given.
- The transform: the CSV's affine maps the aligned image into the focus image's
  pixel space; which coordinate system the element is registered to, in which
  direction the affine is stored, and whether the image is read through the same
  stored-level route as the focus image or through upstream.
- What the test writer must emit to exercise one aligned image.

## Comments

**2026-11-11, facts gathered before round 1 (Fable), nothing settled yet.** Recorded
so a resumed session need not re-read them.

- Already settled upstream and not re-asked: `aligned_images` is a flag, off by
  default (ticket 06); the element label is `image_<kind>` after AstroPath, which
  builds `image_he` and `image_ihc` from `SIDUSCONST.IMAGES`, so the default label
  `image` (a suffix match) still yields the focus image alone; an aligned image is a
  raster the raster store holds (ticket 08); `global` is the focus image's pixel
  space (focus image and label images carry the identity, shapes and points
  `Scale(1/pixel_size)`); `spatialdata_io.xenium` is never called and parse kwargs,
  if any, sit on the footing of `labels_models_kwargs` (ticket 11); "load what is
  there" binds every element read from more than one file (ticket 11).
- Upstream's rule, spatialdata-io 0.7.1, read from installed source.
  `_add_aligned_images` globs `*.ome.tif` at the root of the XOA output and keeps
  names ending `he_image.ome.tif` or `if_image.ome.tif`; the element is named
  `he_image` or `if_image`, so two files of one kind overwrite each other with no
  message. The alignment file is the image name with `.ome.tif` replaced by
  `alignment.csv` (`x_he_image.ome.tif` pairs with `x_he_imagealignment.csv`); when
  it is absent the element takes the identity, again with no message.
  `xenium_aligned_image` reads through `dask_image.imread` (the whole plane is one
  task), guesses the axes from the array shape (`(1, y, x, 3)` or `(3|4, y, x)`),
  refuses any other shape with a bare `AssertionError`, reads the CSV with
  `pd.read_csv(header=None)` into `Affine(input_axes=("x", "y"),
  output_axes=("x", "y"))` on `global`, and names channels `r, g, b(, a)` only when
  the file name ends `he_image.ome.tif`. Called directly it returns a single-scale
  element in one chunk; `xenium()` passes `chunks=(1, 4096, 4096)` and
  `scale_factors=[2, 2, 2, 2]`, which recompute a pyramid from level 0.
- Today's sidus loader hands aligned images to `spatialdata_io.xenium` and misspells
  the flag (`algined_images`); the paths class still defaults `aligned_images=True`.
- Probe, 2026-11-11 (tifffile 2026.8.16, zarr 3.3.0, spatialdata 0.8.0, dask
  synchronous), on synthetic tiled OME-TIFFs written by tifffile with stored
  sub-resolution levels: an RGB `uint8` 600 × 900 with 3 levels, a 2-channel
  `uint16` IF of the same size, a single-level RGB, and an RGB 4096 × 6144 with 5
  levels and 512-px tiles.
  - tifffile reports the axes from the file (`YXS` for the RGB, `CYX` for the IF) and
    the stored level count, so neither is guessed from shape.
  - The focus image's stored-level route (tifffile zarr view, one dask array per
    level, a hand-built multiscale) carries over: the RGB needs one lazy axis move
    to `(c, y, x)`, the IF's channel names come from the OME metadata, the element
    passes `Image2DModel.validate`, and the build emits no warning or log line. Under
    lossless compression the coarsest level equals the stored level exactly; under
    JPEG the comparison is not meaningful and was not used.
  - A fresh hand-built element has no transform dict, so
    `set_transformation(element, transform, "global")` asserts; the public route is
    `set_transformation(element, {"global": transform}, set_all=True)`.
  - Direction and extent: the matrix `[[2, 0, 10], [0, 2, 20], [0, 0, 1]]` on the
    900 × 600 image gives the `global` extent x 10 to 1810, y 20 to 1220, the value
    derived beforehand, so spatialdata reads an element's affine as intrinsic to
    `global` with pixel `i` covering `[i, i + 1]`.
  - Cost on the 4096 × 6144 RGB (JPEG and zlib agree): upstream under `xenium()`'s
    kwargs builds in 0.13 s and reads the coarsest level in 0.38 s through 79 tasks,
    decoding all of level 0; the stored levels build in 0.009 s and read it in
    0.002 s through 3 tasks. One upstream run of two also raised a `ResourceWarning`
    for an unclosed file at collection.
  - A single-level TIFF yields a single-level element through the stored-level
    route: there is no pyramid to reuse.
  - Upstream's default axis guess raises a bare `AssertionError` on the 2-channel IF.
- Research agent, 2026-11-11. Every 10x documentation page returned HTTP 429 again,
  so nothing below quotes 10x's prose except the one page named.
  - Read directly, 10x's output description
    (`cf.10xgenomics.com/supp/xenium/xenium_documentation.html`, version not
    checked): `he_image.ome.tiff` is "An H&E image of the tissue section, taken after
    the Xenium protocol, if available", "acquired on a different microscope, and is
    not registered to the morphology image". No alignment file is described, and no
    source says XOA or xeniumranger writes one into an XOA output.
  - Search-engine paraphrase of 10x's tutorial, not read: Explorer saves the matrix
    as `<image name>_imagealignment.csv`, a 3 × 3 matrix whose last row is
    `[0, 0, 1]`, beside a separate keypoints CSV; the image "must be a pyramidal,
    tiled OME-TIFF".
  - Secondary: 10x's public datasets ship `<dataset>_he_image.ome.tif` and
    `<dataset>_he_imagealignment.csv` as downloads separate from the output; other
    users' pipelines hold the same matrix as `matrix.csv` in a folder of their own;
    two tool READMEs read it as image pixels to DAPI pixels.
  - spatialdata-io: no issue on the matrix's direction, units, or pixel origin was
    found, and its tests pass `aligned_images=False` in every call, so upstream's
    aligned-image route is untested there.
- Direction and units, checked 2026-11-11 against 10x's public
  `Xenium_FFPE_Human_Breast_Cancer_Rep1` files (the CSV fetched whole, the H&E
  header by byte range). The matrix is
  `[[1.712501, 0.008345, -10397.20], [0.008345, -1.712501, 37211.54], [0, 0, 1]]`:
  scale 1.71252, determinant negative, so it carries a reflection. The H&E's OME
  header gives 0.363788 µm per pixel; over the Xenium 0.2125 µm that is 1.71194,
  within 0.03 % of the matrix scale. A micron target would give 0.364 and the
  reverse direction 0.584. The matrix therefore maps aligned-image pixels to
  focus-image pixels, as upstream stores it. The same header shows what a real
  aligned image looks like: classic TIFF, 30786 × 24241, interleaved RGB `uint8`,
  1024-px tiles, Deflate, 7 stored levels, 1.43 GB.
- Not established: Explorer's pixel-origin convention. If it puts integer
  coordinates at pixel centres, storing the matrix as written is off by at most
  1.35 focus pixels (0.29 µm) on that file, where the alignment's own scale misfit
  is about 10 pixels across the image.

**2026-11-11, round 1 asked (Fable), awaiting Ben.** Seven questions: where `True`
searches and whether a caller can point elsewhere; an image with no alignment file;
the transform as written; the refusal class for a malformed matrix or unsupported
axes; the read route and a single-level file; the raster store against a redone
alignment; the two terms. Held for later rounds: the `<kind>` token and collisions,
the shape of any file-pinning mapping, the `samples.csv` handoff, the test writer.

**2026-11-11, round 1 answered in part (Ben).**

- An image with no alignment file loads. It carries the identity into a coordinate
  system of its own, as AstroPath's H&E image does, and is not placed in the
  sample's. Ben redirected the recommendation (refuse).
- The affine's target is a named coordinate system, never `global`. Ben redirected
  the recommendation (`global`); nothing was said against storing the matrix as
  written, without a half-pixel correction, so that part stands unless corrected.
- The raster store against a redone alignment: the transform comes from the
  alignment file on every load and the store's copy is rewritten when it differs.
  Taken with the first bullet, a store whose image once had an alignment file and
  now has none loses the affine on the next load.
- No glossary terms: both are xenium-specific and stop mattering once the loader
  lands. `CONTEXT.md` is untouched by this ticket.
- Not answered: where `True` searches and whether a caller can point elsewhere; the
  refusal class; the read route and a single-level file. Re-asked in round 2.

Facts read for round 2:

- AstroPath's coordinate systems: the main image, shapes, and points carry the
  identity into `sampleid_<id>`; the IHC image into `sampleid_<id>_ihc`; the H&E
  image into `sampleid_<id>_he`. Nothing there maps to `global`.
- Earlier tickets on this map put xenium elements in `global`: the transcripts
  ticket states `Scale(1/pixel_size)` "into `global`", and the Downstream readiness
  ticket, in progress in another session, reasons about bboxes "in `global` pixel
  units".
- How downstream picks a coordinate system when the caller names none
  (`utils/_spatial.py`): across several elements it takes the systems they all
  share, preferring `global`, and raises `CoordinateSystemError` when they share
  none; for one element with several systems it takes `global` if present, else the
  first listed.

**2026-11-11, round 2 asked (Fable), awaiting Ben.** The named target and where the
rest of the sample lives; whether the image's own coordinate system is always
present; the three unanswered questions, with the refusal list updated; the `<kind>`
token; the shape of the file-pinning mapping.

**2026-11-11, round 2 settled (Ben agreed to every recommendation, adding `ihc`).**

- The sample's coordinate system is `sampleid_<id>`, as AstroPath's is, and no xenium
  element maps to `global`: the focus image and label images map there by identity,
  boundaries and transcripts by `Scale(1/pixel_size)`, and the alignment's affine
  targets it. This amends the `global` wording of the Transcripts ticket and of the
  map's note for Test seams, and changes facts the Downstream readiness ticket is
  working from.
- An aligned image always carries the identity into `sampleid_<id>_<kind>`; with an
  alignment file it also carries the affine into `sampleid_<id>`, listed first.
  Whether "first listed" is a sound fallback for a lone element with two systems is
  handed to Downstream readiness.
- The three questions left open in round 1 stand as recommended. `aligned_images` is
  bool or a directory path, with a file-pinning mapping; `True` searches the root of
  the XOA output, a directory searches there instead, and finding no image is the one
  `FileNotFoundError`. The stored levels are read from the file with its own axes and
  channel names, a single-level file loads with its one level, and there are no
  parse kwargs. A new exception class covers aligned images with three messages: a
  malformed matrix, unsupported axes, two images of one kind found by a search.
- `<kind>`: a search recognises `he`, `if`, and `ihc` (`*_<kind>_image.ome.tif`, also
  `.ome.tiff`); in the mapping the key is the kind and may be any lowercase token.
  The kind names the element (`sampleid_<id>_image_<kind>`) and the coordinate system
  (`sampleid_<id>_<kind>`).
- The mapping is `aligned_images_kwargs_io = {"<kind>": {"image": path, "alignment":
  path}}`, applied only while the flag is on and replacing the search for that kind.
  `alignment` is optional: omitted, it is searched by name beside the image, and
  absent means unregistered. A named path that does not exist is the
  `FileNotFoundError`.

**2026-11-11, round 3 asked (Fable), awaiting Ben.** What the test writer emits;
whether an unregistered image loads without a message; confirmation of the summary.

**2026-11-11, round 3 settled (Ben agreed to both recommendations and to the
summary).** The test writer's three fields and one exact matrix, with malformed
inputs made by the test; an unregistered image loads with no message.

**2026-11-11, amended by [Project-level loading of xenium samples](16-project-level-loading-of-xenium-samples.md).**
A relative path inside `aligned_images_kwargs_io` resolves against the sample path,
as every relative path flag does. In a `samples.csv` the mapping is a JSON cell, and
the `aligned_images` column may mix directory paths, bools, and empty cells.

## Answer

Resolved 2026-11-11 with Ben over three grilling rounds, after one probe, one
research agent, and a check against 10x's public files. Ben redirected three
recommendations: an image with no alignment file loads (the recommendation refused
it), the affine targets a named coordinate system (the recommendation was `global`),
and no glossary term is added.

- **Discovery.** `aligned_images` is bool or a directory path, `False` by default,
  amending ticket 06's bool-only flag. `True` searches the root of the XOA output,
  not its subdirectories; a directory path searches that directory instead. A search
  recognises three kinds by file name, `*_he_image`, `*_if_image`, and `*_ihc_image`,
  each ending `.ome.tif` or `.ome.tiff`. `aligned_images_kwargs_io` is a mapping
  `{"<kind>": {"image": path, "alignment": path}}` that applies only while the flag
  is on and replaces the search for that kind, as `cells_table_kwargs_io` does; its
  key may be any lowercase token. Two refusals, both the existing
  `FileNotFoundError` at construction: a named path that does not exist, and a flag
  that is on with no image found or pinned.
- **Alignment file.** For a searched image, or a pinned image whose `alignment` is
  omitted, it is the file beside the image named as the image with `.ome.tif` or
  `.ome.tiff` replaced by `alignment.csv` (10x's `<name>_he_image.ome.tif` beside
  `<name>_he_imagealignment.csv`). With none, the image still loads, unregistered and
  with no message. This replaces upstream's silent identity into the coordinate
  system the cells live in.
- **Element label and coordinate systems.** The element is
  `sampleid_<id>_image_<kind>`. It always carries the identity into
  `sampleid_<id>_<kind>`, as AstroPath's H&E and IHC images do; with an alignment
  file it also carries the affine into `sampleid_<id>`, listed first. The xenium
  sample's coordinate system is `sampleid_<id>` and no xenium element maps to
  `global`: the focus image and label images map there by identity, boundaries and
  transcripts by `Scale(1/pixel_size)`. This amends the `global` wording of ticket 09
  and of the map. An unregistered image shares no coordinate system with the cells.
- **Transform.** `Affine(matrix, input_axes=("x", "y"), output_axes=("x", "y"))` with
  the matrix as the file gives it. It maps aligned-image pixels to focus-image
  pixels: on 10x's public `Xenium_FFPE_Human_Breast_Cancer_Rep1` files the matrix
  scale is 1.71252 against a pixel-size ratio of 1.71194. No inversion, unit
  conversion, decomposition, half-pixel correction, or resampling at load; the
  matrix may carry a reflection, as that one does. Explorer's pixel-origin
  convention is not established, and the possible error (at most 1.35 focus-image
  pixels on that file) is documented, not corrected.
- **Read route.** The route ticket 08 decided for the focus image: the levels stored
  in the file, with the axes and channel names read from it (interleaved RGB gives
  `r, g, b`; a channel-first image takes its OME channel names). Upstream's
  `xenium_aligned_image` is never called, so the cell-id encoder stays the only
  upstream call (ticket 11), and aligned images take no parse kwargs, which closes
  ticket 11's handoff. A single-level file loads with its one level; nothing
  computes a pyramid.
- **Raster store.** An aligned image is a raster the store holds (ticket 08). The
  store supplies pixels; the transforms are built from the files on every load, and
  the store's copy is rewritten when it differs, so an image whose alignment file
  has gone loses the affine in the store on the next load. This amends ticket 08's
  "trusts presence" for transforms only.
- **Refusals.** One new exception class for aligned images with three message
  constants: an alignment file that is not a 3 × 3 numeric matrix ending
  `[0, 0, 1]` with an invertible linear part; an image whose axes are neither
  interleaved RGB nor channel-first; two images of one kind found by a search, whose
  message tells the caller to pin. The third is raised when the search runs, the
  first two when the files are read. Asserted with
  `pytest.raises(..., match=<fragment>)`.
- **Test writer.** `XeniumConfig` gains `aligned_images` (a tuple of kinds, empty by
  default; `he` and `ihc` are interleaved RGB `uint8`, `if` is a two-channel,
  channel-first `uint16` with channel names in its OME metadata), `alignment_files`
  (bool, `True`; `False` writes no alignment file), and `aligned_levels` (int, 3; 1
  writes a single level). Files go at the root of the XOA output as
  `<name>_<kind>_image.ome.tif` and `<name>_<kind>_imagealignment.csv`, tiled as the
  focus image is. The image is drawn from the grid rectangles on a grid of its own,
  related to the focus image by one fixed matrix that swaps the axes, scales by 2,
  and translates by whole pixels: off-diagonal terms, a negative determinant, and
  every expected coordinate an integer derived from the config. Following ticket 13,
  each stored level is stamped as the focus image's are, so a recomputed pyramid
  shows by value. Malformed inputs are not writer options: a test overwrites the
  alignment file or adds one image after the writer runs, which widens the hand-edit
  exception ticket 10 made for the identity-mismatch case.
- **Tests,** inside ticket 13's frame. Loader cases, in the rasters class through
  `io.load_xenium` on the `xenium_sample` fixture: a registered image (label, both
  coordinate systems in order, the affine equal to the config's matrix, channel
  names, stored levels by value); the unregistered image (its own coordinate system
  only); the single-level file; the store round trip, and a changed alignment file
  rewriting the store's transform; the two refusals raised at read. Paths cases, on
  the touch-only stub: `True` at the root, a directory, a pin under other names, a
  named missing path, an empty search, two images of one kind. Whether the stub
  gains an option for aligned files or the test touches them is left to the spec.
- **Reuse boundary.** Sidus owns the build. Upstream's discovery is private, lets two
  files of one kind overwrite each other, reads the plane as one task, guesses the
  axes from the array shape, and has no test of its own.
- **Vocabulary and ADR.** No term added: Ben judged "aligned image" and "alignment
  file" specific to xenium and spent once the loader lands, so `CONTEXT.md` is
  untouched. No ADR: the `sampleid_<id>` convention is AstroPath's and predates this
  map.
