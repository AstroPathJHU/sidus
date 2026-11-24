# Prototype label palettes over an image

Type: prototype
Status: resolved
Blocked by: 01

## Question

How should labels look by default? Render one labels raster with non-zero ids over its
tissue image with two or three candidate palettes from the prior-art findings (for
example a listed categorical colormap cycled by id, a glasbey-style low-discrepancy
palette, and a seeded random palette), with background `0` transparent and one alpha
for the rest, so Ben reacts to pixels rather than to names. Include one panel where
neighbouring ids are consecutive, since that is where a cycled colormap fails.

The prototype is throwaway and links from this ticket; it does not land in the package.

## Answer

Resolved 2026-11-08 with Ben, reacting to the prototype on the throwaway branch
`prototype/labels-palettes-03` (see Comments for what it renders and the agent's
observations).

- **Default palette: glasbey**, the 256-entry colorcet table. The seam already reaches
  it: `tools._colors` imports colorcet at runtime and `_resolve_colormap` falls through
  to colorcet's registry, where it is `cet_glasbey`, and `ColorCONST.DEFAULT_FALLBACK_CMAP`
  is already `cet_glasbey_dark` for shapes. No new import; colorcet is still undeclared in
  `pyproject.toml` and arrives through holoviews/datashader.
- **Default alpha: 0.5**, one scalar across every labeled pixel.
- **Id-to-colour mapping: modular on the raw id**, `(id - 1) % 256`, so an id keeps its
  colour across samples, crops, and shows. Rank-among-present-ids is rejected.
- **Unlabeled pixels (id 0) transparent**, as rendered.
- **Gap assumption, this version.** The default is judged with the 1 px unlabeled gap a
  segmenter leaves between cells; touching cells with no gap are not a case this version
  must read well on. Boundary outlines remain out of scope on the map.

## Comments

**2026-11-08, prototype built, awaiting Ben's reaction.** The prototype lives on the
throwaway branch `prototype/labels-palettes-03` (commit `6444be4`, never merged) at
`.agents/issues/labels-rendering/prototypes/03-label-palettes/`: the script plus the
three figures it writes. Regenerate from the repo root with
`uv run python <script> out.png`.

What it renders: a synthetic segmentation (Voronoi cells, about 12 px, clipped to
tissue, with 1 px unlabeled gaps between cells) over a 400 px crop of the Visium H&E
fixture image, and the same labels over an inverted grey of that crop standing in for a
dark-floor fluorescence channel. Unlabeled pixels (id 0) are transparent; one alpha
covers every labeled pixel; the table is indexed modularly on the raw id, so an id
keeps its colour across samples. Figures: `label_palettes.png` (overview, 775 cells),
`label_palettes_zoom.png` (120 px window, 115 cells), `label_palettes_alpha.png`
(glasbey at alpha 0.4, 0.7, 1.0, the three prior-art defaults).

Candidates, rows top to bottom, with the dependency each would need:

| Palette | Entries | Dependency |
|---|---|---|
| matplotlib `tab20`, cycled | 20 | matplotlib only |
| scanpy `default_102`, cycled | 102 | scanpy, direct |
| colorcet `glasbey`, cycled | 256 | colorcet, transitive via datashader only |
| seeded random RGB (`default_rng(42)`) | per id | numpy only |

Agent's observations from the pixels, to react against, not a decision:

- `tab20` is the only candidate whose consecutive-id column looks different from its
  shuffled column: adjacent cells land on the light/dark pair of one hue and the
  20-cycle visibly repeats. The 102- and 256-entry tables are already effectively
  random at neighbour scale, and the seeded random table shows the occasional
  near-identical adjacent pair that glasbey is built to avoid.
- Over H&E at alpha 0.6 the dark saturated members of `default_102` (navy, maroon)
  hide the tissue under them; glasbey's few near-grey members vanish into it.
- Over the dark floor the pastel members of every table dominate; glasbey and random
  keep the widest spread there.
- Alpha: 0.4 keeps the tissue legible but muddies every colour over H&E; 0.7 keeps
  both readable; 1.0 hides the tissue entirely, so an opaque default only makes sense
  when no image is drawn.
- The 1 px unlabeled gaps carry most of the cell-boundary legibility. Real segmenters
  do not always leave them; a touching-cells panel is a possible follow-up.
- Artifact: the black blobs in the fluorescence-style column are inverted glass, not
  real signal.

Questions for Ben:

1. Which palette reads best over H&E, and over the dark floor? Same answer for both?
2. Alpha default: 0.4, 0.7, or 1.0?
3. Is modular-on-raw-id (an id keeps its colour across samples and crops) the mapping
   you want, or is rank-among-present-ids acceptable?
4. Does the default need to hold up when cells touch with no unlabeled gap, or is the
   gap a fair assumption for the segmenters sidus loads?
