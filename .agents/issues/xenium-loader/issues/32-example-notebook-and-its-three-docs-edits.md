# 32: The example notebook and its three docs edits

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its section "Public
documentation facts" holds the decisions this ticket implements, and "Further Notes" holds
the manual steps and what done means. Ticket numbers below 18 that the spec cites are the
map's decision tickets; decision ticket 17 holds the notebook's content in full, and
decision ticket 05 the dataset's download URL and checksum.

## What to build

The xenium technology-focus notebook is rewritten as a loading notebook a reader can run top
to bottom on a public dataset, titled "Loading and Plotting Xenium Data". Its label, landing
card, and toctree entry stay. The Sphinx build does not execute notebooks, so it is run once
and committed with its outputs.

**Two manual steps for Ben.**

- Before the ticket starts: a copy of the public 10x tiny Ileum output sits unpacked at
  `~/data.dir/ileum/spatial_rna/`, with no raster store in it yet.
- Before the ticket closes: Ben checks the attribution wording against 10x's dataset page
  and looks at the plots. 10x's pages returned HTTP 429 to every agent, so the licence
  stands on secondary evidence until he reads the page.

**What the notebook loads.** The Ileum output with the sample id `ileum` and the sample path
`~/data.dir/ileum`. A markdown cell gives the download URL, names the dataset, credits 10x
Genomics, links the dataset page, and states the licence. No cell downloads.

**Sections, in order.**

1. Title and a short intro with the tip list the loading tutorial uses.
2. Getting the data: the URL, where to unpack it, the attribution and licence.
3. Loading a sample: the default load, printed, with prose naming the three default elements
   and the `sampleid_<id>_<label>` names, and one sentence on `spatial_rna` for an XOA
   output kept elsewhere.
4. Loading more elements: a second load turning on nucleus boundaries, transcripts, and both
   label images, printed.
5. The raster store: what the first load wrote and where, the read-back on the next load, a
   `raster_store=False` cell, the path form in prose, and a note that a stale store is
   deleted by hand. No timings.
6. Plotting what was loaded, on the second load's object.
7. Aligned images, in one prose paragraph with no code.
8. Loading a project, in one closing sentence linking the loading tutorial and the
   `samples.csv` page.

**Plots.** Sidus static plotting only: the focus image; cell boundaries coloured by a gene
and by an obs column; nucleus boundaries coloured by the same table column; transcripts
plain and by `feature_name`; one bbox crop, with a sentence that a bbox is in the sample's
pixel units. Label images are loaded and printed, not drawn. The gene, the obs column, and
the bbox are picked here from what shows well on 23 cells.

**Stays out.** Circles, the z-stack, Explorer imports, `h5ad_file`, `merge_tables`, any plot
on a non-default table form, autoreload magics, private paths or gene names, the old
backing-store wording, and any mention of or comparison with upstream's reader.

**Output hygiene.** The committed outputs carry no warning or stderr text. A cell that warns
is changed, not filtered: the bbox avoids the focus image's all-zero corner, where the image
colour transform warns.

**Prose.** "Xenium Onboard Analysis (XOA) output" once and "XOA output" after; "raster
store" for the zarr. Keywords appear in single backticks linking `load_xenium`. No new
glossary term.

**Three edits outside the notebook, and no others.** One markdown sentence in the core
loading tutorial pointing to this notebook. The public `spatial_rna` glossary entry widened
to name the XOA output beside Space Ranger. The new URLs in the external references
definitions.

**Docstring check.** The notebook leaves the stripped output, the two cells-table and
aligned-image mappings, `labels_models_kwargs`, and `gex_only` to the `load_xenium`
docstring. Read the `load_xenium` and paths class docstrings against the spec's list of
facts they must state, and fill any gap here.

**Release note.** The repository has no changelog. Draft the release-note text in this
ticket's completion comment for Ben to paste into the release: the removed keywords
(`create_image_backing`, `imread_kwargs`, `image_models_kwargs`), and that a raster store
written by an earlier sidus is deleted by hand when sidus changes how it builds a raster.

## Blocked by

- 21: Cell and nucleus boundaries.
- 22: The focus image from its stored pyramid levels.
- 23: Multi-channel and XOA 4 focus layouts.
- 24: Cells and nucleus label images.
- 25: The raster store.
- 26: Transcripts.
- 27: The cells table from its three files.
- 28: The cells table from any subset of its files, and non-gene features.
- 29: Aligned images are found and pinned.
- 30: Aligned images load, registered or unregistered.
- 31: A project of xenium samples from `samples.csv`.

The notebook shows or links what each of them lands, and decision ticket 17 placed it last,
behind every loader ticket.

## Prior art

The Visium and AstroPath technology-focus notebooks for structure and tone. The core loading
tutorial for the intro's tip list and the home-relative data path convention.

## Acceptance criteria

- [ ] Ben has placed the Ileum copy, and the notebook's first run starts on a copy with no
      raster store
- [ ] The notebook runs top to bottom from a fresh kernel
- [ ] Its committed outputs carry no warning or stderr text
- [ ] It has the eight sections in order, the plots listed, and nothing from the stays-out
      list
- [ ] The data cell names the dataset, credits 10x Genomics, links the dataset page, states
      the licence, and downloads nothing
- [ ] It passes the `create-example-notebook` checklist
- [ ] The core loading tutorial points to it, the `spatial_rna` glossary entry names the XOA
      output, and the new URLs are in the external references definitions; nothing else
      outside the notebook is edited
- [ ] The `load_xenium` and paths class docstrings state every fact the spec lists for them
- [ ] The release-note text is in this ticket's completion comment
- [ ] Ben has checked the attribution wording and the plots
- [ ] No docs build is run

## Skills

create-example-notebook, sidus-documentation
