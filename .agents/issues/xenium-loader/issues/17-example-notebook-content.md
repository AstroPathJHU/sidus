# Example notebook content

Type: grilling
Status: resolved
Blocked by: 14, 15, 16

## Question

What does the xenium example notebook under `docs/pkg_examples_tutorials` show once
the loader lands, and what does it load?

Today it loads from a private path and describes the raster store under its old name
and flag. Decide, under `create-example-notebook`:

- **What it demonstrates.** The default load (table, `cells_boundaries`, focus image);
  turning on labels and transcripts; the `raster_store` round trip and when to
  delete a stale store after a sidus raster change; load-what-is-there on a stripped
  output; the `labels_models_kwargs` override; aligned images once ticket 15 has
  decided them; project loading once ticket 16 has.
- **What it loads.** No data is committed by this effort, so whether the notebook
  loads the public 10x tiny Ileum output by download, the synthetic
  `create_xenium_sample` output, or a path the reader supplies; and how the Sphinx
  build (which executes notebooks) is kept from needing a network or a private path.
- **What it must not show.** Anything the map ruled out of scope (circles, the
  z-stack, Explorer imports).

The recommendation in play is that the notebook runs on the synthetic writer's
output so the docs build is self-contained, with one markdown cell pointing at the
public 10x output for a real-data run.

## Comments

**2026-11-19, round 1 asked (Fable), nothing settled yet.** Facts gathered for the
round, so a resumed session need not re-read them. Sources: `docs/conf.py`, the
notebooks under `docs/pkg_examples_tutorials`, `pyproject.toml`, and tickets 05, 14,
15, and 16.

- **The build does not execute notebooks.** `docs/conf.py` sets
  `nb_execution_mode = "off"`, so the outputs stored in the `.ipynb` are what the docs
  show, and nothing in `pyproject.toml` or a CI workflow runs a notebook. The
  question's premise ("the Sphinx build (which executes notebooks)") is wrong: the
  build needs no network and no data whatever the notebook loads. The recommendation
  in play (the synthetic output, for a self-contained build) rested on that premise.
- **Tutorial data convention.** Every other notebook loads from a home-relative path
  the reader supplies (`~/data.dir/emory_pt16`, `~/astropath_samples/wsi01/M21_1`).
  None downloads data and none imports `sidus.testing`, though the API reference
  index lists that package. On Ben's machine `~/data.dir` is a symlink to a network
  share.
- **The notebook today.** `technology_focus/xenium.ipynb`, 2 MB, label `(xenium)=`,
  titled "Testing with Xenium Data", with no prose beyond the title and one code
  comment. It loads `E:/immune_receptor_project/xenium/biopsies` with every element
  on, draws the focus image and `cells_boundaries` plain and coloured by `CD74` and
  `lightchain_5`, crops by three bboxes, and ends on a spatialdata-plot
  `render_images` call; spatialdata-plot is not a sidus dependency. It uses
  `%autoreload` and the old `<id>_rna` and `<id>_morphology_focus` names. Its landing
  card reads "Loading and Plotting Xenium Data" and has no image.
- **`core/loading_data.ipynb`** covers Visium and AstroPath sample and project loads;
  xenium is absent from it.
- **Candidate data.** The 10x tiny Ileum output: an 11.7 MB zip on the CDN (URL and
  sha256 on ticket 05), CC BY 4.0 on secondary evidence, 23 cells, 1985 transcripts of
  which 1181 are unassigned, one DAPI channel at 3522 × 5789 px with an all-zero
  corner, no aligned image. The synthetic writer's default: 8 grid-rectangle cells,
  512 × 768 px, 6 genes. 10x's `Xenium_FFPE_Human_Breast_Cancer_Rep1` carries an
  aligned H&E of 1.43 GB.
- **What draws on the default contract** (ticket 14's probe, on the same Ileum
  output): `cells_boundaries` and `nucleus_boundaries` colour by an obs column or a
  gene with no extra argument; transcripts draw plain and by `feature_name`; a bbox
  crops in the sample's pixel units. Drawing label images is the labels-rendering
  map's, with open defects. The image colour transform warns on an all-zero crop.
- **The raster store writes into what it loads.** A default load writes
  `spatial_data.zarr` into the XOA output, so running the notebook changes the
  reader's copy of the data.
- **Docs glossary.** `docs/design/schema/data_structure_diagram.rst` defines
  `sample_path`, `project_path`, `samples_csv_path`, and `spatial_rna`; no xenium
  keyword is a `{term}`.

Round 1 asks: what the notebook loads now that the build is known not to execute it;
the notebook's job and title; which loader behaviours get an executed cell; which
plots; what stays out. Waiting on what it loads: aligned images, the project load,
where the data sits, and who runs the notebook and when.

**2026-11-19, round 1 answered (Ben): all five recommendations accepted as asked.**

- **What it loads.** The public 10x tiny Ileum output, from a path the reader
  supplies, with a markdown cell giving the download URL and no download cell.
  Notebook execution stays off in the build. The synthetic writer's output, a full
  public output, and the private biopsies data are all declined.
- **Job and title.** A loading notebook with no analysis section. The title becomes
  the landing card's text, "Loading and Plotting Xenium Data"; the `(xenium)=` label
  and the card stay, with no image added. `core/loading_data.ipynb` gains one
  markdown sentence pointing to it, the only edit outside the xenium notebook.
- **Executed loader behaviours.** The default load with the `SpatialData` printed and
  prose naming the three default elements and the `sampleid_<id>_<label>` names; a
  second load turning on `nucleus_boundaries`, `transcripts`, and both label images,
  printed; the raster store (what the first load wrote and where, the read-back on
  the next load, a `raster_store=False` cell, the path form in prose, and a note that
  a stale store is deleted by hand). The stripped output, `cells_table_kwargs_io`,
  `labels_models_kwargs`, and `gex_only` are left to the `load_xenium` docstring. No
  timings.
- **Plots.** Sidus static plotting only: the focus image; `cells_boundaries` coloured
  by a gene and by an obs column; `nucleus_boundaries` coloured by the same table
  column; transcripts plain and by `feature_name`; one bbox crop with a sentence that
  a bbox is in the sample's pixel units. Label images are loaded and printed, not
  drawn.
- **Stays out.** Circles, the z-stack, Explorer imports, `h5ad_file`, `merge_tables`,
  any plot on a non-default table form, `%autoreload`, private paths or gene names,
  and the old `create_image_backing` wording. Committed outputs carry no warning or
  stderr text; a cell that warns is changed, not filtered.

**2026-11-19, round 2 asked (Fable).** Facts added for the round:

- **Where the XOA output sits.** Ticket 11 keeps `spatial_rna` (default
  `sample_path/spatial_rna`) as the folder holding the XOA output, and the raster
  store resolves inside it. The 10x zip unpacks loose, with no containing folder, so
  a reader unpacks it into the folder the notebook names.
- **Running a notebook.** `pyproject.toml` has a `jupyter` extra (`jupyter`,
  `ipykernel`), so the notebook can be executed from the command line once the
  loader runs and the data is in place.
- **The public `spatial_rna` term.** `docs/design/schema/data_structure_diagram.rst`
  defines it under "Visium specific sample Level Terms" as the Space Ranger output
  path. The xenium paths class docstring already links that term, so the link lands
  on a Visium-only definition. The data organization page does not mention xenium.

Round 2 asks: the layout and path the load cell reads; aligned images; the project
load; attribution for the plotted 10x data; who runs the notebook, when, and what
"done" is; the prose vocabulary and the `spatial_rna` glossary entry.

**2026-11-19, round 2 answered (Ben): all six recommendations accepted as asked.**

- **Layout and path.** The data-organization layout: the reader unpacks the zip into
  `~/data.dir/ileum/spatial_rna/` and the cell is
  `io.load_xenium(sampleid="ileum", sample_path="~/data.dir/ileum")`. One prose
  sentence names `spatial_rna=` for an XOA output kept elsewhere; no second executed
  load shows it. The root is `~/data.dir`, as the Visium and core notebooks use; on
  Ben's machine that is a copy on the network share, and the copy in `~/code/data`
  stays the probes' reference.
- **Aligned images.** One short prose paragraph and no code: `aligned_images=True`
  picks up the H&E, IF, and IHC OME-TIFFs found in the XOA output, the element is
  `sampleid_<id>_image_<kind>`, and `load_xenium` is linked for the rest.
- **Project load.** No executed project load. One closing sentence says a xenium
  sample loads through `load_project` with `modality="xenium"` and that the loader's
  keywords are `samples.csv` columns, linking the loading tutorial and the
  `samples.csv` page.
- **Attribution.** The markdown cell that gives the download URL names the dataset,
  credits 10x Genomics, links the dataset page, and states the licence. Ben checks
  the wording against 10x's page before the notebook is committed. The new URLs go
  into `docs/defs/external_refs.txt`. Ticket 10's "no attribution file" stands.
- **Who, when, done.** One build ticket, last in line and blocked by every loader
  ticket. The agent writes and executes the notebook; Ben puts the Ileum copy at the
  notebook's path beforehand and looks at the plots before it closes. Done means it
  runs top to bottom from a fresh kernel on a copy with no raster store yet, its
  outputs carry no warning or stderr text, and it passes the
  `create-example-notebook` checklist. No docs build is part of it.
- **Vocabulary.** The prose says "Xenium Onboard Analysis (XOA) output" once and "XOA
  output" after, and "raster store" for the zarr. Keywords appear in single backticks
  with a link to `load_xenium`; no new `{term}` is added. The public `spatial_rna`
  glossary entry is widened to name the XOA output beside Space Ranger, the second
  edit outside the notebook. No xenium section is added to the data organization
  page.

**2026-11-19, round 3 asked (Fable) and answered (Ben): both recommendations
accepted as asked.** The map's destination gains "its example notebook", with one
standing note for `to-spec` listing the docs work this ticket decides. The section
order is the one in the answer below, and the gene, the obs column, and the bbox are
picked when the notebook is built.

## Answer

Resolved 2026-11-19 with Ben over three grilling rounds; he accepted every
recommendation as asked. The question's premise was wrong, and the recommendation it
carried was dropped: the Sphinx build does not execute notebooks
(`nb_execution_mode = "off"` in `docs/conf.py`), so the build is self-contained
whatever the notebook loads, and the synthetic output had no other reason behind it.

- **Execution.** Stays off. Nothing is added to the build or to CI to run the
  notebook; it is run once and committed with its outputs.
- **What it loads.** The public 10x tiny Ileum output
  (`Xenium_Prime_Mouse_Ileum_tiny_outs`, XOA 3.0.0) from a path the reader supplies,
  in the data-organization layout: unpacked into `~/data.dir/ileum/spatial_rna/` and
  loaded with `io.load_xenium(sampleid="ileum", sample_path="~/data.dir/ileum")`. A
  markdown cell gives the download URL; no cell downloads. One prose sentence names
  `spatial_rna=` for an XOA output kept elsewhere. Declined: the synthetic writer's
  output (it would bring `sidus.testing` into a user tutorial and show grid
  rectangles), a full public output (gigabytes), and the private biopsies data (a
  reader cannot re-run it).
- **Job and title.** A loading notebook with enough plotting to show what each
  element is, and no analysis section. The title is the landing card's text,
  "Loading and Plotting Xenium Data"; the `(xenium)=` label, the card, and the
  toctree entry stay, and the card gains no image.
- **Sections, in order.**
  1. Title and a two or three sentence intro with the "in this tutorial" tip list
     the loading tutorial uses. It neither mentions nor compares with
     `spatialdata_io`.
  2. Getting the data: the download URL, where to unpack it, the attribution and
     licence.
  3. Loading a sample: the default load, printed, with prose naming the three
     default elements and the `sampleid_<id>_<label>` names, and the `spatial_rna=`
     sentence.
  4. Loading more elements: a second load turning on `nucleus_boundaries`,
     `transcripts`, and both label images, printed.
  5. The raster store: what the first load wrote and where, the read-back on the
     next load, a `raster_store=False` cell for a read-only output, the path form in
     prose, and a note that a stale store is deleted by hand because the loader
     trusts what it finds. No timings.
  6. Plotting what was loaded, on the second load's object.
  7. Aligned images, in prose.
  8. Loading a project, one closing sentence.
- **Plots.** Sidus static plotting only, with no `hv_plot` and no spatialdata-plot:
  the focus image; `cells_boundaries` coloured by a gene and by an obs column;
  `nucleus_boundaries` coloured by the same table column; transcripts plain and by
  `feature_name`; one bbox crop, with a sentence that a bbox is in the sample's pixel
  units and not microns. Label images are loaded and printed but not drawn; drawing
  them is the labels-rendering map's.
- **Aligned images.** One short paragraph and no code, since the Ileum output has
  none: `aligned_images=True` picks up the H&E, IF, and IHC OME-TIFFs found in the
  XOA output, the element is `sampleid_<id>_image_<kind>`, and `load_xenium` is
  linked for the rest. This answers what ticket 15 handed here.
- **Project load.** No executed project load. The closing sentence says a xenium
  sample loads through `load_project` with `modality="xenium"` and that the loader's
  keywords are `samples.csv` columns, linking the loading tutorial and the
  `samples.csv` page. This answers what ticket 16 handed here.
- **Left to the `load_xenium` docstring.** Load-what-is-there on a stripped output,
  `cells_table_kwargs_io`, `labels_models_kwargs`, and `gex_only`.
- **Stays out.** Circles, the z-stack, Explorer imports, `h5ad_file`,
  `merge_tables`, any plot on a non-default table form, `%autoreload`, private paths
  or gene names, and the old `create_image_backing` wording.
- **Output hygiene.** The committed outputs carry no warning or stderr text. A cell
  that warns is changed, not filtered: the bbox avoids the focus image's all-zero
  corner, where the image colour transform warns.
- **Attribution.** The markdown cell that gives the download URL names the dataset,
  credits 10x Genomics, links the dataset page, and states the licence. Ben checks
  that wording against 10x's page before the notebook is committed, because 10x's
  pages returned HTTP 429 to the agent and CC BY 4.0 stands on secondary evidence
  (ticket 05). Ticket 10's "no attribution file" stands: figures drawn from the data
  are committed, the data is not.
- **Prose vocabulary.** "Xenium Onboard Analysis (XOA) output" once and "XOA output"
  after; "raster store" for the zarr. Keywords appear in single backticks with a
  link to `load_xenium`. No new `{term}` is added.
- **Edits outside the notebook.** Three, and no others: one markdown sentence in
  `core/loading_data.ipynb` pointing to the xenium notebook; the public `spatial_rna`
  entry in `docs/design/schema/data_structure_diagram.rst` widened to name the XOA
  output beside Space Ranger, since the xenium paths docstring already links it; the
  new URLs in `docs/defs/external_refs.txt`. No xenium section is added to the data
  organization page.
- **Build.** One build ticket, last in line and blocked by every loader ticket. The
  agent writes and executes the notebook. Ben has two manual steps: putting a copy
  of the Ileum output at `~/data.dir/ileum/spatial_rna/` beforehand (on his machine
  `~/data.dir` is a network share; the copy in `~/code/data` stays the probes'
  reference), and looking at the plots before the ticket closes. Done means the
  notebook runs top to bottom from a fresh kernel on a copy with no raster store
  yet, its outputs carry no warning or stderr text, and it passes the
  `create-example-notebook` checklist. No docs build is part of it.
- **Left to the build.** The gene, the obs column, and the bbox, picked from what
  shows well on 23 cells.
- **Map.** The destination gains "its example notebook", and one standing note
  hands the docs work above to `to-spec`.
- **Vocabulary.** No glossary term and no ADR.
