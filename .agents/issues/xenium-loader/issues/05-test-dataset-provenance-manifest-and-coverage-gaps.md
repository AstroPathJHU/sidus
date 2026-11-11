# Test dataset provenance, manifest, and coverage gaps

Type: research
Status: resolved
Blocked by: None

## Question

What may sidus redistribute from the 10x `Xenium_Prime_Mouse_Ileum_tiny_outs` bundle,
what is the smallest file set a 2.0.0+ reader needs, and which reader branches that
bundle cannot exercise?

Against 10x's own pages and the spatialdata-io repository:

- **License and attribution.** The exact terms 10x publishes the Xenium example
  datasets under (the spatialdata-io data-prep workflow cites CC BY 4.0 and links the
  XOA example-data page), the attribution text 10x asks for, and the download URL and
  checksum of the bundle so the derivation is reproducible.
- **Manifest.** For each file in the bundle, whether any 2.0.0+ reader path touches it;
  the byte size of the minimal set (the probe on 2026-11-04 put it near 1.5 MB against
  34 MB unpacked); and which optional files (`morphology.ome.tif`, the `.csv.gz`
  duplicates, `transcripts.zarr.zip`) could matter to a decision in tickets 06 to 09.
- **Coverage gaps.** The bundle's `polygon_sets/0/cell_index` is the identity, so it
  has no multinucleate cell and no cell without a nucleus; it has no aligned images, no
  protein features, and a single-channel focus directory. For each gap, name which of
  the other tiny bundles spatialdata-io downloads (2.0.0 Breast and Lung 2fov, 4.0.0
  Ovary, Ovary MultiCellSeg, Kidney protein) exercises it, and its size, so ticket 10
  can decide whether a second derived dataset or a synthetic edit of this one is
  needed.
- **Upstream's own fixtures.** How spatialdata-io's committed csv-only fixtures are
  trimmed and attributed, as prior art for a derived dataset in `tests/data`.

The answer feeds ticket 10.

## Answer

Resolved 2026-11-04 by a research agent.

- **License.** CC BY 4.0 is cited by the spatialdata-io data-prep workflow and by its
  `tests/fixtures/ATTRIBUTION.md`, and reported by search summaries of the 10x
  example-data page. The 10x pages themselves returned HTTP 429 and the citation page
  403, so 10x's own attribution wording is unverified; the agent did not work around
  the bot checkpoint. Ticket 10 should either accept the secondary evidence or have a
  human read the 10x page once.
- **Provenance.** Download URL
  `https://cf.10xgenomics.com/samples/xenium/3.0.0/Xenium_Prime_Mouse_Ileum_tiny/Xenium_Prime_Mouse_Ileum_tiny_outs.zip`,
  11,659,254 bytes, local sha256
  `72dc2353825f6049959fa85e3c0617abd2a7cfb1c19531a2bba2d246fa276cd3`; the CDN's
  multipart ETag matches the local file, so the local copy is byte-identical. 10x
  publishes no checksum.
- **Manifest.** The bundle unpacks to 17,946,609 bytes (the map's earlier 34 MB
  misread 512-byte blocks). A 2.0.0+ reader needs eight files totalling 448,265
  bytes: `experiment.xenium`, `cells.zarr.zip`, `cells.parquet`,
  `cell_feature_matrix.h5`, `cell_boundaries.parquet`, `nucleus_boundaries.parquet`,
  `transcripts.parquet`, `morphology_focus/morphology_focus_0000.ome.tif`.
  `morphology.ome.tif` (981,879 bytes) is read only below 2.0.0; the `.csv.gz` files
  and `cell_feature_matrix.tar.gz` only by upstream `main`'s csv-only path, not 0.7.1;
  `transcripts.zarr.zip`, `cell_feature_matrix.zarr.zip`, `analysis.zarr.zip`,
  `analysis.tar.gz`, `aux_outputs.tar.gz`, `analysis_summary.html`, `gene_panel.json`,
  and `metrics_summary.csv` are read by neither.
- **Bundle facts.** `cells.zarr.zip` is zarr v2; `polygon_sets/{0,1}/cell_index` is
  the identity `0..22`; every cell has `nucleus_count` 1 and comes from nuclear
  expansion; both boundary parquets carry `label_id` with 23 unique values; no aligned
  image or alignment csv; one focus file.
- **Coverage gaps.** Upstream's tests never open the Ileum bundle (a TODO says 3.0.0
  tests are missing); its multinucleate test uses the committed csv-only
  `xenium-3.0.0-csv-hex-tiny` fixture (12 cells, 1.4 MB, no `cells.zarr.zip`, no
  parquet), which cannot exercise the zarr path. Protein features: Kidney protein tiny
  (20.9 MB zip), asserted in upstream's tests. Multi-channel focus directory: Breast
  2fov (379 MB zip) is the only one stated. No primary source read states which bundle
  has multinucleate cells with a zarr store, nucleus-free cells, or aligned images;
  Ovary MultiCellSeg tiny (29.9 MB) is an inference only. Remote zips were compared by
  `Content-Length` only.
- **Upstream fixture prior art.** Derived fixtures are trimmed to csv-form outputs plus
  the subset h5 and `experiment.xenium`, with one `ATTRIBUTION.md` in the directory
  above them listing source, author, license, and edits ("No values were altered")
  per fixture; no README or LICENSE beside each fixture.

### Sources

- spatialdata-io data-prep workflow: https://raw.githubusercontent.com/scverse/spatialdata-io/main/.github/workflows/prepare_test_data.yaml
- spatialdata-io tests: https://raw.githubusercontent.com/scverse/spatialdata-io/main/tests/test_xenium.py
- Fixture attribution: https://raw.githubusercontent.com/scverse/spatialdata-io/main/tests/fixtures/ATTRIBUTION.md
- Fixture listings: https://api.github.com/repos/scverse/spatialdata-io/contents/tests/fixtures/xenium-1.0.2-csv-tiny
  and https://api.github.com/repos/scverse/spatialdata-io/contents/tests/fixtures/xenium-3.0.0-csv-hex-tiny
- Fixture history (PR #427): https://api.github.com/repos/scverse/spatialdata-io/commits?path=tests/fixtures
- Installed reader: `.venv/lib/python3.12/site-packages/spatialdata_io/readers/xenium.py`
  and `_constants/_constants.py` (`XeniumKeys`)
- 10x example-data page (not retrievable, HTTP 429): https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/resources/xenium-example-data
- 10x dataset page (not retrievable, HTTP 429): https://www.10xgenomics.com/datasets/xenium-prime-fresh-frozen-mouse-ileum-tiny
- 10x citation page (HTTP 403): https://support.10xgenomics.com/docs/citations
- Bundle HEAD responses: `curl -sI` on the six URLs in the workflow under
  `https://cf.10xgenomics.com/samples/xenium/`
