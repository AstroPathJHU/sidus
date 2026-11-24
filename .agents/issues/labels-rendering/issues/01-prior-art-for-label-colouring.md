# Prior art for default label colouring

Type: research
Status: resolved
Blocked by: None

## Question

How do the established spatial-omics viewers colour segmentation labels by default,
and what override forms do they accept? Read the primary sources for spatialdata-plot's
labels rendering, napari's labels layer, and squidpy's segmentation plotting, and
report for each: the default palette (named colormap, generated low-discrepancy palette
such as glasbey, or random with a seed), how a label id maps to a colour (modular
index, hash, or explicit table), how background `0` is treated, how alpha is applied,
what the user may pass to override (colormap name, list of colours, id-to-colour
mapping), and how multiscale levels choose a rendering scale. Note which of these
depend on a library sidus does not already require.

Deliver a comparison table and a short note on which defaults the three agree on, so
the palette prototype and the colouring decision start from what analysts already
expect rather than from a blank page.

## Answer

Resolved 2026-11-04 by a research subagent. Versions read: spatialdata-plot 0.4.3,
napari 0.10.0, squidpy 1.8.4, scikit-image 0.26.0; none of the three is installed in
the sidus environment.

Gist, for the palette prototype and the colouring decision that wait on it:

- **All three agree** that label `0` is background and always transparent, that labels
  must be integer, that alpha is one scalar on the whole layer and never per label, and
  that an outline is an optional erosion or contour ring, off by default.
- **The no-colour default is where they disagree.** spatialdata-plot draws seeded
  uniform random RGB per instance (`default_rng(42)`, no perceptual spacing); napari
  cycles a deterministic 49-colour low-discrepancy palette generated in CIE-LAB,
  indexed `(id - 1) % 49 + 1` on the raw id; squidpy fills every cell opaque black and
  expects a colour column. None uses a named matplotlib colormap, glasbey, or a hash.
- **Id-to-colour mapping.** napari is modular on the raw id, so the same id keeps its
  colour across samples; the scverse tools map by rank through an explicit instance
  table, so colour depends on which ids are present.
- **Override forms differ per tool.** Only napari takes an id-keyed mapping; only
  spatialdata-plot takes a category-keyed mapping and a literal fill colour; only
  squidpy reads a colormap name as a categorical palette; spatialdata-plot's string
  palette is a one-entry colour list despite its docstring.
- **Default opacity** is 0.4, 0.7, and 1.0 respectively.
- **Multiscale.** spatialdata-plot and napari both pick the coarsest level that still
  meets the canvas or viewport pixel budget, which matches the rule sidus already
  carries for images.
- **Dependencies.** scanpy's `default_20/28/102` palettes are a direct sidus dependency.
  scikit-image's `label2rgb`, `map_array`, and `lab2rgb` reach sidus only transitively
  through spatialdata; colorcet's glasbey only transitively through datashader; napari's
  generator is not importable. A default that needs none of these is a matplotlib
  listed colormap or a palette generated in-package.

### Sources

spatialdata-plot (0.4.3; `main` at tag `v0.4.3`)

- `render_labels` signature and docstring: https://github.com/scverse/spatialdata-plot/blob/main/src/spatialdata_plot/pl/basic.py
- `_render_labels` (instance-id alignment, `groups` zeroing, fill/outline alpha cases): https://github.com/scverse/spatialdata-plot/blob/main/src/spatialdata_plot/pl/render.py
- `_map_color_seg` Cases A-D, `_get_colors_for_categorical_obs`, `_default_categorical_palette`, `_get_categorical_color_mapping`, `_prepare_cmap_norm`: https://github.com/scverse/spatialdata-plot/blob/main/src/spatialdata_plot/pl/_color.py
- `_check_fill_alpha` (0.4 default), `_check_cmap_palette_groups`: https://github.com/scverse/spatialdata-plot/blob/main/src/spatialdata_plot/pl/_validate.py
- `_multiscale_to_spatial_image`: https://github.com/scverse/spatialdata-plot/blob/main/src/spatialdata_plot/pl/utils.py
- `Color` (`"default"` -> lightgray): https://github.com/scverse/spatialdata-plot/blob/main/src/spatialdata_plot/pl/render_params.py
- scanpy palette import shim: https://github.com/scverse/spatialdata-plot/blob/main/src/spatialdata_plot/pl/_scanpy_compat.py
- declared dependencies: https://github.com/scverse/spatialdata-plot/blob/main/pyproject.toml
- (the API doc page for `PlotAccessor.render_labels` returned 404 on the read date; the docstring above is the primary text)

napari (0.10.0; `main` at tag `v0.10.0`)

- `Labels` API page: https://napari.org/stable/api/napari.layers.Labels.html
- `Labels` constructor, `_set_colormap`, `_is_default_colors`, `_ensure_int_labels`, `new_colormap`, `contour`: https://github.com/napari/napari/blob/main/src/napari/layers/labels/labels.py
- `LabelColormapBase`, `CyclicLabelColormap`, `DirectLabelColormap`, `_normalize_label_colormap`: https://github.com/napari/napari/blob/main/src/napari/utils/colormaps/colormap.py
- `label_colormap`, `_color_random`, `_low_discrepancy`, `low_discrepancy_image`, `shuffle_and_extend_colormap`, `direct_colormap`: https://github.com/napari/napari/blob/main/src/napari/utils/colormaps/colormap_utils.py
- `zero_preserving_modulo_numpy`, `minimum_dtype_for_labels`: https://github.com/napari/napari/blob/main/src/napari/utils/colormaps/_accelerated_cmap.py
- multiscale level selection `_update_level_and_corners`, `locked_data_level`: https://github.com/napari/napari/blob/main/src/napari/layers/_scalar_field/scalar_field.py

squidpy (1.8.4; `main` at tag `v1.8.4`)

- `spatial_segment` API page: https://squidpy.readthedocs.io/en/stable/api/squidpy.pl.spatial_segment.html
- `spatial_segment`, `_spatial_plot`: https://github.com/scverse/squidpy/blob/main/src/squidpy/pl/_spatial.py
- `_get_segment`, `_get_scalefactor_size`, `_set_color_source_vec`, `_map_color_seg`, `_prepare_args_plot`, `_prepare_params_plot`, `_plot_segment`: https://github.com/scverse/squidpy/blob/main/src/squidpy/pl/_spatial_utils.py
- `_get_palette`, `_maybe_set_colors`: https://github.com/scverse/squidpy/blob/main/src/squidpy/pl/_color_utils.py
- declared dependencies (`scikit-image>=0.26`, `scanpy>=1.9.3`): https://github.com/scverse/squidpy/blob/main/pyproject.toml

scikit-image (0.26.0, installed in the research worktree venv)

- `label2rgb` / `_match_label_with_color` rank-cycle rule: https://github.com/scikit-image/scikit-image/blob/main/skimage/color/colorlabel.py
- `label2rgb` docs: https://scikit-image.org/docs/stable/api/skimage.color.html#skimage.color.label2rgb

matplotlib

- `to_hex(keep_alpha=False)` default: https://matplotlib.org/stable/api/_as_gen/matplotlib.colors.to_hex.html

PyPI release metadata (versions and dates): https://pypi.org/pypi/spatialdata-plot/json,
https://pypi.org/pypi/napari/json, https://pypi.org/pypi/squidpy/json

## Comments

**2026-11-08, from [Prototype label palettes over an image](03-prototype-label-palettes-over-an-image.md).**
The dependency note above holds for declarations only: colorcet is undeclared in
`pyproject.toml`, but `tools._colors` already imports it at runtime and resolves
colormap names through its registry, and the shapes fallback is `cet_glasbey_dark`.
Glasbey is therefore reachable without a new import.
