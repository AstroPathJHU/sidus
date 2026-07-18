---
paths:
  - "src/**/*.py"
  - "tests/**/*.py"
  - "scripts/**/*.py"
  - "pyproject.toml"
---

# Python Coding Standards

Apply these rules when editing package source code or Python support scripts for
`sidus`.

## Spatial extent and coordinate-system state

- When code resolves spatial windows from multiple sources, define and preserve
  an explicit precedence contract. Default to `input bbox > element bbox >
  context bbox`; document any deviations clearly.
- For computed fallback extents (`bounds`-style state), choose and document the
  intended scope precedence (`context`-first vs `element`-first) based on
  workflow intent (for example, shared plotting alignment vs local analysis).
- When adding or modifying cached computed spatial properties that depend on
  coordinate systems, include an explicit invalidation policy and ensure
  coordinate-system updates clear stale cached state.
- Prefer implementing cross-element spatial extent orchestration on top-level
  handler/wrapper classes, while keeping type-specific extent computation in
  typed handlers.

## Spatial image transform coordinate conventions

- For xarray/spatial-image raster data, treat coordinate arrays as pixel
  centers unless nearby code explicitly documents edge coordinates.
- When converting a bounding box to an output image domain, preserve the
  convention that `output_origin = physical_min + spacing / 2` represents the
  first output pixel center.
- For tiled transform resampling, distinguish local grid offsets from absolute
  coordinates:
  - tile sampling should use absolute output pixel-center coordinates;
  - input crop/window inference should transform absolute output edge
    coordinates, commonly `output_origin - spacing / 2 + local_edge_offset`.
- Before changing transform math, verify whether helper grids store pixel
  indices, physical offsets, physical centers, or absolute coordinates.
