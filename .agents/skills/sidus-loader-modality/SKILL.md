---
name: sidus-loader-modality
description: Add or modify Sidus data loaders and modality support. Use when working on Visium, Xenium, AstroPath, path reference classes, LoadProject mappings, loader kwargs, or SpatialData/AnnData loading behavior in the `src/sidus/io/` directory.
---

# Sidus Loader and Modality Work

Use this skill when changing loader behavior or adding modality support. Do not use this skill unless the requested change explicitly affects data loaders or makes changes to the `src/sidus/io/` directory.

## 1. Inspect existing loader patterns

Read the closest existing modality implementation before editing. Check:

- loader modules in `src/sidus/io/loaders/`;
- path classes in `src/sidus/io/paths/`;
- `LOADERS_MAPPING` and `LOADERS_ALLOWED_KWARGS` in `src/sidus/io/sidus_io.py`;
- related tests under `tests/io/loaders/` and `tests/io/paths/`.

## 2. Preserve metadata and naming

- Use standard `sampleid`-based element naming.
- Ensure output tables carry sidus attrs through `update_sidus_attrs()`.
- Preserve expected `datatype_key`, `modality_key`, `merged_key`, and
  `sampleid_key` values.
- Avoid introducing loader-specific naming conventions unless they are mapped
  back into Sidus conventions.

## 3. Update all coordinated locations

A loader or modality change usually requires updates to:

1. loader implementation;
2. path reference class;
3. package exports;
4. loader mappings and allowed kwargs;
5. tests;
6. documentation and examples if public behavior changes.

## 4. Document path assumptions

Path class docs should explain:

- default path derivation;
- which arguments override defaults;
- whether inputs are full paths, directories, or relative filenames;
- external tool output layout assumptions;
- related loader functions and returned data containers.

## 5. Validate behavior

When the seam under test is the public loader, route through each seam.

Prefer tests that check real `sidus`-facing outputs over implementation details:
expected keys, attrs, shapes, path resolution, and clear errors for unsupported
or missing inputs.

- On-disk inputs: loaders and path resolvers are tested against directory trees that the builders in `sidus.testing.io` (`src/sidus/testing/io/`: `_astropath.py`, `_images.py`, `_visium.py`, `_xenium.py`) write into `tmp_path`. A new modality's builder belongs there, exported from the subpackage `__init__`.
- Move or add reusable synthetic test inputs to `src/sidus/testing/_data.py` and builders into `src/sidus/testing/_factories.py`, exported from `sidus.testing`.
- Files under `tests/data` are being phased out: new tests build their inputs with the factories and on-disk builders, and an existing test migrates when its module is touched.