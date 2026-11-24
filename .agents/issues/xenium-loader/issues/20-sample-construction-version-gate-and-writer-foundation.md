# 20: Sample construction, the version gate, and the writer's foundation

**Status:** ready-for-agent

## Parent

The xenium-loader spec, `spec.md` in this feature directory. Its sections "Supported
versions and the version gate", "Reuse boundary", "Coordinate systems", and "Test builders"
hold the decisions this ticket implements, and "Testing Decisions" names the fixture and the
version tests. Ticket numbers below 18 that the spec cites are the map's decision tickets.

## What to build

The first complete path through every layer: a test writes an XOA output with
`create_xenium_sample`, `io.load_xenium` constructs the sample and runs the version gate,
and a `SpatialData` comes back. With every element flag off it is empty; the element tickets
fill it.

**The sample class is replaced.** The old element-loading body goes, along with its
version-comparison helper, every private upstream import, and spatialdata's private
transformation helper. The xenium constants lose what only that body read, the five element
labels included.

**Constructing the sample is where path and version refusals happen.** The constructor
builds the paths, parses the manifest, and reads the XOA version once: a xeniumranger
rerun's entry first, then the original run's analysis software version. Sidus parses 10x's
`xenium-<version>` form itself.

- A version that is missing or does not parse raises the XOA output error.
- A version below 2.0.0 raises the same error class, naming the version and the floor.
- A version above major 4 emits one sidus warning per load and the load continues as the
  newest known layout.

The load method only reads. The sample also exposes what every element ticket needs: the
sample's coordinate system `sampleid_<id>` and the `Scale(1/pixel_size)` into it, the pixel
size read from the manifest.

**The test writer's foundation.** `XeniumConfig` and `create_xenium_sample` join the on-disk
builders. In this ticket the writer:

- writes the sample tree and the manifest, stamping the pixel size and the two version
  entries raw (`None` omits the key);
- lays out the deterministic grid every later file is drawn from: cells as rectangles in
  pixel space, each with a smaller nucleus rectangle inside;
- generates the cell ids once as `uint32` pairs, with their strings derived through
  upstream's public encoder, so every file a later ticket writes agrees by construction.

Static defaults sit in a `XeniumData` namespace beside `VisiumData`.

**The fixture.** A per-test `xenium_sample` fixture on `tmp_path` in a new conftest for the
io tests. Its optional indirect parameter is a mapping of `XeniumConfig` overrides, empty by
default. It returns the sample path and the test calls `io.load_xenium` itself.

The default-on elements are the table, the cell boundaries, and the focus image. Until the
tickets that write their files land, a loader test turns off the ones the writer does not
yet produce.

## Blocked by

- 19: The paths class resolves the new keyword surface. The constructor builds on its
  resolved manifest path and its `Path | None` attributes.

## Prior art

`AstroPathConfig` and `create_astropath_sample`: a config dataclass and a builder that
writes a sample tree and returns the sample path. The OME-Zarr read error for one exception
class holding a message constant per condition. The deprecation tests for asserting a sidus
warning with `caplog` on the sidus logger.

## Acceptance criteria

- [ ] `io.load_xenium` on a written XOA output with every element flag off returns an empty
      `SpatialData`
- [ ] A missing or unparsable XOA version raises the XOA output error at construction
- [ ] An XOA version below 2.0.0 raises the same class with a message naming the version and
      the floor
- [ ] An XOA version above major 4 logs one notice on the sidus logger and the load succeeds
- [ ] A rerun entry decides the version when both entries are present
- [ ] The XOA output error is one `SidusValueError` subclass with a message constant per
      condition, re-exported from the public exceptions package; the notice text sits in the
      warning constants
- [ ] The loader module holds no private upstream import and never calls upstream's xenium
      reader
- [ ] `XeniumConfig` and `create_xenium_sample` are exported with the other on-disk builders,
      and the module docstring names the XOA version whose layout the writer mirrors
- [ ] The `xenium_sample` fixture takes `XeniumConfig` overrides by indirection and returns
      the sample path
- [ ] The version tests sit in a new loader test module beside the Visium and AstroPath
      ones, go through `io.load_xenium`, and match each error on a short message fragment
- [ ] No test asserts an empty log
- [ ] The docstrings of `load_xenium` and the sample class state the supported XOA range

## Skills

sidus-loader-modality, sidus-dataflow-management, sidus-pytest-conventions,
sidus-documentation, tdd, sidus-exceptions, codebase-design
