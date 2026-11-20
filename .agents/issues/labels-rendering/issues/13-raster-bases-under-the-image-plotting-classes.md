# 13: Raster bases sit under the image style, renderer, factory, and layer

**Status:** ready-for-agent

## Parent

The labels-rendering spec, `spec.md` in this feature directory. The Shape, Style, Renderer,
Factory, and Layer decisions under "Plotting: style, renderer, factory, layer" hold the
decisions this ticket implements. The labels classes those decisions describe belong to
tickets 14 and 15.

## What to build

A refactor: image plotting draws exactly as it does now, over bases that a second raster
kind can share. No behaviour changes and no test is added.

Today the image style holds the scale and the scale-choice method beside its intensity
fields. The image renderer owns the extent, the repr detail, and the whole of `render()`.
The image factory names the images element class and queries with channels. The image
layer's loop reads the images handler by name.

After the change:

- `RasterStyle` carries `scale`, the scale-choice method, and the `imshow` passthrough
  `kwargs`. `ImageStyle` sits over it and keeps its intensity fields, its own `cmap` field
  included.
- `RasterRenderer` owns the extent from centre coordinates with its crop guard, the repr
  detail, and a template `render()`: compute the extent, call an abstract display-image
  hook, draw with `imshow` at that extent and the axes origin using the style's
  `to_kwargs()`. `ImageRenderer` builds `ColorTransform` in the hook. For an image style
  `to_kwargs()` returns its `kwargs` unchanged, so image drawing does not move.
- `RasterRendererFactory` holds the shared body (updating the style for an element,
  choosing the scale, resolving the renderer) and three class attributes each leaf pins:
  the element type, the style class, and the renderer class. The path that builds an
  element from a request goes through the element registry by that element type, so no
  element class is named in a factory. A subclass hook supplies the query keywords; images
  pass `channels` and `scale`.
- `RasterLayer` holds the shared renderer loop and the show step. The loop iterates the
  typed handler for the layer's element type, in resolution order with no sort.
  `ImageLayer` pins the element type, the factory, and the style class.
- The style, renderer, and factory bases live in a new private raster module in the
  spatial plotting package, and the image classes stay where they are and import them. The
  layer classes stay in the layer module: a layer base in the raster module would import
  the layer module that imports it. Nothing is re-exported.

`SpatialPlot` is not touched: its labels layer is still an image layer until ticket 15.

The bases have no test module of their own. They are tested through their leaves, and the
existing image tests are this ticket's safety net.

## Blocked by

None (can start immediately)

## Prior art

`AnnotatedRendererFactory` under the shapes and points factories: a shared body, leaves
that pin what differs, and the element built through the registry. `SpatialLayer`'s class
attributes, which already carry a layer's element type and factory.

## Acceptance criteria

- [ ] The image style, renderer, factory, and layer tests and the `SpatialPlot` tests pass
      unchanged, and no test is added or edited
- [ ] The bases name nothing image-specific: no channel, no intensity field, no
      `ColorTransform`, and no element class
- [ ] The crop-too-small guard sits in the renderer base's extent computation, and the
      existing crop test passes unchanged
- [ ] The renderer base draws with the style's `to_kwargs()`, and an image is drawn with
      the same `imshow` keywords as before
- [ ] The image factory supplies `channels` and `scale` through the query-keyword hook
- [ ] The layer loop reads the typed handler for its own element type, not the images
      handler by name
- [ ] The three bases are in the new private module, the layer classes are in the layer
      module, the package imports with no cycle, and `sidus.plotting` exports what it did
- [ ] Each base has a docstring stating what it owns and what a leaf supplies

## Skills

sidus-dataflow-management, codebase-design, sidus-pytest-conventions, sidus-documentation
