# Example notebook content

Type: grilling
Status: open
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
