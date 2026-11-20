# 10: One colormap name lookup serves the colour seam

**Status:** ready-for-agent

## Parent

The labels-rendering spec, `spec.md` in this feature directory. The "One name lookup"
decision under "Colour seam", and the name-lookup pins in seam 2 of "Testing Decisions",
hold the decisions this ticket implements.

## What to build

A colormap name means the same thing wherever the colour seam reads it.

Today the seam resolves a name in two ways. The fallback palette selection looks in
matplotlib's registry and then colorcet's, and raises the seam's unknown-colormap error.
The colormap normaliser resolves a string through matplotlib alone, in two places: when it
normalises, and when it keeps a continuous colormap as given. A probe during the spec
review showed the difference: the bare colorcet name `glasbey` resolved through the first
lookup and not the second, and an unknown name raised a different error on each.

After the change the matplotlib-then-colorcet lookup is one module function in the colour
module, and the fallback selection and both string lookups of the normaliser call it.

- Every name that resolves today resolves to the same colormap, because matplotlib's
  registry is still read first.
- A bare colorcet name given as a `cmap` now resolves for shapes and images.
- An unknown name raises the seam's unknown-colormap error on every path. On the normaliser
  path that replaces matplotlib's error and its list of suggestions.
- The holoviews plots keep their own lookups.

The existing unknown-name pin, which reaches the lookup through the fallback selection,
stays as it is. The normaliser gains one case for its own delta: a string `cmap` reaches
the lookup. Write that case first and confirm it fails on the current code.

## Blocked by

None (can start immediately)

## Prior art

`ColorSelector`'s colormap resolution, which is the lookup this ticket lifts out, and the
unknown-name case in its tests.

## Acceptance criteria

- [ ] A test of the colormap normaliser resolves a bare colorcet name given as `cmap` and
      raises the seam's unknown-colormap error for an unknown name, and fails on the
      current code before any source change
- [ ] One module function holds the matplotlib-then-colorcet lookup; the fallback selection
      and both string lookups of the normaliser call it, and the colour module resolves a
      name nowhere else
- [ ] The existing colour tests pass unchanged, the unknown-name pin on the fallback
      selection included
- [ ] The shapes and image plotting tests pass unchanged
- [ ] The holoviews plots' lookups are untouched
- [ ] The function's docstring states the lookup order and the error it raises, and the
      normaliser's docstring agrees with the names it now accepts

## Skills

tdd, sidus-pytest-conventions, sidus-dataflow-management, sidus-documentation
