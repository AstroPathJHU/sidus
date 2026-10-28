# May a flat filter on one axis sit beside a ragged or wide projection bound to the other?

Type: grilling
Status: open
Blocked by: None

## Question

On a var-axis plan, a flat filter on a var metadata column cuts the matrix along var.
The same filter beside an obs-aligned projection, a ragged field or a dense `obsm`
store, leaves the projection untouched and returns the whole store, since a var mask has
nothing to cut along obs. A flat obs metadata projection on a var-axis plan is already
refused as a cross-axis column, so only the ragged and wide stores pass through.

Should the engine refuse the combination at compile, in the style of the existing
mixed-axis error, or let the projection through as a read the filter does not reach?

- Refuse: a plan whose filter cannot reach its projection is a mistake, and an
  unfiltered store returned from a filtered plan reads as a filtered one.
- Pass through, documented: the filter applies to the axis it names, and a projection on
  the other axis is by definition unaffected, as the subset-table form already behaves
  when it keeps the whole `obsm` store after cutting var.

The answer should also say whether the subset-table form, which today keeps the store
and cuts the matrix, follows the same rule as the data form.
