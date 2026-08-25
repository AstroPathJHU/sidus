# Join relation vocabulary

Type: grilling
Status: open

## Question

What fills the four-field `Join`'s relation and key slots in the IR, replacing the
landed key-Column shape?

- Which node types are valid as `left`/`right`: `Select` as a relation; the `SQL`
  node's shape and the schema/grain metadata surface the inference seam reads (output
  fields, `instance_key`) — descriptive-only this effort, but the slot types must
  admit it; and how the *resolved spatial relation* is represented — a serializable
  reference node (element id) or an out-of-band pairing held by the coordinator. At
  stake: whether a resolved plan still round-trips through `model_dump()`, the module
  contract stated at the top of `src/sidus/tools/query/_expr.py`.
- `left_on`/`right_on` types: plain field names, or `str | tuple[str, str]` to keep
  the compound-key case `Column.instance_key` supports today.
- Where relation-identity metadata (`table_name`, `region_key`) lives once the Join no
  longer owns any SpatialData metadata (spec invariant), and what replaces
  `Join.is_bound` (currently keyed on `right.table_name`).
- What the migration does to `Select.join`, `dsl.join()`, and `Query.with_join`
  signatures — `how=` grammar sugar survives; the resolved form replaces it.
