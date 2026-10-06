# Engine output labeling by binding key

Type: grilling
Status: claimed
Blocked by: 04

## Question

The coordinator merges on the annotation sub-plan's output label and requires it to
equal `right_on` ([Coordinator interface](04-coordinator-interface.md) V1 invariant).
Today the AnnData engine's only labeling hook is `Column.instance_key`:
`_SelectEvaluator.project` (`src/sidus/tools/query/backends/_anndata.py`) indexes the
result by the first non-`None` `instance_key` among projected columns, and
`backends/_base.py` documents that as the hook a coordinator merges on. That is binding
semantics under a grain name. [Resolver join synthesis seam](05-resolver-join-synthesis.md)
decided the resolver never writes `instance_key` (grain is re-read from the table at
execution; stamping would also change output shape for columns carrying `None` today),
so the coordinator must label the annotation sub-plan by `right_on` some other way.
Decide:

- How the coordinator makes the annotation sub-plan's output labeled by `right_on`: an
  execution-time IR rewrite that sets a label key on the projected columns (like ticket
  04's `isin` pushdown), a new `select_data` / engine parameter, or an explicit
  label-key field on the sub-plan.
- Whether the engine's `instance_key` labeling hook is renamed (a label or binding key)
  so grain and binding stop sharing one field, and what `Column.instance_key` then
  means to the engine (the ragged-array instance axis at `_anndata.py:213` and `:824`
  still reads it).
- The `TABLE_KEYS` case concretely: `right_on="cell_id"` on a table whose
  `instance_key="spot_id"` must yield a `cell_id`-labeled container; and the compound
  tuple case (MultiIndex label).
- What [Grain rule enforcement](06-grain-rule-enforcement.md) reads for grain once
  `instance_key` is no longer carried on the plan.
