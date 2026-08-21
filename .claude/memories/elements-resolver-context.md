# `sidus.tools.elements` — module understanding (handoff notes)

Current as of 2026-08-20 (branch `elements-review`). Review cycle complete: post-build
`allow_extras` element-property validation, dedicated registry unit tests, and the
malformed docstring-placeholder check are implemented and committed. No active plan.

2026-08-20 docstring-policy pass (uncommitted, awaiting Ben review):

- New `dsl.py` public facade: `element_request` + typed helpers moved out of
  `_elements.py` (mirrors `tools/query/dsl.py`). Helpers gained explicit
  `*, coordinate_system: str | None = None` and per-type direct-object hints
  (DataArray/DataTree, GeoDataFrame, dask DataFrame, AnnData); return hint is
  `ElementRequest | DirectElementRequest`. `element_request` stays out of `__all__`
  (Ben's call); `is_direct_element_input` stayed in `_elements.py` (used by
  `_input_parsers`). Import sites updated: `plotting/spatial_plots.py`,
  `test__elements.py`, `test__input_parsers.py`, `test__resolver.py`.
- Enum type-hint seam (Ben-approved, codified in the `sidus-documentation` skill's
  type-hints.md): accept-side parameters hint `str` everywhere — public AND internal
  hand-offs (valid: `DataElementType` is a StrEnum). Normalized state / produce-side
  keep the enum: pydantic fields, ClassVars, registry keys, `resolution_key` returns,
  `parse` returns. `_types.py` untouched (`str | Self` there is the seam itself).
- New docstring substitutions in `shared/_docs/_substitutions.py`: `request_sampleid`,
  `request_name`, `request_coordinate_system`, `request_config_kwargs`, `strict`
  (params) and `element_config_note` (block). Used by `dsl.py`, the two request
  classes (now `@_docstring.interpd`), and `_resolver.py` (incl.
  `_elements_from_requests`, which gained the decorator).
- Public helper docstrings carry doctest Examples that run under `--doctest-modules`.

## Purpose

Normalizes loose user selectors (sample IDs, element labels, direct element objects,
nested mapping configs) into typed, resolved element configs plus a shared
`SpatialContext`. Consumed by `tools.handlers` (`resolve_elements`; `from_inputs` splits
handler-only `cls_kwargs` from resolver kwargs), `plotting.spatial_plots.SpatialPlot`
(`ElementResolver.from_inputs`, `strict=False`, `add_request` per layer via
`element_request`), `tools.cluster.spagcn_method`, `tools.spatial`.

## Files and responsibilities (data flow order)

1. `_types.py` — `DataElementType` (`BaseStrEnum`) with `parse` (`none_as_all`,
   `as_list`), `from_data` (pure model → enum; optional `validate` against an expected
   type), `is_type` / `validate_type`. `ConfigurationSource` IntEnum = precedence
   SAMPLE_ELEMENT(0) > SAMPLE_BASE(1) > ELEMENT(2) > GLOBAL_BASE(3). Also hosts
   `UpdateScope` (element/context/both), `ElementProperty` (name, update_scope, parser
   defaulting to identity), and `ELEMENT_PROPERTY_REGISTRY` — the closed property set:
   bbox, bounds, coordinate_system, scale, query, channels, use_autofluorescence,
   dtype. `validate_element_properties` moved to `_input_parsers.py` (2026-08-20).
2. `_elements.py` — `ElementRequest` (pydantic, `extra="allow"`,
   `coerce_numbers_to_str`; **`revalidate_instances` removed** — it only re-ran
   validators when instances were embedded into Set/Candidate models, and requests
   reach those as dicts or freshly-valid instances, so no observable change;
   `validate_data` mode-before runs `_parse`; **no property validation at
   construction** — enforced at resolver entry, see 3 and 6). `_parse` keeps internal
   `use_keys` (undocumented on purpose) and the existing-request merge branch (own
   non-`None` fields win over context; context kwargs override own kwargs; a mapping
   key never renames an existing request).
   **`DirectElementRequest`** (plain class): parses mapping input (`{"element": obj,
   ...}` keys override metadata), infers type via `from_data(validate=True)`,
   stores kwargs unvalidated, stores `coordinate_system` — transform stamping happens at
   `register(sdata, *, coordinate_system=None)` (request's own cs wins over the
   fallback; bools → None; "global" when unset; idempotent for the same object;
   `DirectElementAssignmentError` for a different object under an existing key).
   `name`: str used as-is (full suffix); `None`/int → `{n|0}_{type}` with tables
   singular (`input_0_table`, matches `SIDUSCONST.TABLE_ID`);
   `element_id = f"{sampleid|input}_{name}"`. `.request` →
   `ElementRequest(direct=True, ...)` (cs not copied into kwargs). `with_context`
   follows the `ElementRequest` merge rules and threads cs.
   Public helpers are **singular** `image/label/point/shape/table` (the only exports of
   `sidus.tools.elements`), now in `dsl.py` (see header note), wrapping
   `element_request(element_type, element_id, sampleid, name, *,
   coordinate_system=None, **kwargs)`: direct input →
   `DirectElementRequest(..., kwargs=kwargs)`; otherwise `coordinate_system` is stored
   in the request's config (`kwargs.base_config`) as element-owned cs. Resolved
   dataclasses: `BaseElement` (registry by type) → `SpatialElement` → `RasterElement`
   → `ImagesElement`, `LabelsElement`; `AnnotatedElement` → `TablesElement`
   (layer_name, dtype); `AnnotatedSpatialElement` → `ShapesElement`, `PointsElement`.
   `SpatialContext` (bool cs → None; `from_resolved_elements` validates cs
   consistency).
3. `_input_parsers.py` — hosts `validate_element_properties(config, element_type=None,
   *, allow_extras=False)`: `config` is a raw mapping or an `ElementRequest` (then
   `element_type` and `kwargs.base_config` are taken from it); allowed = registry +
   `Query.QUERY_KEYS` + extras; `True` skips; the raise lives inside the function. `_InputParser` with static `is_mapping` (Mapping
   and not DataTree); direct `data` appends to an existing scalar/list selector,
   conflicts with a mapping selector. `ElementRequestNormalizer` stores
   `_allow_extras` and calls `validate_element_properties` inline on each built request
   (no separate helper method). `_normalize_request`: prebuilt
   `DirectElementRequest` → `with_context` (threads the normalizer cs); raw direct →
   fresh `DirectElementRequest` with the normalizer cs; else `ElementRequest`.
   `normalize()` converts to `.request` forms, validates them, then registers direct
   requests into `sdata` (stamping transforms) — invalid direct input never mutates
   `sdata`. `_normalize_samples` validates built sample requests above the
   `sampleid is None` guard. Sample grammar: scalar/seq of sampleids; mapping
   `{sid: {"elements": ..., <base cfg>}}` where a **non-mapping value is shorthand for
   `{"elements": value}`** (`{"test": "shapes"}` selects); list of
   `{"sampleid": ...}` mappings; requests with sampleids. Sample-config and global
   kwargs are property-validated before `QueryNormalizer` splits.
   `build_element_requests()` is the module entry.
4. `_request_set.py` — `ElementCandidate.merged_config` keeps falsy-but-set values,
   drops `None`/empty `Sized`. `ElementRequestSet`: named-sample merge → remaining
   element requests → per-type defaults; untyped element requests ignored (documented
   warning). Direct construction (not via the normalizer) skips property validation by
   design. `ResolvedValidator` raises "No elements were selected" before the
   unresolved-query error.
5. `_request_parsers.py` — `_ElementSelector`: `_safe_lookup_element` threads explicit
   `strict` (untyped loop uses `strict=False` per type). `_ElementParser`
   `_is_not_table_dtype` via `utils._tables.is_table_dtype`: non-direct drop rule is
   non-strict (None datatype/dtype = wildcard); direct check is `strict=True` with a
   split outcome — **no datatype → the requested dtype is stamped via
   `update_sidus_attrs`** (mirrors the cs pattern: no setup needed for passed tables),
   differing pre-set datatype → `DirectTableDtypeMismatchError` ("carries no datatype"
   variant when unset). `_AnnotationParser`: region/instance match ranking;
   `AnnotationTableLookupError` on ambiguity (docstring speaks in caller terms).
6. `_resolver.py` — `ElementResolver` stores `_allow_extras` (from `__init__` /
   `from_inputs` / `resolve_elements`, default `False`; plotting `SpatialPlot` passes
   `True`; handlers forward it through `**kwargs` to `resolve_elements`; documented on
   public signatures via the `%{allow_extras}s` substitution in
   `shared/_docs/_substitutions.py`); `add_request` accepts `ElementRequest` or `DirectElementRequest`
   (converts via `.request`, validates with `_allow_extras`, then registers with the
   resolver context cs as fallback). `resolve()` idempotent. Wrappers
   `_elements_from_requests`, `resolve_elements`.

## Supporting utilities worth knowing

- `QueryNormalizer` (`tools/query/_query.py`) splits kwargs: `Query.QUERY_KEYS` (map,
  column, where, groupby, agg, field, id_column, instance_key, kind, layer_name,
  namespace, operator, table_key, table_name, value; **not** dtype) → `query`; the
  rest → `base_config`.
- `utils._tables.is_table_dtype(table, dtype, strict=False)` — non-strict: `None`
  datatype **or** `None` dtype matches; strict: `dtype is None or datatype == dtype`.
  Unit-tested in `tests/utils/test__tables.py::TestIsTableDtype`.
- `_validate_transform_attrs(element, cs)` — adds Identity for `"global"` (cs None) or
  the named cs **only when missing**; AnnData/None are no-ops.
- `SidusTypeError` prefers an explicit `possible_type` over `type(input_value)`.
- `_docstring.interpd` substitutes `%{key}s` at decoration (import) time; unknown keys
  raise `KeyError`, and any `%{` left after substitution raises
  `MalformedDocstringSubstitutionError` (`logging/exceptions/_misc.py`) with the
  docstring untouched. `classmethod`/`staticmethod` wrappers are unwrapped (writes on
  the wrapper never reach the function — this silently broke
  `ElementResolver.from_inputs` docs until 2026-08-20). `_docstring.get_package_index`
  is the single package walker (applies `MODULES_TO_SKIP`; indexes class/function/
  method only — properties are invisible to it) shared by the docs extension
  `docs/_extens/force_interpd.py` and the sweep in
  `tests/shared/_docs/test__docstring.py`, so the sweep checks exactly the rendered
  population. `%{element_type}s` documents the valid type strings at public signatures.

## Test landscape

`tests/tools/elements/` — 231 tests, real fixtures, no mocks. `mock_sdata` is
function-scoped (safe to mutate); points (`test_points`) and opt-in `points_table` exist; annotation tests parametrized over shapes/points.
`test__elements.py` imports `image as image_element` (local name collision). Layering
rule: coverage lives on the layer that owns the behavior; `test__resolver.py` =
pass-through + resolver-own behavior only; `test__types.py` owns the
`UpdateScope`/`ElementProperty`/registry rules (handler *effects* of scopes stay in
`tests/tools/handlers`; known gaps there: parser on explicit `get_attr` input, explicit
`scope=` overrides on `BOTH` properties, `_compute_property_default`, `get_bbox` scope
threading).

## Open decisions (do not act without the user)

- None. `allow_extras` is implemented and committed: validation is post-build at the two
  resolver entry points — `normalize()` per batch (convert → validate → register) and
  `add_request` (convert → validate → register → append) — plus the raw-config calls
  for global/sample-base configs and the prebuilt-request path in `_normalize_samples`.
  No policy object, no scoped/dynamic extras, no warnings (rejected as noisy);
  standalone helper construction is intentionally unvalidated.
