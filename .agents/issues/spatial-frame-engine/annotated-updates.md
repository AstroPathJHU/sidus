# Join and Resolver Semantics

## Core model

Keep the relational relationship separate from the semantics of either input relation.

An explicit join has four defining fields plus the join policy:

```python
Join(
    left=...,
    left_on=...,
    right=...,
    right_on=...,
    how="inner",
)
```

Where:

* `left` is the left relation/query.
* `left_on` identifies the output field or index of `left` used for alignment.
* `right` is the right relation/query.
* `right_on` identifies the output field or index of `right` used for alignment.
* `how` defines the relational join policy. V1 supports `inner` and `left`.

`left` and `right` may independently be structured Sidus IR or SQL-backed relations.

The Join therefore describes only the relationship between two relation results. It does not own SpatialData-specific metadata such as `instance_key`, `region`, or table identity.

---

## `instance_key`

`instance_key` remains an intrinsic property of a SpatialData annotation relation.

It means:

> the field defining the instance grain of this table/relation.

It does **not** mean "the right side of a particular Join."

For example, an annotation table may have:

```text
instance_key = "cell_id"
region       = "regions"
```

The externally supplied query axis determines the spatial relation being requested. The resolver can then use the annotation table's `instance_key` to determine how that relation maps onto the requested spatial axis.

Expressions do not automatically invalidate an `instance_key`.

A row-preserving expression:

```python
log1p(Column("expression"))
```

retains the source relation's instance grain.

An aggregation is valid when its output still has a known instance grain. For example, aggregation grouped by `cell_id` can still produce one row per `cell_id`. Aggregation onto another grouping axis changes the grain and must expose that new output key.

For scalar annotation onto a spatial query axis, the resolved table-side result must ultimately contain at most one result row per join key after applicable region/sample restrictions. A one-to-many result requires aggregation or another explicitly supported operation.

---

# The Four Input Combinations

There are two independent inputs:

```text
spatial/shape relation
annotation/query relation
```

Each can be expressed using structured IR or SQL.

## 1. IR spatial request + IR query

```text
IR shape
   +
IR query
```

This is the primary implicit-join case.

The resolver already knows:

1. the requested spatial element and query axis;
2. the available fields/index levels on that spatial relation;
3. the annotating table selected by the existing table resolver;
4. the annotation table's `instance_key`;
5. any applicable `region` restriction.

After the winning annotation table has been selected, the resolver uses its existing flexible key-matching behavior to find the spatial field/index corresponding to the annotation `instance_key`.

It then synthesizes:

```python
Join(
    left=<resolved spatial relation>,
    left_on=<matching spatial field/index>,
    right=<resolved annotation query>,
    right_on=<annotation instance_key>,
    how=how,
)
```

The user does not need to specify the Join.

---

## 2. SQL spatial request + SQL query

```text
SQL shape
   +
SQL query
```

When SQL describes the complete operation, these may collapse into one complete SQL statement:

```python
SQL("""
    SELECT ...
    FROM shapes
    JOIN annotations ...
""")
```

In that case the SQL statement already defines the relationship and no Sidus `Join` needs to be synthesized.

The query parser should therefore retain the previously discussed SQL hook: SQL may replace the structured IR at the parser/query boundary rather than being translated into Sidus expressions.

Sidus should not parse arbitrary SQL in an attempt to rediscover its relational semantics.

---

## 3. IR spatial request + SQL query

```text
IR shape
   +
SQL annotation query
```

This is a mismatch boundary.

If the SQL adapter exposes enough result metadata for the resolver to know its output `instance_key`, and the spatial side contains a uniquely resolvable matching field, the normal implicit-join resolver may still synthesize the Join.

Otherwise the relationship is explicit:

```python
Join(
    left=<IR spatial relation>,
    left_on="cell_id",
    right=SQL(...),
    right_on="cell_id",
    how="left",
)
```

The Join tells Sidus how the opaque SQL result reconnects to the structured spatial relation.

Sidus does not need to understand the SQL internals; it only requires the named output field to exist.

---

## 4. SQL spatial request + IR query

```text
SQL shape
   +
IR annotation query
```

This is symmetric with case 3.

If the SQL spatial relation exposes sufficient output/schema information for the resolver to identify its query-axis field, an implicit Join may be possible.

Otherwise the relationship is explicit:

```python
Join(
    left=SQL(...),
    left_on="shape_id",
    right=<IR annotation relation>,
    right_on="cell_id",
    how="inner",
)
```

Again, the Join provides only the seam between the two independently defined relations.

---

# Resolver Seam

Join inference must occur **after relation/table resolution**, not during candidate ranking.

The resolver pipeline is:

```text
resolve requested spatial element/query axis
                 │
                 ▼
resolve/select annotation relation
                 │
                 ▼
obtain intrinsic annotation metadata
    table / region / instance_key
                 │
                 ▼
inspect available spatial fields/index
                 │
                 ▼
attempt unique key correspondence
                 │
           ┌─────┴─────┐
           │           │
        unique      unavailable /
         match       ambiguous
           │           │
           ▼           ▼
      synthesize     require
        Join       explicit Join
```

Table candidate ranking must remain independent of Join inference. An ambiguous or unsupported join mapping must never change which annotation table wins resolution.

The inference seam therefore receives already-resolved information such as:

```text
left relation
left available fields/index levels

right relation
right output fields
right instance_key
right region restriction

how
```

and, when sufficient, produces the canonical:

```python
Join(left, left_on, right, right_on, how)
```

---

# Explicit vs. Implicit Join

An **implicit Join** is only shorthand created by the resolver when the relationship is uniquely determined from information already available.

An **explicit Join** is required when:

* left and right key names differ and cannot be inferred;
* one side is opaque and does not expose enough schema/grain metadata;
* multiple possible key mappings exist;
* the relation's output grain differs from its source `instance_key`;
* or the user intentionally wants a relationship different from the resolver's default SpatialData relationship.

Both paths must converge on the same resolved Join representation:

```python
Join(
    left=...,
    left_on=...,
    right=...,
    right_on=...,
    how=...,
)
```

Downstream coordinators and execution backends therefore do not need separate implicit/explicit behavior.

---

## SQL parser hook

SQL remains a peer to the structured IR, not an expression embedded inside it.

Conceptually:

```text
structured IR ─────┐
                   ├── relation/query interface
SQL hook ──────────┘
                         │
                         ▼
                   resolver / Join
```

A complete SQL statement may bypass Sidus relational construction entirely.

SQL used as only one side of a larger Sidus relationship participates through the same relation interface and may be placed directly into `Join.left` or `Join.right`.

The resolver should use schema/grain metadata exposed by the SQL hook when available, but should never infer semantics by parsing arbitrary SQL text.

---

## Final invariant

`instance_key` describes the intrinsic instance grain of an annotation relation.

`left_on` and `right_on` describe a particular relationship between two resolved relations.

The resolver may use the former to infer the latter, but they remain separate concepts.
