# Knowledge Graph Release

This directory contains the non-proprietary knowledge-graph components released
for reproducibility of the C3AM study.

## Files

- `ontology.ttl` — schema-level ontology definitions used by the public release.
  It contains classes, properties, subclass relationships, and available
  domain/range declarations. Instance-specific labels and other database
  contents are intentionally excluded from this file.
- `example_graph.ttl` — a small representative subset of instance data showing
  how machining features are linked to operations, tools, and cutting
  conditions.

Both files use standard Turtle syntax.

## Namespace

The released graph uses the namespace:

```text
http://example.org/cam#
```

## Scope of `ontology.ttl`

The ontology file is schema-oriented. It does not contain the full instance
knowledge base. Redundant self-referential `rdfs:subPropertyOf` statements and
repository-internal vocabulary not required by the C3AM schema have been
removed from the public version.

A small set of legacy properties in the source graph were declared only as
`rdf:Property` and did not carry explicit domain/range information. They are
retained as generic properties where a stronger declaration was not supported
by the source schema. Properties used by the released example graph are given
explicit datatype-property declarations where their usage and value type are
unambiguous.

## Scope of `example_graph.ttl`

The example graph contains three representative machining-feature instances:

- a blind hole,
- a circular pocket, and
- a circular slot.

It includes their associated roughing/finishing operations, tool information,
and cutting-condition values. These values are retained as provided in the
selected examples; no numerical machining-condition anonymization has been
applied.

The file is intended to demonstrate graph structure and ontology usage only and
is not a complete dump of the knowledge base.

## Proprietary components

Commercial CAM automation scripts and other CAM-software-dependent components
are not included in this public knowledge-graph release.
