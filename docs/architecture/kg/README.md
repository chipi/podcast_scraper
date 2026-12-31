# Knowledge Graph (KG) — documentation

This folder holds the **Knowledge Graph Layer (KG)** artifacts referenced by [PRD-019](../../prd/PRD-019-knowledge-graph-layer.md), [RFC-055](../../rfc/RFC-055-knowledge-graph-layer-core.md), and [RFC-056](../../rfc/RFC-056-knowledge-graph-layer-use-cases.md): the v1 ontology page and the JSON Schemas that validate `*.kg.json`.

**User guide:** [Knowledge Graph Guide](../../guides/KNOWLEDGE_GRAPH_GUIDE.md).

**Note:** **KG** is a **separate feature** from **Grounded Insight Layer (GIL / GI)**. See PRD-017 / the GIL core design for `gi.json` and grounded insights.

**The world the graph is about:** [the ontology design](../corpus/ontology-design.md) says how an item's graph
relates to the domain ontology, to ground truth and to inference.

**Current ontology:** the pipeline writes KG schema `2.1`, defined in [`../corpus/ontology.md`](../corpus/ontology.md). KG `3.0` is defined in [`../corpus/ontology-v3.md`](../corpus/ontology-v3.md).

## Contents

| File | Purpose |
| --- | --- |
| [ontology.md](ontology.md) | Node/edge types and naming rules for KG v1 (historical; superseded by the corpus ontology) |
| `kg.schema.json` | JSON Schema for KG 2.x artifacts (the pipeline writes `2.1`); validates `*.kg.json` |
| `kg.v3.schema.json` | JSON Schema for KG `3.0` item artifacts (`item_id` and `content_type` instead of `episode_id`) |
