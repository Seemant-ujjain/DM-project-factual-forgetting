# Project progress: factual forgetting prediction

Our goal is to predict which facts an LLM forgets after knowledge updates. So far, we have completed data preparation and graph construction; model experiments have not started.

## Steps completed

1. **Set up the project.** Created the local `DM-project_env` environment and organized notebooks, reusable code, data, and outputs. The completed processing notebooks were executed locally; Colab can also be used with the required files and packages.
2. **Explore FACTPROP** — `notebooks/01_data_exploration.ipynb`. Loaded 357,205 forward fact records covering 31 relation types. Inspected missing IDs, entity/literal types, relation coverage, repeated questions, and sample records.
3. **Filter and audit** — `notebooks/02_data_filtering_and_audit.ipynb`. Required a subject QID for every fact and an object QID for entity objects. Literal objects do not require QIDs. Retained 266,764 records and audited their quality. Repeated questions, multiple answers, and unusual date formats were retained as informational flags.
4. **Deduplicate identity triples.** Combined repeated subject-QID/relation/object-QID triples; literal facts use their type and normalized value instead of an object QID. This produced 252,999 unique triples. Chose the longest label per QID, retaining other labels as aliases. Selected representative rows by combined label length, then nonblank question, then lowest edge ID. Preserved their metadata together and retained every source record for traceability.
5. **Remove self-loop edges.** Removed 5,984 edges with identical subject and object QIDs. Kept the nodes, aliases, and removed-edge records. The final table contains 247,015 facts.
6. **Construct the graph and calculate features** — `notebooks/03_graph_construction_and_features.ipynb`. Built a directed multigraph with QIDs as nodes and relation-bearing entity edges. Stored literal facts as structured node attributes. Recalculated in-degree, out-degree, and PageRank and measured weak/strong connectivity. Original degree values remain separately named source metadata.

## Current graph

| Measure | Count |
|---|---:|
| Entity nodes | 59,200 |
| Directed entity edges | 203,610 |
| Literal facts stored as attributes | 43,405 |
| Isolated nodes (preserved) | 49 |
| Weakly connected components | 75 |
| Largest weak component | 59,094 nodes |
| Strongly connected components | 24,549 |
| Largest strong component | 33,541 nodes |

Degrees count edges, including different relations between the same endpoints. PageRank uses NetworkX power iteration, damping factor 0.85, and equal weight per entity edge. Literal attributes do not contribute edges or degree counts.

## Main saved outputs

Under `data/processed/`:

- `factprop_cleaned.parquet`: final factual table.
- `factprop_node_labels.parquet`: canonical node labels and aliases.
- `factprop_deduplication_sources.parquet`: original retained records linked to representative edges.
- `factprop_removed_self_loops.parquet`: excluded self-loop records.
- `factprop_graph.json.gz`: reconstructed graph, including attributes and calculated features.
- `factprop_node_features.parquet`: per-node degrees, PageRank, literal counts, and component membership.

Audit reports are in `outputs/reports/data_filtering_and_audit/`; graph statistics are in `outputs/reports/graph_statistics/`. Use `updated_graph_summary.json` for final graph-input counts; the earlier audit `summary.json` describes the pre-deduplication stage.

## Scope and next steps

These steps make the representation consistent; they do not independently establish factual correctness. Dataset `construction_confidence` is preserved metadata, not calibrated correctness or our LLM's confidence. The small entity-resolution pilot was discontinued; its notebook was deleted, while its result artifacts were retained.

Next: review graph-feature distributions, prepare an evaluation subset, choose an LLM, and establish baseline factual accuracy before controlled knowledge updates and forgetting prediction.

## Implemented next steps (code ready, not yet run on the real data)

Notebooks 04–08 and `src/` modules implement target selection, hop distances, betweenness and
pair features, the baseline QA cache, independent LoRA updates with label generation, grouped
classifier evaluation and interpretation. See "Steps 4–8" in README.md for the run order.
The code was smoke-tested end to end on a synthetic graph with the same schema and a tiny model;
results on the real data still need to be produced.
