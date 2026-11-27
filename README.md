# Predicting Factual Knowledge Forgetting in LLMs

## Objective
Predict which **previously correct factual answers** become incorrect after controlled knowledge updates. Extend the FACTPROP paper's object-in-degree/popularity analysis into supervised classification using graph features.

## Dataset
Downloaded FACTPROP subset: **357,205 factual triples**, **31 relation types** (not the paper's full graph). Each row includes a subject, relation, object, factual question, construction confidence, and degree features.

- Object types: 301,228 entities; 54,617 date literals; 1,360 other literals.
- Missing QIDs: 67,988 subjects (19.03%); 87,180 objects (24.41%); 221,222 rows have both QIDs.
- QA cleanup: 18 blank questions; 2 blank surface statements. Audit ambiguous questions and entity resolution; do not discard all missing-QID rows automatically.
- Preserve `edge_id` and distinguish stored graph degrees from degrees recalculated on this subset.

## Methodology
1. **Prepare graph and features.** Clean FACTPROP and build a directed entity graph (NetworkX/igraph). Start with object in-degree, subject out-degree, relation, object type, and group; incrementally add PageRank, betweenness, neighborhood features, graph distance to update target, and optionally FACTPROP construction confidence.
2. **Cache baseline knowledge.** Evaluate ~20,000 strategically sampled factual questions with one pretrained Hugging Face LLM (initial candidate: Qwen3.5-2B). Use deterministic greedy decoding and alias-normalized exact match. Cache answers and keep only initially correct facts.
3. **Choose update targets.** Pilot **5**, then target **20–30** diverse, non-evaluation FACTPROP triples. For each, replace the verified object with a plausible but incorrect counterfactual object. Keep the original graph unchanged.
4. **Select neighboring evaluations.** For each target, identify non-target facts **1–5 graph hops** away and intersect with the cached initially correct pool; aim for up to **30 facts per hop**. Track target ID, evaluated `edge_id`, and distance.
5. **Run independent LoRA updates.** Fine-tune from the **same frozen base model** with a fresh Hugging Face PEFT adapter for each target; save the adapter, configuration, and logs. FACTPROP-inspired training mix per update: **150 counterfactual QA paraphrases + 400 neutral factual QA + 100 out-of-domain QA**. Verify the counterfactual was learned.
6. **Generate labels.** Re-ask the *same* neighboring questions after each update. Label **1 = initially correct → incorrect (forgotten)**; **0 = remains correct (retained)**. Evaluate unrelated control questions to detect general degradation. Each record is an **(update target, evaluated fact)** pair.
7. **Train prediction models.** Begin with a FACTPROP-inspired **object-in-degree** predictor, then Logistic Regression, **Random Forest** (primary), and optionally XGBoost/LightGBM. Add feature groups incrementally; keep comparable evaluation splits.
8. **Evaluate and interpret.** Report PR-AUC, F1, precision/recall, and ROC-AUC; study feature importance (permutation importance/SHAP), ablations, hop-distance effects, and popularity strata. Use **grouped splits by update target**, check repeated-fact overlap, and hold out test updates until final evaluation.

## Experimental rules
- LoRA updates **produce forgetting labels**; we are not building a continually updated LLM.
- Features may be computed later, but must not use outcomes of the same update (**no target leakage**).
- **No LLM baseline-confidence feature is required.** FACTPROP's `confidence` is a dataset-construction score, not model confidence.
- Increase the number of update experiments only if label volume, coverage, and held-out generalization require it.

## Stack
Python · Pandas · Hugging Face Transformers · PEFT/LoRA · PyTorch · NetworkX/igraph · scikit-learn · optional XGBoost

## Optional extension
Use predicted vulnerability for selective preservation or recovery (e.g., popularity-aware anchoring); **not required for the core project**.

**Reference:** Zhang et al. (2026), *Popular Knowledge Propagates More Errors in LLM Knowledge Updating* (FACTPROP).

## Project layout

```text
Code/
├── README.md
├── requirements.txt
├── .gitignore
├── DM-project_env/              # Local environment; excluded from Git
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_filtering_and_audit.ipynb
│   └── 03_graph_construction_and_features.ipynb
├── src/
│   ├── data/                   # Loading, validation, cleaning
│   ├── graph/                  # Graph construction and features
│   └── experiments/            # Reserved for later experiments
├── data/
│   ├── raw/                    # Original data; never overwrite with cleaned data
│   └── processed/              # Cleaned records and derived features
├── outputs/
│   ├── figures/
│   ├── reports/                # Data-quality and experiment summaries
│   └── checkpoints/            # Model artifacts; excluded from Git
└── configs/                    # Future paths, seeds, experiment settings
```

The original `Project_First_draft.ipynb` was moved to
`notebooks/01_data_exploration.ipynb` with its cells and saved outputs unchanged.
The source directories are scaffolding. Cleaning and graph construction are
implemented in notebooks 02 and 03. See [read.md](read.md) for completed work.

## Local setup (Cursor)

Open the cloned repository root as the project folder (called `Code/` in the
original local workspace). The notebooks were run with Python 3.13. For a fresh clone:

```bash
git clone https://github.com/Seemant-ujjain/DM-project-factual-forgetting.git
cd DM-project-factual-forgetting
python3.13 -m venv DM-project_env
source DM-project_env/bin/activate
python -m pip install -r requirements.txt
```

Open the notebook and select **Python Environments**, then
`DM-project_env/bin/python`. If Cursor asks for an interpreter path, choose that
file. Installing `ipykernel` enables notebook execution in this environment.
Virtual environments are not included in Git. Create your own and select it as
the notebook kernel; a saved kernel name does not create an environment on your machine.

The three pinned data-library versions come from the notebook's saved Colab
outputs. These requirements cover exploration and graph analysis only; add LLM
training dependencies when those experiments are specified.

## Colab setup

In Cursor, select **Colab** and its **Python 3** kernel to execute remotely.
Activating the local virtual environment does not affect the Colab kernel.
For the existing standalone exploration notebook, run this setup cell remotely:

```python
%pip install datasets==4.8.5 pandas==2.2.3 networkx==3.7 scipy matplotlib
```

Colab cannot automatically access this local project tree. To use `src/` or
`requirements.txt` remotely, first copy or clone the project into the runtime,
then install from its `requirements.txt`. Runtime storage is temporary; persist
important data and outputs to Google Drive or another durable location.

## Data and path conventions

- Keep original exports in `data/raw/` and save cleaned tables and graph features
  in `data/processed/`; preserve original `edge_id` values.
- Hugging Face `load_dataset` uses its own cache by default. Creating `data/raw/`
  does not change that behavior or download/export any data.
- Use a project-root path when adding file reads or writes; do not assume that
  every notebook kernel starts in the same working directory. Locally, the root
  is `Code/`; remotely, it is wherever the project was copied or cloned.
- Save plots to `outputs/figures/` and quality summaries to `outputs/reports/`.
- Raw data, processed data, environments, and checkpoints are ignored by Git.
  Generated reports are also ignored; small figures can be versioned intentionally.
- The loaded table has 357,205 rows, matching the documented forward-edge count.
  The documented 432,562 total includes 75,357 inverse edges. Confirm export
  semantics before comparing graph metrics; popularity must exclude inverse edges.


## Filtering and audit notebook

Run `notebooks/02_data_filtering_and_audit.ipynb` to filter missing required QIDs, audit retained data, deduplicate identity triples, and remove self-loops. Literal facts with identified subjects are retained. Other audit flags are informational. The final table is `data/processed/factprop_cleaned.parquet`; reports are in `outputs/reports/data_filtering_and_audit/`. The earlier entity-resolution pilot was discontinued.


## Accessing the data

GitHub stores the notebooks and documentation, not the data files or local Python
environment. The `.gitkeep` files preserve otherwise empty directories. Collaborators
can reproduce the processed data using the route below; a prebuilt download is not yet published.

### Route 1: reproduce from FACTPROP (available now)

After local setup, run these notebooks **top to bottom, in order**:

1. **`02_data_filtering_and_audit.ipynb`** downloads the `knowledge_edges` export from
   [FACTPROP on Hugging Face](https://huggingface.co/datasets/factprop/FACTPROP) if the
   expected local cached export is absent. It pins revision
   `4a78a4489fd754a02ac442ff8bcb4a916c6c192a` so collaborators use the same source.
   It generates the cleaned factual table, node labels/aliases, source mappings,
   excluded self-loops, and audit reports.
2. **`03_graph_construction_and_features.ipynb`** reads those outputs, constructs the
   directed multigraph, and saves fresh degree, PageRank, and connectivity features.

Notebook **01 is optional exploration**, not a prerequisite for notebooks 02 and 03.
The preparation steps use CPU; no GPU, LLM download, API key, or `.env` file is required.
Internet access is needed for packages and the initial dataset download. Data-library
versions and the source revision are pinned, but `requirements.txt` is not a full lockfile.

The notebooks locate the project root by its `notebooks/` and `src/` folders. Start the
kernel in the repository root or its `notebooks/` directory. If you run elsewhere,
replace the path assignment explicitly: `PROJECT_ROOT` in notebook 02 and `ROOT` in 03.
Both must point to the same project directory. Hugging Face normally caches downloads
outside the repository unless configured otherwise; processed outputs go under the root below.

For Colab, clone/copy the repository into the runtime and install `requirements.txt`.
Run both notebooks against that same checkout (or copy notebook 02's outputs into the
checkout used by notebook 03). Local files are not automatically synchronized with
Colab. Persist outputs to Drive or other storage before the runtime is deleted.

Expected final outputs in `data/processed/`:

| File | Purpose |
|---|---|
| `factprop_cleaned.parquet` | 247,015 final facts: 203,610 entity edges and 43,405 literal facts |
| `factprop_node_labels.parquet` | 59,200 QIDs with canonical labels and aliases, including isolated nodes |
| `factprop_deduplication_sources.parquet` | Original retained records linked to representative edges |
| `factprop_removed_self_loops.parquet` | Removed self-loop records for traceability |
| `factprop_graph.json.gz` | Directed multigraph with node/edge attributes and calculated node features |
| `factprop_node_features.parquet` | Per-QID degrees, PageRank, literal counts, and component membership |

Reports are regenerated under `outputs/reports/`. The final graph has 49 isolated
nodes, 75 weak components, and 24,549 strong components. These provide useful checks
that the intended source and processing rules were used.

### Route 2: use prebuilt processed outputs (not published yet)

There is **currently no release asset or shared download link** for processed data.
Until one is published, use Route 1. A future release/shared archive should include
its source revision, producing code commit, checksums, and applicable attribution/
redistribution terms; verify those terms before redistributing dataset-derived files.

When such an archive is available, extract its processed files into
`data/processed/` under your checkout. To run notebook 03 without rerunning notebook 02,
you need **both** `factprop_cleaned.parquet` and `factprop_node_labels.parquet`.
For direct graph analysis, use `factprop_graph.json.gz` and
`factprop_node_features.parquet`; notebook 03 includes a graph-reloading example.
Keep provenance files alongside the outputs when sharing them.
