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

## Steps 4–8: labels, classifiers and interpretation

All settings live in `configs/experiment.yaml` (seed, hop rule, number of targets, model name,
LoRA hyperparameters). Change them there, not inside notebooks. Install
`requirements-llm.txt` on top of `requirements.txt`.

| Notebook | Runs on | Reads | Writes (`data/processed/`) |
|---|---|---|---|
| `04_targets_and_pair_features` | CPU, ~minutes | outputs of 02–03 | `factprop_node_features_ext.parquet` (adds betweenness), `targets.parquet`, `neighbor_candidates.parquet`, `neutral_facts.parquet`, `baseline_questions.parquet`, `fact_features.parquet`, `pair_features.parquet` |
| `05_baseline_qa` | **GPU** | `baseline_questions.parquet`, `targets.parquet` | `targets.parquet` (`selected`, `is_pilot`), `baseline_cache.parquet` (K₀), `eval_pairs.parquet`, `control_questions.parquet` |
| `06_lora_updates` (or `python -m src.experiments.run_updates --which pilot/all`) | **GPU** | targets, eval pairs, control, neutral | `updates/<update_id>/…`, `labels.parquet`, `update_summaries.csv` |
| `07_modeling` | CPU | labels + features | `outputs/checkpoints/classifiers.joblib`, `outputs/reports/modeling/table4_test_results.csv` |
| `08_interpretation` | CPU | the above | permutation importance, SHAP, ablation, stratified results, figures |

Key design decisions implemented in the code:

- **Targets are chosen before the baseline cache**, so every target has candidate neighbors at
  every hop (a random sample would contain almost no hop-1 neighbors).
- **Hop distance** (`src/graph/hops.py`): undirected entity graph; hop 1 = shares an entity with
  the target; literal facts use their subject. Hubs above `hub_in_degree_threshold` are reached but
  not expanded, so Q30 (USA) does not put the whole graph within 2 hops. Notebook 04 prints hop
  histograms with and without this rule — decide, then report it.
- **Counterfactual**: another object of the same relation with similar popularity, never a true
  answer for that subject.
- **Each update loads the base model fresh** and trains a new LoRA adapter (q/v projections,
  r=20, α=40), with 150 template paraphrases + 400 graph-distant facts + 100 out-of-domain items
  (put a real OOD set in `data/raw/ood_qa.jsonl` to replace the built-in arithmetic/word items).
- An update counts only if the edit is learned on **held-out paraphrase wrappers** (≥ 0.8) and
  control accuracy does not drop by more than 0.2. Failed updates are excluded and reported.
- **No leakage**: all features are written in notebooks 04–05, before any update runs. Optional
  `gold_logprob` comes from the base model only. Splits hold out whole updates; confidence
  intervals use a bootstrap over updates.
- The GPU steps are **resumable** (baseline answers saved per chunk; finished updates skipped).

### Data-quality rules (from checking the real notebook 01–03 outputs)

Implemented in `src/data/orientation.py`, `src/common.py` and `configs/experiment.yaml`:

| Finding on the 247,015 cleaned facts | Handling |
|---|---|
| ~4.6% of entity rows are stored backwards: the question asks about the object and its answer is the subject (`Tryavna → Mihail Gerdzhikov`, "Where was Mihail Gerdzhikov born?") | Each fact is **oriented** (`fact_orientation.parquet`): gold answers, and the "subject/object" features, use the entity asked about and the answer. Hops are unchanged (undirected edges). |
| ~2% of questions do not name their entity ("Who is the CEO of the company?") | Excluded from evaluation (`question_without_entity`). |
| 22,034 facts have construction confidence < 0.8; at 0.5–0.6 many are wrong | Excluded from targets, evaluation, neutral and control facts (`min_construction_confidence`). Targets need ≥ 0.9. |
| 35,975 questions have several valid answers | Excluded from evaluation (as in notebook 02's flag). |
| Canonical labels are official names ("Federal Republic of Germany") | Counterfactual answers and paraphrase subjects use the most common surface name ("Germany"); every name is an accepted answer. |
| Scoring needs "U.S.A." = "USA", "&" = "and", "J. R. R." = "J.R.R." | Handled in `qa_eval.normalize`; a few missing short names (UK, USA) added in `EXTRA_ALIASES`. |
| Inverse-wording rows ("Who was born in Kowloon?"), job-title nodes, `CapitalCityOfCountry` rows meaning "capital of the country containing X" | Targets come only from rows whose question matches the relation's normal wording (`TARGET_QUESTION_PATTERNS`), never touch `CurrentPosition` objects; `CapitalCityOfCountry` is not a target relation. |
| Counterfactuals of the wrong type (a university as a birthplace) | Counterfactual must appear ≥ 2 times as an object of the relation in clean rows and take ≥ 30% of its in-edges from that relation. |
| USA (in-degree 13K) would take most high-popularity targets | At most 2 targets per object. |
| Plain hops: median target has ~107 / 3.9K / 67K / 113K / 40K facts at hops 1–5 and only ~2K beyond | Plain hops are the default (no hub blocking). For targets with < 400 usable facts beyond hop 5, neutral training facts are topped up with hop-5 facts that are not evaluation candidates (`neutral_facts.source`). |

| Notebook 02's canonical label is sometimes a rare variant: Q38903 is labelled "Universal Music Taiwan" but appears 135 times as "Universal Music Group"; ~1,350 target-eligible answers have a canonical label different from their common name | Target tables show `true_answer` (the common name). Scoring always accepts every name. Review targets by `true_answer`, not `object_node_label`. |
| Some facts are wrong or outdated in FACTPROP, or have ambiguous names ("Tommy Wilson") — structure filters cannot see this | **Target check**: notebook 04 picks 60 candidates; notebook 05 asks each target question to the base model and keeps the first 30 it answers correctly (FACTPROP also counts only clean-correct facts). Only those 30 get neighbors asked and LoRA updates. Costs seconds of GPU time. |
| Generic counterfactuals ("Academy") | Rejected (`GENERIC_LABELS` in `src/data/orientation.py`). |

Review notebook 04's candidate list once, then list rejected targets under `targets.exclude_edge_ids`:
notebook 05 skips them when it picks the final targets, so notebook 04 does not need to be rerun
(a rerun would bring in new, unreviewed candidates). Skim `outputs/reports/baseline_qa/selected_targets.csv` after notebook 05. To reject a target or an
entity by hand: `targets.exclude_edge_ids` / `targets.exclude_qids` in the config, then rerun 04–05.

Before the full run, do the **pilot checklist** at the end of section 1 of notebook 06
(edit learned, control accuracy, label balance, flip rate falling with hop).

### Running the GPU steps locally on an Apple Silicon Mac

The code picks the device automatically: CUDA, then Apple's GPU (MPS), then CPU
(`qa_eval.pick_device()`). On a Mac it uses MPS with the dtype from the config.

- Use a recent PyTorch (`pip install -U torch`) on macOS 14 or later. If you get a bfloat16 error
  on MPS, set `dtype: float16` in `configs/experiment.yaml`.
- `export PYTORCH_ENABLE_MPS_FALLBACK=1` lets any operation that MPS lacks fall back to the CPU.
- You need roughly 16 GB of unified memory for a 2B model; close other heavy apps.
- Time one pilot update first: `minutes` in `data/processed/updates/U00/summary.json`. Multiply by
  the number of updates to decide whether to run the rest locally or on Colab/Sol.
- Plug the laptop in and stop it from sleeping (`caffeinate -i python -m src.experiments.run_updates --which all`).
  Finished updates are skipped, so an interrupted run can simply be restarted.

### Findings from the experiment (Outputs from notebook 04-09 outputs)

Data generation

We ran 26 counterfactual updates. Each one teaches the model a single false fact (for example, "Vivendi is headquartered in Bermuda") using a fresh LoRA adapter on the same frozen Qwen3.5-2B model, so updates never interact.
Two updates were excluded. In one, the model never learned the new answer, so there's no edit whose side effects we could measure. In the other, control accuracy dropped too much, which signals general damage rather than targeted forgetting.
After each valid update, we re-asked up to 30 facts per hop (hops 1–5) that the base model answered correctly. That gave 2,699 labeled pairs, of which 12.4% were forgotten: roughly 1 in 8.

2. FACTPROP's settings caused global damage

With the paper's exact recipe (lr 2.5e-4, up to 8 epochs, batch 4), the model forgot about half of 50 unrelated control questions. The false answer also leaked into 13.7% of other answers; for example, it started saying "Iran" for unrelated questions.
When unrelated facts break as often as neighbors (49% vs 52%), the labels reflect broad model damage rather than graph structure, so there's nothing structural to predict.
The fix had three parts: a lower learning rate (5e-5), 3 epochs, and rehearsal on 400 facts the model already knew, trained with its own answers. Control accuracy recovered to about 90%, leakage fell to 1.5%, and every kept edit still produced the new answer on 15 paraphrases it never trained on.
The paper says its control check was stable but doesn't report the numbers, so this damage may also affect their results.

3. Damage is local

Flip rates by hop were 21.4%, 11.8%, 6.9%, 11.4% and 11.3% for hops 1–5. The background rate, measured on unrelated control facts, was about 13%.
Only hop 1 (facts sharing an entity with the edited fact) is clearly above background, at about 1.6×. Beyond that, forgetting is indistinguishable from noise.
FACTPROP reports errors propagating to 5 hops. Under their settings we see the same long tail, but it matches their background damage too. So we read "propagation" beyond hop 1 as mostly global damage.

4. Rare facts are most vulnerable

We split facts into thirds by popularity of the answer (in-degree in the graph). At hop 1, forgetting rates were 48% for low, 20% for medium and 15% for high popularity. At hop 5 they were 12%, 4% and 5%.
So the hop curve isn't one smooth decline. It's partly a mix effect: different hops contain different shares of rare and popular facts.
This is the opposite of FACTPROP's "popularity paradox". It fits their own Section 6 suggestion that long-tail facts may be lost because preserving them contributes little to the training objective.

5. Popular edits don't spread more damage

Across the 24 updates, the popularity of the edited fact had essentially no correlation with how much damage spread (Spearman ρ = 0.01).
On the same 5 updates under FACTPROP's settings, flip rates were flat across popularity groups (56%, 48% and 53%). Global damage hid the effect. It only appears once the update is gentle enough.

6. Forgetting is partly predictable

We held out whole updates, 5 for testing, so the classifier is always evaluated on an edit it has never seen. Splitting rows randomly would leak information, because pairs from the same update share the same perturbation.
The random forest reached PR-AUC 0.284, about 3.3× the chance level of 0.086, and ROC-AUC 0.80. With only 5 test updates the 95% interval is wide (0.20–0.47), but it stays well above chance.
FACTPROP's implied rule ("popular facts are at risk") scored below chance (ROC-AUC 0.30), consistent with the reversed finding.
Accuracy is misleading here. Predicting "retained" for everything scores 91%, and our classifier's accuracy at its chosen threshold was 87%. That's why we report PR-AUC and ROC-AUC.
In cross-validation, adding feature groups raised PR-AUC from 0.21 (degree only) to 0.35. The biggest gain came from features describing the fact's relation to the edit.

7. What drives forgetting

Model confidence: the base model's log-probability of the right answer, measured before the update (so there's no leakage), was the top feature. Facts the model barely knew are the first to flip. Removing this feature cost 0.039 PR-AUC.
Centrality: high PageRank protects a fact, because well-connected entities seem more firmly anchored. Removing it cost 0.027.
Ties to the edit: sharing the relation, the answer entity or neighbors with the edited fact raises risk. Removing these features cost 0.016.
Raw degree, FACTPROP's popularity measure, made the model worse; removing it improved PR-AUC by 0.020.
Permutation importance, SHAP and the feature ablation all point the same way.

8. Limitations and next steps

We used a single small model (2B), whereas FACTPROP tested four models up to 31B. Our findings may not hold for larger models.
24 updates means only 5 test updates, hence the wide confidence intervals. Our hop distance (shortest path) also differs from FACTPROP's sampled path trees.
A natural next step is to use the classifier's predictions to choose which facts to rehearse during an update, similar to FACTPROP's PopAnchor but targeted at facts we predict are vulnerable. Running more updates and more models would tighten the results.
