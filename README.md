# ClassificationAlignment

Source code and data for **"Semantic Alignment for hierarchical classification systems: A Tree-Structure-Guided Large Language Model Framework"** (Journal of Data and Information Science, manuscript JDIS.2026.0202).

The repository contains the implementation of the three-stage alignment framework (M1), the adapted baselines (B1–B7), the external ontology-matching baselines (LogMap, BERTMap, KROMA), the Chinese food classification benchmark constructed in the study, the prepared OAEI task files, and the archived predictions and timing records.

## Contents

| Path | Contents |
| --- | --- |
| `food/m1_b5_b6/` | Unified runner for M1 (root-level pruning + coarse-grained filtering + semantic refinement) and the retrieval-reranking baselines B5 (LLMs4OM) and B6 (GenOM). |
| `food/b1_b4/` | Entry points for B1 (OntoDNA), B2 (LogMap 4.0 parameters), B3 (OWL2Vec4OA wrapper), B4 (SBERT). |
| `food/reference_implementations/` | B7 single-stage brute-force reference implementation. |
| `food/scoring/` | Scoring driver for the food experiments; `paper.json` is the comparison snapshot of the published numbers. |
| `data/food/` | The two classification systems (Food Safety, GB 2760–2014) and the three annotated sets (gold standard, extended, prior reference). |
| `oaei/` | External evaluation on three OAEI tasks (`mini`, `303304`, `g5`): M1 and baseline runners, prepared task files, development/evaluation splits, and the scoring driver. |
| `oaei/scoring/` | Archived predictions and timing records behind the results tables of the external evaluation. |

## Data

`data/food/` holds the benchmark:

- `Food_Safety_Classification_System.json` — the Food Safety hierarchy (1,055 nodes, six levels), obtained through research collaboration. The runners refer to this source system as GPC.
- `Food_Additive_Classification_System_GB_2760-2014.json` — the hierarchy derived from Table E.1 of GB 2760–2014 (357 nodes, four levels).
- `gold_standard.csv` — the 100 expert-adjudicated pairs.
- `extended.csv` — the 300 pairs of the extended evaluation (includes the 100 gold-standard pairs).
- `prior_reference.csv` — the 296 known related pairs.
- See `data/food/README.md` for the label vocabulary (Chinese labels as used in the experiments).

The food runners expect the two taxonomy files under `data/` named `GPC.json` and `GB.json`; copy or link the public files under those runner names.

The OAEI tasks use two ontologies from the [OAEI 2011 Oriented Matching archive](https://oaei.ontologymatching.org/2011/oriented/) (`mini`, `303304`) and the g5-groceries task from [STROMA/TaSeR v2](https://doi.org/10.5281/zenodo.17091043). The prepared OWL/JSON inputs, the 9-pair development splits (`oaei/OAEI_three_tasks/pilot/`), and the 265-pair evaluation splits are stored with the runners. See the cited upstream benchmark sources for provenance and reuse terms.

## Environment

- Python 3.10+ with PyTorch, Transformers, Sentence Transformers, pandas, openpyxl, scikit-learn (`pip install -r requirements.txt`).
- Java for LogMap 4.0 and DeepOnto (BERTMap).
- Local model copies, placed under `models/` or configured in the entry points:
  - `QWEN8` — path to the Qwen3-8B checkpoint (root pruning, coarse filtering, B6 definition generation).
  - `QWEN30` — path to the Qwen3-30B-A3B-Instruct-2507 checkpoint (semantic refinement, final judgments of B5–B7).
  - `EMBED_MODEL` — retrieval encoder for the OAEI tasks; defaults to `sentence-transformers/multi-qa-mpnet-base-dot-v1` (the food tasks use `BAAI/bge-large-zh-v1.5`, set inside the food runners).

## Running

Chinese food classification (from `food/m1_b5_b6/`): `bash start.sh m1 GPU`, `bash start.sh b5 GPU`, or `bash start.sh b6 GPU`, after configuring the model and data paths. B1–B4 run from their entry points in `food/b1_b4/` (B2 additionally requires a built LogMap 4.0 checkout; B3 requires the OWL2Vec4OA standalone entry point). B7 runs from `food/reference_implementations/` on a pair table generated with `tools/enumerate_all_pairs.py` or on the coarse-filter merge table.

External OAEI evaluation: `oaei/OAEI_M1_frozen_holdout/start.sh TASK M1` and `oaei/OAEI_all292_baselines/start.sh TASK METHOD` (B5–B7); LogMap via `oaei/logmap/run_b2.py` with `LOGMAP_HOME` set; BERTMap via `oaei/OAEI_all292_baselines/bertmap_retry/run.py` (DeepOnto; for G5 supply the resolved `source.owl`/`target.owl`); KROMA 0.3.1 via `oaei/OAEI_all292_baselines/extra_runs/run_kroma_owl.py` with the local 30B model; place a checkout of the official KROMA 0.3.1 source release at `oaei/OAEI_all292_baselines/extra_runs/kroma_release/` (distributed separately under its own license).

Scoring: `food/scoring/score.py` expects a run directory with `verified.json` and `predictions.csv` (M1 additionally uses intermediate-stage files); it reads its reference labels directly from `data/food/prior_reference.csv` and `data/food/extended.csv` (extended already includes the gold subset). `oaei/scoring/score.py` summarizes the archived `predictions.csv` and `cost.csv` on the 265-pair evaluation splits.

## Configurations

The main configurations used in the paper are the defaults of each entry point and are marked in the repository (see paper Section 4.1.3 and Appendix B for the alternative settings and their results). Within each food task, M1, B5, B6, and B7 share the same 30B model and final-judgment prompt; within each OAEI task, M1, B5, B6, and B7 share the same 30B model and domain-adapted prompt. The root-pruning threshold is fixed at 80; the sensitivity analysis at 90 and 100 and the component ablations are described in paper Sections 4.4.1–4.4.2.

## License

- Source code: MIT License (see `LICENSE`).
- Benchmark data and prepared task files: Creative Commons Attribution 4.0 International (CC BY 4.0). The OAEI-derived task files follow the reuse terms of their upstream sources.

## Citation

See `CITATION.cff`. If you use the benchmark, please cite the paper and this repository.
