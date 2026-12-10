# RAG Thesis: Local Ollama Run

Local replication of the thesis pipeline's four retrieval configurations (C1 dense, C2 dense + re-ranking, C3 hybrid fusion, C4 hybrid fusion + re-ranking). Generation (Llama 3.2 3B Instruct) and RAGAS faithfulness judging (Llama 3.1 8B Instruct) run locally through Ollama. Experiments use a 500-query sample (seed 42) from a 100,000-passage subset of BEIR Natural Questions.

## Which script produces which result

| Script | Output | Thesis | Paper |
|---|---|---|---|
| config1_dense.py, config2_dense_rerank.py, config3_hybrid.py, config4_hybrid_rerank.py | results/config*_local.json (raw per-query generation output for C1 to C4) | - | - |
| materialize_retrieval_per_query_local.py | results/retrieval_per_query_local.csv (per-query Recall@5, MRR@5, NDCG@5) | Table 4.1 | Table II |
| evaluate_local.py | results/evaluation_summary_local.csv (retrieval metric means, refusal rate) | Table 4.1, Table 4.2 | Table II, Table III |
| score_correctness_local.py | results/correctness_per_query_local.csv, results/correctness_summary_local.csv (EM, F1, refusal) | Table 4.3 | Table IV (EM and F1) |
| score_faithfulness_perquery_local.py | results/faithfulness_per_query_local.csv, results/faithfulness_cache_local.json (RAGAS faithfulness) | Table 4.4 | Table VI |
| significance_tests_local.py | results/significance_master_local.csv (Wilcoxon, McNemar significance) | Chapter 4 significance results | Results section (significance results) |
| compute_confidence_intervals_local.py | results/confidence_intervals_local.csv (95% confidence intervals) | Chapter 4 CIs | Tables II to IV (95% CIs) |
| scripts/containment_check.py | results/containment_per_query_local.csv, results/containment_significance_local.csv (answer containment, McNemar significance) | - | Table IV (containment), McNemar results |
| scripts/f1_equivalence_check.py | results/f1_equivalence_local.csv (F1 equivalence, 90% CI, margin, MDE) | - | Table V |
| scripts/per_query_checks.py | results/per_query_checks_local.md (per-query verification checks) | - | Per-query analysis, determinism check, C2 vs C4 overlap |

Table numbers in the Paper column refer to the journal article; the Thesis column refers to the MSc thesis.

## How to reproduce

Needs Python 3.13.5, [Ollama](https://ollama.com), and an internet connection for the first run (dataset, retrieval models and relevance judgments are downloaded). Run all commands from the repository root.

1. Install the dependencies:

   ```bash
   python3.13 -m venv rag_thesis_env
   source rag_thesis_env/bin/activate
   pip install -r requirements.txt
   ```

2. Pull the models, then check their IDs against the table below:

   ```bash
   ollama pull llama3.2:3b
   ollama pull llama3.1:8b
   ollama list
   ```

3. Build the passage file and the indexes (uses a GPU if available, slow on CPU):

   ```bash
   python build_index.py
   ```

   The original Google Colab code for the passage file and FAISS index is in `notebooks/build_index_colab.ipynb`.

4. The published outputs are committed in `results/`. The generation and faithfulness scripts resume from existing files and skip completed work, so move the outputs aside to get a fresh run:

   ```bash
   mkdir results/published && mv results/*_local* results/published/
   ```

5. Generate answers for the four configurations:

   ```bash
   ./run_all_local.sh
   ```

6. Score and analyse, in this order:

   ```bash
   python evaluate_local.py
   python materialize_retrieval_per_query_local.py
   python score_correctness_local.py
   python score_faithfulness_perquery_local.py
   python significance_tests_local.py
   python compute_confidence_intervals_local.py
   python scripts/containment_check.py
   python scripts/per_query_checks.py
   python scripts/f1_equivalence_check.py
   ```

`sampled_queries.json`, `ragas_sample_ids.json` and `gold_answers.json` are committed, so the query samples and gold answers do not need to be rebuilt. Generated answers and judge scores may differ slightly on other hardware or Ollama versions.

## Models and data versions

Ollama version 0.32.14.

Ollama models (ID as shown by `ollama list`):

| Tag | Role | ID |
|---|---|---|
| llama3.2:3b | Generator | a80c4f17acd5 |
| llama3.1:8b | Faithfulness judge | 46e0c10c039e |
| phi3:medium | Judge smoke test only | cf611a26b048 |
| mistral-small3.1:latest | Judge smoke test only | b9aaf0c2586a |

Hugging Face revisions:

| Repository | Revision |
|---|---|
| BeIR/nq (dataset) | b7253e6c379163d024ddb1d6948152a91a2e3b46 |
| sentence-transformers/facebook-dpr-ctx_encoder-single-nq-base | 726b23c83299b365220795d7f481e49649f629c5 |
| sentence-transformers/facebook-dpr-question_encoder-single-nq-base | ad10d1036da95708630819a753e41e65203ef3e6 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 233902d25c440f23af6f7d6e94d2946bac0bee0a |
| sentence-transformers/all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 |

The passage collection is the first 100,000 rows of the BeIR/nq corpus in corpus order, not a random sample.

## Citing this code

The code is archived on Zenodo. [10.5281/zenodo.25059938](https://doi.org/10.5281/zenodo.25059938) always points to the latest version.

## Licence

The code is released under the MIT licence (see `LICENSE`). The licence does not cover third-party material, including the BEIR Natural Questions data and the Wikipedia passages stored in `results/`, which remain under their original terms.
