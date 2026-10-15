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

Table numbers in the Paper column refer to the journal article; the Thesis column refers to the MSc thesis (Final Draft PDF in this repo).
