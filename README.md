# RAG Thesis — Local Ollama Run

Local, fully offline replication of the thesis pipeline's four retrieval
configurations (C1 Dense-only, C2 Dense + Re-ranking, C3 Hybrid Fusion, C4
Hybrid Fusion + Re-ranking), using Llama 3.2 3B Instruct (generator) and
Llama 3.1 8B Instruct (RAGAS faithfulness judge), both served locally via
Ollama, over a 500-query sample (seed 42) from a 100,000-passage BEIR
Natural Questions subset.

## Scripts → Paper Tables / Numbers

| Script | Produces |
|---|---|
| `config1_dense.py`, `config2_dense_rerank.py`, `config3_hybrid.py`, `config4_hybrid_rerank.py` | Raw per-query generation output for C1–C4 (`results/config*_local.json`) |
| `materialize_retrieval_per_query_local.py` | Per-query Recall@5 / MRR@5 / NDCG@5 (`results/retrieval_per_query_local.csv`) — Table 4.1 |
| `evaluate_local.py` | Retrieval metric means + refusal rate (`results/evaluation_summary_local.csv`) — Tables 4.1 & 4.2 |
| `score_correctness_local.py` | Per-query EM / F1 / refusal (`results/correctness_per_query_local.csv`) and summary (`results/correctness_summary_local.csv`) — Table 4.3 |
| `score_faithfulness_perquery_local.py` | Per-query RAGAS faithfulness (`results/faithfulness_per_query_local.csv`) and cache (`results/faithfulness_cache_local.json`) — Table 4.4 |
| `significance_tests_local.py` | Wilcoxon / McNemar significance across all metric families (`results/significance_master_local.csv`) — Chapter 4 significance results |
| `compute_confidence_intervals_local.py` | 95% confidence intervals, individual + pairwise (`results/confidence_intervals_local.csv`) — Chapter 4 CIs |
| `scripts/containment_check.py` | Answer-containment metric + McNemar significance (`results/containment_per_query_local.csv`, `results/containment_significance_local.csv`) |
| `scripts/f1_equivalence_check.py` | F1 equivalence analysis: paired diff, 90% bootstrap CI, margin, MDE (`results/f1_equivalence_local.csv`) — Table V |
| `scripts/per_query_checks.py` | Containment-vs-retrieval, within-query difference, config-flip rate, F1 bucket/containment overlap, determinism check, C2-vs-C4 retrieval overlap (`results/per_query_checks_local.md`) |
