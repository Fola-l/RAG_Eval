"""
scripts/containment_check.py

Computes "answer containment": whether any SQuAD-normalised gold answer
appears as a substring inside the normalised generated answer. Refusals are
forced to 0 (containment undefined/false for a non-answer).

This metric does not exist anywhere else in the project (correctness scoring
uses Exact Match and token-F1 only) and was written specifically to answer a
verification request about a "containment" statistic referenced in the paper
draft but not previously computed or persisted by any script in this repo.

Scope: the 395 of 500 queries that have a gold short answer in
gold_answers.json (same query set used by score_correctness_local.py for
EM/F1), pooled across all 4 local configurations (395 x 4 = 1580 query-config
pairs).

Normalisation reuses the exact SQuAD-style normalize_answer() function already
used by score_correctness_local.py / score_correctness.py, and is_refusal
values are read directly from correctness_per_query_local.csv (not
recomputed) so containment classification is guaranteed consistent with the
existing EM/F1/refusal results rather than drifting from them.

Outputs:
  results/containment_per_query_local.csv   - query_id, config, is_refusal, containment (1580 rows)
  results/containment_significance_local.csv - McNemar (Yates), BH-adjusted, 6 pairs
Prints per-config containment rates and the 6 pairwise test results.
"""

import os, re, json, csv, math, string
from collections import Counter
import numpy as np
from scipy.stats import chi2 as chi2_dist
from statsmodels.stats.multitest import multipletests

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CONFIGS = [
    "config1_dense",
    "config2_dense_rerank",
    "config3_hybrid",
    "config4_hybrid_rerank",
]
SHORT = {
    "config1_dense"        : "C1",
    "config2_dense_rerank" : "C2",
    "config3_hybrid"       : "C3",
    "config4_hybrid_rerank": "C4",
}
PAIRS = [
    ("config1_dense", "config2_dense_rerank"),
    ("config3_hybrid", "config4_hybrid_rerank"),
    ("config1_dense", "config3_hybrid"),
    ("config2_dense_rerank", "config4_hybrid_rerank"),
    ("config1_dense", "config4_hybrid_rerank"),
    ("config2_dense_rerank", "config3_hybrid"),
]

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace. (identical to score_correctness_local.py)"""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def contains_gold(prediction: str, gold_answers: list) -> int:
    norm_pred = normalize_answer(prediction)
    return int(any(normalize_answer(g) in norm_pred for g in gold_answers if g.strip()))

with open(os.path.join(BASE_DIR, "gold_answers.json")) as f:
    gold_answers = json.load(f)
scored_ids = {qid for qid, answers in gold_answers.items() if answers}
print(f"Scored query set (gold short answers present): {len(scored_ids)} queries")

refusal_lookup = {}
with open(os.path.join(RESULTS_DIR, "correctness_per_query_local.csv")) as f:
    for row in csv.DictReader(f):
        refusal_lookup[(row['query_id'], row['config'])] = int(row['is_refusal'])

rows = []
per_config_containment = {c: [] for c in CONFIGS}

for config in CONFIGS:
    with open(os.path.join(RESULTS_DIR, f"{config}_local.json")) as f:
        results = {r['query_id']: r for r in json.load(f)}
    n_missing = 0
    for qid in scored_ids:
        r = results.get(qid)
        if r is None:
            n_missing += 1
            continue
        refusal = refusal_lookup.get((qid, config))
        if refusal is None:
            n_missing += 1
            continue
        if refusal:
            cont = 0
        else:
            cont = contains_gold(r.get('answer') or '', gold_answers[qid])
        rows.append({"query_id": qid, "config": config, "is_refusal": refusal, "containment": cont})
        per_config_containment[config].append(cont)
    if n_missing:
        print(f"  WARNING: {n_missing} queries missing for {config}")

pq_path = os.path.join(RESULTS_DIR, "containment_per_query_local.csv")
with open(pq_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["query_id", "config", "is_refusal", "containment"])
    w.writeheader()
    w.writerows(rows)
print(f"\nSaved: {pq_path} ({len(rows)} rows)")

print(f"\n{'Config':<25} {'n':>5} {'Containment rate':>18}")
for c in CONFIGS:
    vals = per_config_containment[c]
    rate = sum(vals) / len(vals)
    print(f"{c:<25} {len(vals):>5} {rate:>18.4f}")

# ---- McNemar (Yates-corrected), BH-adjusted across the 6 pairs ----
cont_by_config = {c: {} for c in CONFIGS}
for row in rows:
    cont_by_config[row['config']][row['query_id']] = row['containment']

def run_mcnemar(xa, xb):
    xa, xb = xa.astype(int), xb.astype(int)
    n = len(xa)
    bc = int(np.sum((xa == 1) & (xb == 0)))
    cc = int(np.sum((xa == 0) & (xb == 1)))
    mean_a, mean_b = float(np.mean(xa)), float(np.mean(xb))
    if bc + cc == 0:
        return mean_a, mean_b, mean_a - mean_b, n, 1.0
    chi2_stat = (abs(bc - cc) - 1) ** 2 / (bc + cc)
    p = float(chi2_dist.sf(chi2_stat, df=1))
    return mean_a, mean_b, mean_a - mean_b, n, p

sig_rows = []
for ca, cb in PAIRS:
    qids = sorted(set(cont_by_config[ca]) & set(cont_by_config[cb]))
    xa = np.array([cont_by_config[ca][q] for q in qids])
    xb = np.array([cont_by_config[cb][q] for q in qids])
    mean_a, mean_b, diff, n, p = run_mcnemar(xa, xb)
    sig_rows.append({"config_a": SHORT[ca], "config_b": SHORT[cb], "mean_a": round(mean_a,4),
                      "mean_b": round(mean_b,4), "diff": round(diff,4), "n": n, "raw_p": p})

raw_ps = [r["raw_p"] for r in sig_rows]
_, adj_ps, _, _ = multipletests(raw_ps, method='fdr_bh', alpha=0.05)
for r, adj in zip(sig_rows, adj_ps):
    r["adj_p"] = round(float(adj), 4)
    r["significant"] = "yes" if adj < 0.05 else "no"

print(f"\n{'Pair':<8} {'MeanA':>7} {'MeanB':>7} {'Diff':>8} {'n':>5} {'raw_p':>10} {'adj_p':>8} {'Sig':>5}")
for r in sig_rows:
    pair = f"{r['config_a']}v{r['config_b']}"
    print(f"{pair:<8} {r['mean_a']:>7.4f} {r['mean_b']:>7.4f} {r['diff']:>+8.4f} {r['n']:>5} "
          f"{r['raw_p']:>10.6f} {r['adj_p']:>8.4f} {r['significant']:>5}")

sig_path = os.path.join(RESULTS_DIR, "containment_significance_local.csv")
with open(sig_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["config_a","config_b","mean_a","mean_b","diff","n","raw_p","adj_p","significant"])
    w.writeheader()
    w.writerows(sig_rows)
print(f"\nSaved: {sig_path}")
