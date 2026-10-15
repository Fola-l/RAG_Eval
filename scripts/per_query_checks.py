"""
scripts/per_query_checks.py

Reproduces a set of per-query sanity/verification checks referenced in the
paper, from the raw per-query result files already in this repo. Two scopes
are used, matched to what each check actually needs:
  - 395-query scope: the subset of the 500 sampled queries with a gold short
    answer (gold_answers.json), pooled across all 4 configs where noted.
    Used for anything depending on correctness/F1/containment, since those
    are only defined where a gold answer exists.
  - 500-query scope: the full sampled query set. Used for the determinism
    and C2-vs-C4 retrieval-overlap checks, since those depend only on
    retrieved_ids and generated answers, not on gold answers, and checking
    them against the full set (rather than the 395-query subset) is both
    unrestricted-by-construction and the scope that was found to reproduce
    the paper's figures exactly during exploratory verification.

Output: results/per_query_checks_local.md
"""

import os, re, json, csv, string
import numpy as np
import ir_datasets

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CONFIGS = ["config1_dense", "config2_dense_rerank", "config3_hybrid", "config4_hybrid_rerank"]
SHORT = {"config1_dense": "C1", "config2_dense_rerank": "C2",
         "config3_hybrid": "C3", "config4_hybrid_rerank": "C4"}
PAIRS = [
    ("config1_dense", "config2_dense_rerank"),
    ("config3_hybrid", "config4_hybrid_rerank"),
    ("config1_dense", "config3_hybrid"),
    ("config2_dense_rerank", "config4_hybrid_rerank"),
    ("config1_dense", "config4_hybrid_rerank"),
    ("config2_dense_rerank", "config3_hybrid"),
]

# ---- load everything ----
gold = json.load(open(os.path.join(BASE_DIR, "gold_answers.json")))
scored_ids = {qid for qid, a in gold.items() if a}

raw = {}
for c in CONFIGS:
    data = json.load(open(os.path.join(RESULTS_DIR, f"{c}_local.json")))
    raw[c] = {r['query_id']: r for r in data}
all_ids = set(raw["config1_dense"].keys())

corr = {}
with open(os.path.join(RESULTS_DIR, "correctness_per_query_local.csv")) as f:
    for row in csv.DictReader(f):
        corr[(row['query_id'], row['config'])] = row

cont = {}
with open(os.path.join(RESULTS_DIR, "containment_per_query_local.csv")) as f:
    for row in csv.DictReader(f):
        cont[(row['query_id'], row['config'])] = int(row['containment'])

qrels = {}
for qrel in ir_datasets.load('beir/nq').qrels_iter():
    if qrel.relevance > 0:
        qrels.setdefault(str(qrel.query_id), set()).add(str(qrel.doc_id))

gold_in_top5 = {c: {} for c in CONFIGS}
for c in CONFIGS:
    for qid in scored_ids:
        rel = qrels.get(qid)
        ret = [str(x) for x in raw[c][qid]['retrieved_ids'][:5]]
        gold_in_top5[c][qid] = bool(rel and (set(ret) & rel))

lines = []
def p(s=""):
    lines.append(s)
    print(s)

p("# Per-Query Checks (Local Run)")
p()
p(f"Scope: `395-query` = the {len(scored_ids)} of 500 sampled queries with a gold short answer "
  f"(pooled across 4 configs where noted). `500-query` = the full sampled set.")
p()

# ---- 1. containment given gold-in-top5 ----
in_vals, out_vals, refusal_given_in = [], [], []
for qid in scored_ids:
    for c in CONFIGS:
        key = (qid, c)
        if key not in cont:
            continue
        if gold_in_top5[c][qid]:
            in_vals.append(cont[key])
            refusal_given_in.append(int(corr[key]['is_refusal']))
        else:
            out_vals.append(cont[key])
mean_in, mean_out = np.mean(in_vals), np.mean(out_vals)
refusal_rate_in = np.mean(refusal_given_in)

p("## 1. Containment vs. gold-passage-in-top-5 (395-query scope, pooled)")
p(f"- Containment | gold in top-5 (n={len(in_vals)}): **{mean_in:.4f}**")
p(f"- Containment | gold NOT in top-5 (n={len(out_vals)}): **{mean_out:.4f}**")
p(f"- Refusal rate | gold in top-5 (n={len(refusal_given_in)}): **{refusal_rate_in*100:.1f}%**")
p()

# ---- 2. within-query difference ----
within_diffs = []
for qid in scored_ids:
    group_in, group_out = [], []
    for c in CONFIGS:
        key = (qid, c)
        if key not in cont:
            continue
        (group_in if gold_in_top5[c][qid] else group_out).append(cont[key])
    if group_in and group_out:
        within_diffs.append(np.mean(group_in) - np.mean(group_out))

p("## 2. Within-query containment difference (395-query scope)")
p(f"- Queries where gold-in-top5 status varies across configs: n=**{len(within_diffs)}**")
p(f"- Mean within-query difference (in minus out): **{np.mean(within_diffs):+.4f}**")
p()

# ---- 3. % queries where gold-in-top5 status flips per pair ----
p("## 3. % of queries where switching config flips gold-in-top5 status (395-query scope)")
flip_pcts = []
for ca, cb in PAIRS:
    flips = sum(1 for qid in scored_ids if gold_in_top5[ca][qid] != gold_in_top5[cb][qid])
    pct = flips / len(scored_ids) * 100
    flip_pcts.append(pct)
    p(f"- {SHORT[ca]} v {SHORT[cb]}: {flips}/{len(scored_ids)} = **{pct:.1f}%**")
p(f"- Range across all 6 pairs: **{min(flip_pcts):.1f}% to {max(flip_pcts):.1f}%**")
p()

# ---- 4. 0<F1<0.5 bucket / containment share ----
bucket_pairs = []
for qid in scored_ids:
    for c in CONFIGS:
        row = corr.get((qid, c))
        if row is None or row['is_refusal'] == '1' or row['f1'] == '':
            continue
        f1 = float(row['f1'])
        if 0 < f1 < 0.5:
            bucket_pairs.append((qid, c))
n_bucket = len(bucket_pairs)
n_bucket_contain = sum(1 for k in bucket_pairs if cont.get(k) == 1)
share = n_bucket_contain / n_bucket if n_bucket else float('nan')

p("## 4. Non-refusal answers with 0 < F1 < 0.5 (395-query scope, pooled)")
p(f"- Count: **{n_bucket}**")
p(f"- Of which containment=1: {n_bucket_contain} (**{share*100:.1f}%**)")
p()

# ---- 5. determinism check (pooled across 6 pairs, 500-query scope) ----
total_identical = 0
total_answer_match = 0
determinism_by_pair = []
for ca, cb in PAIRS:
    n_identical = n_ans_match = 0
    for qid in all_ids:
        top5_a = [str(x) for x in raw[ca][qid]['retrieved_ids'][:5]]
        top5_b = [str(x) for x in raw[cb][qid]['retrieved_ids'][:5]]
        if top5_a == top5_b:
            n_identical += 1
            if raw[ca][qid]['answer'] == raw[cb][qid]['answer']:
                n_ans_match += 1
    determinism_by_pair.append((SHORT[ca], SHORT[cb], n_identical, n_ans_match))
    total_identical += n_identical
    total_answer_match += n_ans_match

p("## 5. Determinism check: identical ordered top-5 -> identical answer? (500-query scope, pooled across 6 pairs)")
for a, b, n_i, n_a in determinism_by_pair:
    p(f"- {a} v {b}: identical top-5 = {n_i}, of which answer-identical = {n_a}")
p(f"- **Total identical-top-5 instances: {total_identical}**")
p(f"- **Of those, answer-identical: {total_answer_match} ({total_answer_match/total_identical*100:.1f}%)**" if total_identical else "- n/a")
p()

# ---- 6. C2 vs C4 overlap (500-query scope) ----
ca, cb = "config2_dense_rerank", "config4_hybrid_rerank"
n_identical = 0
shared_counts = []
for qid in all_ids:
    top5_a = [str(x) for x in raw[ca][qid]['retrieved_ids'][:5]]
    top5_b = [str(x) for x in raw[cb][qid]['retrieved_ids'][:5]]
    if top5_a == top5_b:
        n_identical += 1
    shared_counts.append(len(set(top5_a) & set(top5_b)))
pct_identical = n_identical / len(all_ids) * 100
mean_shared = sum(shared_counts) / len(shared_counts)

p("## 6. C2 vs C4 retrieval overlap (500-query scope)")
p(f"- Identical top-5 (exact order): {n_identical}/{len(all_ids)} = **{pct_identical:.1f}%**")
p(f"- Mean shared documents in top-5 (set overlap, any order): **{mean_shared:.2f}**")
p()

out_path = os.path.join(RESULTS_DIR, "per_query_checks_local.md")
with open(out_path, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"\nSaved: {out_path}")
