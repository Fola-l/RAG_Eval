"""
scripts/f1_equivalence_check.py

Equivalence-style analysis on token-F1 for the 395 scored queries, all six
config pairs: paired mean difference, a 90% paired-bootstrap CI (5,000
resamples, seed=42), an equivalence margin (= max(|lower|, |upper|) of that
CI), and a minimum detectable effect (MDE) at 80% power / two-sided alpha=0.05
(MDE = 2.8016 * SD(paired diff) / sqrt(n)).

No equivalence/TOST/margin/MDE script previously existed anywhere in this
repo for F1 (confirmed by exhaustive grep during the prior verification
pass) — this script was written specifically to check Table V of the paper
against the actual per-query F1 data in correctness_per_query_local.csv.

Output: results/f1_equivalence_local.csv
Prints each pair's values and flags any deviation > 0.002 from the paper's
stated Table V figures (only C2-C1 is hardcoded here as a known reference
point: diff +0.003, margin 0.027, MDE 0.041 — the other five pairs are
reported but have no independently-confirmed Table V value to compare
against in this repo).
"""

import os, csv, math
import numpy as np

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

N_BOOT = 5000
SEED   = 42
MDE_FACTOR = 2.8016   # z_(alpha/2=0.025) + z_(beta, 80% power), two-sided alpha=0.05

# Known Table V reference point (C2-C1) to sanity-check this script against.
# No other pair's Table V values are independently available in this repo.
TABLE_V_REFERENCE = {
    ("config2_dense_rerank", "config1_dense"): {"diff": 0.003, "margin": 0.027, "mde": 0.041},
}

f1_by_config = {c: {} for c in CONFIGS}
with open(os.path.join(RESULTS_DIR, "correctness_per_query_local.csv")) as f:
    for row in csv.DictReader(f):
        if row['f1'] == '':
            continue
        f1_by_config[row['config']][row['query_id']] = float(row['f1'])

rows = []
print(f"{'Pair':<8} {'n':>4} {'Diff':>8} {'90% CI':>22} {'Margin':>8} {'SD':>8} {'MDE':>8}")
for ca, cb in PAIRS:
    qids = sorted(set(f1_by_config[ca]) & set(f1_by_config[cb]))
    xa = np.array([f1_by_config[ca][q] for q in qids])
    xb = np.array([f1_by_config[cb][q] for q in qids])
    n = len(xa)
    diffs = xa - xb
    mean_diff = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))

    rng = np.random.default_rng(SEED)
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        boot[i] = np.mean(xa[idx]) - np.mean(xb[idx])
    lower, upper = np.percentile(boot, [5, 95])   # 90% CI
    margin = max(abs(lower), abs(upper))
    mde = MDE_FACTOR * sd / math.sqrt(n)

    rows.append({
        "config_a": SHORT[ca], "config_b": SHORT[cb], "n": n,
        "diff": round(mean_diff, 4), "ci_lower_90": round(float(lower), 4),
        "ci_upper_90": round(float(upper), 4), "margin": round(margin, 4),
        "sd_diff": round(sd, 4), "mde": round(mde, 4),
    })
    print(f"{SHORT[ca]}v{SHORT[cb]:<4} {n:>4} {mean_diff:>+8.4f} "
          f"[{lower:>+7.4f}, {upper:>+7.4f}] {margin:>8.4f} {sd:>8.4f} {mde:>8.4f}")

    ref = TABLE_V_REFERENCE.get((ca, cb)) or TABLE_V_REFERENCE.get((cb, ca))
    if ref is not None:
        # Table V reference is stated as "C2-C1" i.e. diff = mean(C2) - mean(C1)
        computed_diff = mean_diff if (ca, cb) == ("config2_dense_rerank", "config1_dense") else -mean_diff
        for key, claimed in ref.items():
            computed = {"diff": computed_diff, "margin": margin, "mde": mde}[key]
            delta = abs(computed - claimed)
            flag = "  <-- DIFFERS >0.002" if delta > 0.002 else "  OK"
            print(f"    Table V check [{key}]: claimed={claimed:+.4f} computed={computed:+.4f} delta={delta:.4f}{flag}")

out_path = os.path.join(RESULTS_DIR, "f1_equivalence_local.csv")
fields = ["config_a", "config_b", "n", "diff", "ci_lower_90", "ci_upper_90", "margin", "sd_diff", "mde"]
with open(out_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f"\nSaved: {out_path}")
