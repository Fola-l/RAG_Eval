# Per-Query Checks (Local Run)

Scope: `395-query` = the 395 of 500 sampled queries with a gold short answer (pooled across 4 configs where noted). `500-query` = the full sampled set.

## 1. Containment vs. gold-passage-in-top-5 (395-query scope, pooled)
- Containment | gold in top-5 (n=993): **0.5740**
- Containment | gold NOT in top-5 (n=587): **0.1261**
- Refusal rate | gold in top-5 (n=993): **23.6%**

## 2. Within-query containment difference (395-query scope)
- Queries where gold-in-top5 status varies across configs: n=**92**
- Mean within-query difference (in minus out): **+0.3351**

## 3. % of queries where switching config flips gold-in-top5 status (395-query scope)
- C1 v C2: 57/395 = **14.4%**
- C3 v C4: 58/395 = **14.7%**
- C1 v C3: 59/395 = **14.9%**
- C2 v C4: 10/395 = **2.5%**
- C1 v C4: 63/395 = **15.9%**
- C2 v C3: 58/395 = **14.7%**
- Range across all 6 pairs: **2.5% to 15.9%**

## 4. Non-refusal answers with 0 < F1 < 0.5 (395-query scope, pooled)
- Count: **487**
- Of which containment=1: 350 (**71.9%**)

## 5. Determinism check: identical ordered top-5 -> identical answer? (500-query scope, pooled across 6 pairs)
- C1 v C2: identical top-5 = 1, of which answer-identical = 1
- C3 v C4: identical top-5 = 0, of which answer-identical = 0
- C1 v C3: identical top-5 = 1, of which answer-identical = 1
- C2 v C4: identical top-5 = 189, of which answer-identical = 189
- C1 v C4: identical top-5 = 0, of which answer-identical = 0
- C2 v C3: identical top-5 = 1, of which answer-identical = 1
- **Total identical-top-5 instances: 192**
- **Of those, answer-identical: 192 (100.0%)**

## 6. C2 vs C4 retrieval overlap (500-query scope)
- Identical top-5 (exact order): 189/500 = **37.8%**
- Mean shared documents in top-5 (set overlap, any order): **3.93**

