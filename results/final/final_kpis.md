# Final KPI results

## 1. Week 5 experiment, final half (150 questions: 103 in scope, 47 out of scope). Source: `results/week5/plain/final_summary.csv`
Thresholds locked 2026-12-09T20:56:15+00:00 on the tuning half; the final half was run once. False-acceptance cap = 10%.

| Method | Overall accuracy | In-scope answer accuracy | Precision | False acceptance | Meets 10% cap | Median ms |
|---|---|---|---|---|---|---|
| Reference: keyword (no AI) | 51.3% (43.4%-59.2%) | 33.0% | 85.0% | 8.5% | yes | 0.1 |
| V1: TF-IDF | 48.7% (40.8%-56.6%) | 32.0% | 71.7% | 14.9% | NO | 1.1 |
| BM25 (component) | 59.3% (51.3%-66.9%) | 44.7% | 79.3% | 8.5% | yes | 0.3 |
| V2: embeddings | 76.7% (69.3%-82.7%) | 74.8% | 78.6% | 19.1% | NO | 7.7 |
| V3: BM25+embeddings+cross-encoder | 76.7% (69.3%-82.7%) | 70.9% | 87.9% | 10.6% | NO | 19.4 |

Methods within the false-acceptance cap on the final half: Reference: keyword (no AI), BM25 (component). Methods above it: V1: TF-IDF, V2: embeddings, V3: BM25+embeddings+cross-encoder.

## 2. Near-miss reduction (Week 6). Source: `results/week6/near_miss_rules.csv`
Rules and parameters were chosen on the **tuning half only**. The final half had already been used once, so its numbers below are information only, not a confirmed result.

| Rule | Tuning accuracy / false acceptance / near-misses accepted | Adopted by pre-stated criteria | Final half, info only: accuracy / false acceptance / near-misses accepted |
|---|---|---|---|
| A_baseline {"t": 0.805} | 76.3% / 8.5% / 4/25 | n/a (reference) | 76.7% / 10.6% / 4/25 |
| B_agree {"t": 0.5} | 77.6% / 6.4% / 3/25 | True | 77.3% / 4.3% / 2/25 |
| C_v2floor {"t": 0.5, "s": 0.58} | 79.0% / 8.5% / 4/25 | False | 75.3% / 10.6% / 4/25 |
| D_margin {"t": 0.805, "m": 0.0} | 76.3% / 8.5% / 4/25 | False | 76.7% / 10.6% / 4/25 |

Rule B ('agree') differs from the locked rule by 1 to 2 near-miss questions out of 25; that is too little evidence to call it an improvement. It stays **tentative** until fresh questions confirm it.

## 3. Prototype with the real V3 model
**UNVERIFIED.** `scripts/verify_models.py` has not been run with the real models, so the prototype's real V3 behaviour is not confirmed by this repository. Only its wiring is tested (tests/test_final.py, stand-in models).

## 4. Fresh student questions
**NOT DONE.** `data/fresh_questions.csv` does not exist yet; no claim is made about performance on questions written by other students.

## 5. Test results (source: `logs/Final_Test_Log.csv`)

| Suite | Pass | Known limitations | Defects |
|---|---|---|---|
| baseline | 47 | 11 | 0 |
| assistant | 34 | 3 | 0 |
| protocol | 44 | 0 | 0 |
| experiment | 21 | 0 | 0 |
| final | 24 | 0 | 0 |
