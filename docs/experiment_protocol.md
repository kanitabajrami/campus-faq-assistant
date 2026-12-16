# Week 5 Experiment Protocol (written before any Week 5 result exists)

Status: FINAL. The false-acceptance cap was locked at 10% on 9 Dec 2026, 20:56 UTC (`lock.json`), after seeing tuning curves only. Scope decision (9 Dec 2026): applicants (admissions) are in scope.

## 1. Experimental question
Does AI-based retrieval answer more campus FAQ questions correctly than the non-AI keyword baseline and TF-IDF, at a comparable false-acceptance rate?

Secondary question: does hybrid retrieval with reranking (V3) add anything beyond sentence embeddings alone (V2)?

## 2. Hypothesis
H1: Semantic retrieval (V2) answers at least 15 percentage points more in-scope questions correctly than both the keyword baseline and TF-IDF, at the locked false-acceptance rule.
H0: The gain is below 15 points or not statistically significant.

## 3. Methods (same FAQ, same questions, same decision interface)
- Reference: keyword-overlap baseline (non-AI)
- V1: TF-IDF + cosine similarity
- V2: Sentence Transformers (all-MiniLM-L6-v2) + cosine similarity
- V3: BM25 + Sentence Transformers candidates -> Cross-Encoder rerank

## 4. Data
- FAQ: frozen before the final run (134 entries; file kept unchanged in the repository).
- Question set: 302 questions written by the project author and, for 87 of them, by an AI assistant (Claude); IDs in `docs/ai_written_question_ids.txt`. Split into a tuning half and a final half (seeded split, manifest saved). Old Week 4 final set kept for reference only.
- Scope: current students and applicants (admissions) are in scope.

## 5. Decision rules (fixed before the final run)
- Threshold selection: for each method, the highest tuning accuracy whose false-acceptance rate (FAR) is within the locked limit. Candidate limit: 10% (recommended). May be reviewed using TUNING-set curves only; must be locked in writing before the final run.
- One final run per method on the final set. No re-tuning after seeing final results.
- Primary comparison: in-scope answer accuracy (recall) and top-1, V2 vs reference and V2 vs V1.
- Significance: exact McNemar test, p < 0.05, computed on the IN-SCOPE final questions for the value decision (all-question McNemar is also reported), plus Wilson 95% confidence intervals.
- False-acceptance condition: the final-set false-acceptance rate of V2 must be at or below the locked cap.
- Enforcement in code: `scripts/run_experiment.py final` refuses to run without `lock.json` and refuses to run twice (unless `--force`, which would have to be disclosed). Data files are not checked by hash; the rule is that the FAQ, aliases and questions were not edited after the split, and the git history shows this.
- VALUE DECISION: the AI provides measurable value only if the gain is at least 15 points AND McNemar p < 0.05 AND FAR is within the locked limit. Otherwise the result is reported as mixed or no measurable value.

## 6. Metrics
Top-1 accuracy, precision, recall (in-scope answer accuracy), F1, correct rejection of unrelated and near-miss out-of-scope questions (1 - FAR), top-3, median/p95 latency, setup cost.

## 7. Known limitations to report
Small FAQ and test set (wide confidence intervals), questions written by the project author, English only, one university, pretrained models not fine-tuned.

## 8. Alias condition (second, clearly labelled condition)
- Main experiment = plain FAQ (one question per entry). Second condition = the same FAQ plus aliases (`data/faq_aliases.csv`): extra phrasings that point to the same answer; an entry's score is the best score of its question or any alias.
- Aliases were written on 9 Dec 2026 from the FAQ entries alone, BEFORE any test question existed, for 30 hub entries chosen by topic (topics students ask about in many different words). They were not chosen or edited using any test question, any method result or any failure.
- One alias was removed during review because it was too close to a neighbouring entry (FAQ133). Nothing else was changed.
- All methods use the same aliases. Both conditions are reported; the plain FAQ is the primary result and the alias result shows how much aliasing helps each method.
- Frozen together with the FAQ and the question set (files not edited after the split; the git history shows this).

## 9. What happened after the lock (added after the final run, for transparency)
- Locked cap: 10%. Final run executed once on the plain FAQ and once on the alias condition, using the thresholds in `lock.json`.
- Result against the rule above: V2 gain +41.8 points over keyword and +42.7 over TF-IDF, McNemar p < 0.001 for both, but V2 false-acceptance 19.1% > 10%. Value decision for V2 under the pre-registered rule: NOT met.
- Exploratory only, run after seeing the final result and not used for the decision: the same final split scored with caps of 5% and 15% (folders `sensitivity_cap5_EXPLORATORY`, `sensitivity_cap15_EXPLORATORY`).
- Change made before any final run: the data-hash checks in the scripts were removed (see section 5, enforcement).
