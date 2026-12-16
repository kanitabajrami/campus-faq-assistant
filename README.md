# Campus FAQ Assistant

Individual project for **ECS-609 Introduction to Artificial Intelligence** (South East European University, Prof. Azir Aliu).
Author: Kanita Bajrami.

A student types a question about the university (registration, exams, fees, library, Erasmus, ...). The assistant
**finds the best matching entry in a verified FAQ of 134 entries and shows its stored answer, or says
"I could not find a reliable answer" and points to the official SEEU website or office.** It never writes new
answer text: no generative AI and no prompt are used. Five retrieval methods (one non-AI baseline and four
others) were compared in a controlled experiment on the same data, test questions and accept rule.

> This README describes what exists **today**. Items that are not finished or not verified are listed in
> [Status and known issues](#status-and-known-issues). Nothing below is claimed without a file in this repository that shows it.

---

## 1. Quick start

Requires Python 3.10 or newer. Commands are for Windows PowerShell; on macOS/Linux use `python3` and `source .venv/bin/activate`.

```powershell
git clone https://github.com/kanitabajrami/campus-faq-assistant.git
cd campus-faq-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python tests/run_all_tests.py                    # run every test suite (section 6); needs no neural models
python scripts/ask.py "How do I sign up for courses?"   # ask from the command line
streamlit run app.py                             # start the web page (opens in the browser)
python scripts/build_db.py                       # optional: creates the SQLite data model (db/campus_faq.db)
```

Without the neural models installed, the assistant **falls back to TF-IDF and says so** (a note in the app and in the
command-line output). For the real final prototype (V3):

```powershell
pip install -r requirements-models.txt          # PyTorch + sentence-transformers; first run downloads about 100 MB
python scripts/verify_models.py                 # checks that the prototype reproduces the stored Colab V3 results
python scripts/run_demo.py                      # runs the 10 demonstration questions (data/demo_questions.csv)
```

The neural methods (V2 embeddings, V3 cross-encoder) are **not** needed for the tests or for re-computing the experiment
results (section 5). They were run once in Google Colab (`notebooks/run_models_colab.ipynb`).

---

## 2. How it works

```
question ──> validate input ──> retrieve ──> accept rule ──> answer  (+ source URL, verification date)
 (text)      (length, letters,   best FAQ     score >=           │
             control chars)      + score      threshold?         └─ no: fallback message + 3 closest FAQ questions
                                                                  │
                                      masked log row (e-mail / long digit sequences removed) + review flag
```

* **Accept rule (identical for every method):** answer only if the best score is at or above the method's threshold
  and above zero. Otherwise fall back. Thresholds are chosen on the *tuning* half of the test questions only.
* **Human oversight:** low-confidence answers and "no match" questions are flagged for staff review; the student can
  rate an answer (thumbs up/down).
* **Prototype (Week 6):** `app.py` / `assistant.py` run the method in `config.json` (**V3 hybrid** by default) next to the
  keyword baseline (no AI), with the five locked thresholds from the Week 5 experiment. If the neural models cannot be
  loaded, it runs TF-IDF and shows a visible note. A low score gives a **"contact this office" message** that names the
  closest topic and its official source link; it never invents contact details. Below that it shows a **"Did you mean"** list of up to 6 FAQ entries (the second model's favourite plus the re-ranked top 5), each openable with its answer and source, so a student can reach the right entry even when the system is not confident enough to answer by itself.
* **Accept rule:** `config.json` has `"acceptance_rule"`: `"threshold"` = the locked Week 5 rule (V3 score >= 0.805, confirmed
  on the final half); `"agree"` = **tentative**: V2 and V3 must pick the same entry and V3 >= 0.5. It was chosen on the tuning
  half only to reduce near-miss acceptances (`results/week6/`). Its evidence is 1 to 2 questions and it is **not confirmed**
  on questions written by other people. Set it to `"threshold"` to use only the confirmed rule.

### The five methods (all share the interface `rank(question) -> [(faq_id, score), ...]`)

| Method | AI? | How it scores a FAQ entry | Code |
|---|---|---|---|
| Keyword baseline | no | number of shared content words (stop-words removed) | `retrieval/keyword.py` |
| V1 TF-IDF | classical ML | TF-IDF weights + cosine similarity (scikit-learn) | `retrieval/tfidf.py` |
| BM25 | classical ML | BM25 ranking function (`rank_bm25`) | `retrieval/bm25.py` |
| V2 embeddings ("semantic search") | yes, pretrained | `all-MiniLM-L6-v2` sentence embeddings + cosine similarity | `retrieval/semantic.py` |
| V3 hybrid | yes, pretrained | BM25 + V2 merged by reciprocal rank fusion, top 5 re-read by cross-encoder `ms-marco-MiniLM-L-6-v2` | `retrieval/hybrid.py` |

All models are **pretrained and used unchanged**. Nothing was trained or fine-tuned in this project, so no model has
seen the test questions.

---

## 3. Results of the controlled experiment (final half: 150 questions, 103 in scope, 47 out of scope)

Run once, after the thresholds were locked (`results/week5/plain/lock.json`, false-acceptance cap 10%).

| Method | Threshold | Overall accuracy | In-scope answer accuracy | False-acceptance rate | Median ms |
|---|---|---|---|---|---|
| Keyword baseline | 3 | 51.3% | 33.0% | 8.5% | 0.1 |
| V1 TF-IDF | 0.68 | 48.7% | 32.0% | 14.9% | 1.1 |
| BM25 | 6.5 | 59.3% | 44.7% | 8.5% | 0.3 |
| V2 embeddings | 0.59 | 76.7% | 74.8% | **19.1%** | 7.7 |
| V3 hybrid | 0.805 | 76.7% | 70.9% | 10.6% | 19.4 |

**Decision (pre-registered rule: gain of at least 15 points AND McNemar p < 0.05 AND false-acceptance at most the
locked cap): mixed.** V2 gains +41.8 points over the keyword baseline (p < 0.001) but its false-acceptance rate (19.1%)
exceeds the 10% cap, so it does not meet the rule. V3 is safer (10.6%, one question above the cap) and is the
recommended method. See `results/week5/plain/` for every table and `docs/experiment_protocol.md` for the protocol.

Re-compute these numbers from the stored rankings (no models needed):

```powershell
python scripts/reproduce_experiment.py          # main result;  "alias" as argument for the alias condition
```

---

## 4. Repository map

```
app.py                      Streamlit page (streamlit run app.py)
config.json                 method, accept rule and the five locked thresholds read by the prototype
requirements.txt            core dependencies;  requirements-models.txt = + sentence-transformers
src/campus_faq/
    baseline.py             non-AI keyword baseline, FAQ loading and cleaning, stop-words
    assistant.py            prototype core: validation, method choice + fallback, accept rules, contact message, PII masking, logging, review flag
    retrieval/              the five methods (one file each), factory.py (build one by name), stand-in encoders for tests
    evaluation/
        metrics.py          accept rule, outcome per question, KPIs, Wilson interval, error categories
        validate.py         checks the question file (ids, labels, duplicates, quotas)
        split.py            tuning / final split, run once (seed 42)
        rank.py             step A: rank every question with every method (needs the models)
        experiment.py       step B: tune -> lock -> final (refuses to skip the lock or to run the final twice)
scripts/                    command-line entry points for the modules above, plus build_db.py,
                            reproduce_experiment.py, make_charts.py, make_test_log_xlsx.py;
                            Week 6: verify_models.py, run_demo.py, score_fresh_questions.py,
                            explore_near_miss_rules.py, make_final_kpis.py
data/
    faq.csv                 134 FAQ entries (question, answer, category, source URL, date verified)
    faq_aliases.csv         79 alternative phrasings of 30 entries (second experiment condition)
    test_questions_week5.csv  302 labelled test questions with the tuning/final split
    split_manifest_week5.json seed and counts of the split
    demo_questions.csv      10 demonstration questions with the correct answer (not part of any KPI)
    fresh_questions.csv           27 anonymous questions from friends, with labels (see section 7)
    fresh_questions_template.csv  empty template for further questions
    faq_extra.csv           empty template for FAQ entries added after the evaluation (never measured)
    synthetic_*.csv         small synthetic sets used by the early baseline tests
    archive/                frozen inputs of earlier weeks (Week 4: 60-entry FAQ and 168 test questions)
db/schema.sql               database schema (the .db file itself is generated)
results/week4/              Week 4 results (frozen);  results/week5/plain|alias/  Week 5 results, rankings, model logs
results/week6/              near-miss rule exploration (tuning-half selection)
results/final/              final KPI table with provenance (make_final_kpis.py); real-model checks appear here once run
logs/                       submitted weekly test logs (Week 2-5), Final_Test_Log/Summary, Defect_Log; logs/last_run/ is generated
docs/                       experiment protocol, question change record, list of AI-written question ids
evidence/                   screenshots and charts used in the reports
notebooks/run_models_colab.ipynb   the only notebook: runs the real models in Colab (stored without outputs)
tests/                      test suites (section 6)
```

**Generated, not tracked in Git** (rebuilt by the commands above): `db/campus_faq.db`, `logs/*.xlsx`,
`logs/query_log.csv`, `logs/feedback.csv`, `logs/last_run/`.

**Earlier iterations live in Git history, not in duplicate files.** The tag `week5` is the frozen state submitted for
Week 5 (previous file layout, including the Week 2 and Week 4 notebooks, the Week 4 evaluation script `src/evaluate.py`
and the stored database). Week 4 results were re-computed from that tag and match `results/week4/`:

```powershell
git checkout week5
python src/evaluate.py          # rewrites results/*.csv and config.json for Week 4 (60-entry FAQ)
git checkout -- .               # discard the regenerated files
git checkout main               # back to the current version
```

---

## 5. Reproducing the experiment from scratch

1. `python scripts/validate_questions.py data/test_questions_week5.csv` checks the question file.
2. `python scripts/make_split.py` creates the tuning/final split (seed 42). It refuses to run again; the split in the
   repository was made once.
3. Run `notebooks/run_models_colab.ipynb` in Google Colab (GPU) to rank the questions with the real models; it writes
   `rankings_*.json` and `model_log.json`.
4. `python scripts/run_experiment.py tune  --dir results/week5/plain --questions data/test_questions_week5.csv`
   shows the thresholds each method would get for several false-acceptance caps (tuning half only).
5. `python scripts/run_experiment.py lock  --dir ... --questions ... --far 0.10` freezes cap and thresholds.
6. `python scripts/run_experiment.py final --dir ... --questions ...` scores the final half, once. Both the lock and
   the final step refuse to overwrite earlier results without `--force`.

---

## 6. Tests

```powershell
python tests/run_all_tests.py
```

Individual suites: `tests/test_baseline.py` (Week 2: non-AI baseline, data cleaning), `tests/test_assistant.py` (Week 3:
validation, errors, logging), `tests/test_protocol.py` (Week 4: boundaries, privacy, data integrity),
`tests/test_experiment.py` (Week 5: experiment pipeline and guards) and `tests/test_final.py` (Week 6: final data, V3 prototype
wiring, contact message, fallback, logging, reproducibility). Several suites use stand-in models: they test the **code**, not
the AI quality. The Week 2 to 4 suites run on the small FAQs they were written for (fixtures / archived data).
`tests/known_limitations.csv` lists failures that are documented limitations of a method (14 in total), so the runner separates
**pass / known limitation / defect**. Test logs go to `logs/last_run/`; the final run is saved as `logs/Final_Test_Log.csv`
and `logs/Final_Test_Summary.csv` (before and after corrections); defects are in `logs/Defect_Log.csv`.

---

## 7. Status and known issues

| Item | Status | Evidence / note |
|---|---|---|
| Five methods implemented and compared | done, verified | `results/week5/plain/`, byte-identical re-computation by `scripts/reproduce_experiment.py` |
| Real models actually run (not stand-ins) in the experiment | done | `results/week5/plain/model_log.json` (`stub_models: false`, Colab GPU) |
| Prototype uses V3 (config, fallback, contact message, accept rules) | done, **verified with the real models** | wiring: `tests/test_final.py` (stand-in models). Real V3: `scripts/verify_models.py`, run 2026-12-16 on the author's Windows PC (CPU, Python 3.14.3, sentence-transformers 6.3.0): 150 of 150 accept decisions and top-1 entries identical to the stored Colab run, max score difference 0.0005 (`results/final/prototype_check.json`) |
| `config.json` thresholds | fixed (DEF-W6-06) | all five equal the locked values in `results/week5/plain/lock.json` (test T-F04) |
| Older test suites on the final data | fixed (DEF-W6-01) | `logs/Final_Test_Summary.csv`; 14 known limitations, 0 unclassified defects |
| Value decision of the experiment | **mixed** | V2 gains 41.8 in-scope points over keyword (McNemar p < 0.001) but its false acceptance (19.1%) is above the 10% cap; V3 (10.6%) is also slightly above it. V3 vs V2 is not significantly different (p = 0.52) |
| Near-miss reduction (rule 'agree') | tentative, **unconfirmed** | tuning half: 3 vs 4 near-miss acceptances of 25; final half (info only): 2 vs 4 |
| Test questions written by other people | **done, small and not independent** | 27 anonymous questions from friends (`data/fresh_questions.csv`), all in scope. Labels were assigned by the author's assistant from the FAQ text **after** the author had tried the system by hand; F-005 and F-006 are flagged `[CHECK LABEL]`. With the real V3 (`scripts/diagnose_fresh.py`, author's PC, 2026-12-16): V3's top choice is the right entry for 14 of 27; 6 are answered automatically under the tentative rule 'agree'; the right entry is shown as the answer or in the 'Did you mean' list for **22 of 27**; 3 are not in V3's top 10. Because all 27 are in scope, false acceptance cannot be measured on them. Fixes made after seeing them need a new test on other questions |
| FAQ content against the live SEEU website | **partly verified** | entries FAQ003, FAQ011 and FAQ012 (registration process) have not been checked against SEEU's actual procedure |
| Extra FAQ entries (`data/faq_extra.csv`) | empty template | any entry added there is not part of the evaluated FAQ and counts in no KPI |
| SQLite database in the runtime path | not used | `db/schema.sql` and `scripts/build_db.py` are a data-model deliverable only; the prototype reads `data/faq.csv` |
| Live deployment, user study, Albanian-language support | not done / out of scope | the assistant is English only; the app has not been used by real students |
| Defects | 0 open | 11 logged, all fixed and retested (`logs/Defect_Log.csv`) |

### Limitations of the experiment
* Small samples: 47 out-of-scope questions per half, so one question moves a false-acceptance rate by 2.1 points.
  V2's false-acceptance rate was 6.4% on the tuning half and 19.1% on the final half.
* Some labels are debatable (a few near-miss questions could be argued either way); they were left unchanged after the final run.
* Paraphrases and near-miss questions were written by the author and an AI assistant, so their wording may be easier or harder than real student wording.
* Latency was measured in one Colab session (the neural methods on a GPU), so it is not representative of a student laptop.

### Privacy
The query log masks e-mail addresses and digit sequences of four or more digits before writing and is not tracked in
Git (in this project only test questions were typed into the app). The FAQ contains public university information; no
student data is used.

### AI-use disclosure (summary; the full statement is in the final report)
An AI assistant (Claude, Anthropic) helped with code, documentation and report drafting, and drafted 87 of the 302 test
questions (ids in `docs/ai_written_question_ids.txt`), 74 of the 134 FAQ entries and the alias phrasings; the author
checked and edited them. The retrieval methods themselves use pretrained models (MiniLM embeddings, MS MARCO cross-encoder),
used unchanged (no training or fine-tuning), and no generative model.
