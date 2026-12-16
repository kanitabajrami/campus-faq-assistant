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

python scripts/build_db.py    # optional: creates the SQLite data model (db/campus_faq.db); the app itself reads data/faq.csv
streamlit run app.py                             # 2. start the web page (opens in the browser)
python scripts/ask.py "How do I sign up for courses?"   # or ask from the command line
python tests/run_all_tests.py                    # 3. run every test suite (see section 6)
```

The neural methods (V2 embeddings, V3 cross-encoder) need `pip install -r requirements-models.txt` (PyTorch, a large
download). They are **not** needed for the app, the tests or for re-computing the experiment results
(section 5). They were run once in Google Colab (`notebooks/run_models_colab.ipynb`).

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
* **Prototype today:** `app.py` / `assistant.py` run **TF-IDF (AI) next to the keyword baseline (no AI)**.
  The neural methods are evaluated in the experiment but are **not yet wired into the app** (see known issues).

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
config.json                 thresholds read by the prototype (see known issues)
requirements.txt            core dependencies;  requirements-models.txt = + sentence-transformers
src/campus_faq/
    baseline.py             non-AI keyword baseline, FAQ loading and cleaning, stop-words
    assistant.py            prototype core: validation, retrieval, fallback, PII masking, logging, review flag
    retrieval/              the five methods (one file each) + stand-in encoders for tests
    evaluation/
        metrics.py          accept rule, outcome per question, KPIs, Wilson interval, error categories
        validate.py         checks the question file (ids, labels, duplicates, quotas)
        split.py            tuning / final split, run once (seed 42)
        rank.py             step A: rank every question with every method (needs the models)
        experiment.py       step B: tune -> lock -> final (refuses to skip the lock or to run the final twice)
scripts/                    command-line entry points for the modules above, plus build_db.py,
                            reproduce_experiment.py, make_charts.py, make_test_log_xlsx.py
data/
    faq.csv                 134 FAQ entries (question, answer, category, source URL, date verified)
    faq_aliases.csv         79 alternative phrasings of 30 entries (second experiment condition)
    test_questions_week5.csv  302 labelled test questions with the tuning/final split
    split_manifest_week5.json seed and counts of the split
    synthetic_*.csv         small synthetic sets used by the early baseline tests
    archive/                frozen inputs of earlier weeks (Week 4: 60-entry FAQ and 168 test questions)
db/schema.sql               database schema (the .db file itself is generated)
results/week4/              Week 4 results (frozen);  results/week5/plain|alias/  Week 5 results, rankings, model logs
logs/                       submitted weekly test logs (Week 2-5) and the defect log; logs/last_run/ is generated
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

Individual suites: `tests/test_baseline.py` (non-AI baseline, data cleaning), `tests/test_assistant.py` (prototype:
validation, errors, logging), `tests/test_protocol.py` (boundary cases, privacy, data integrity),
`tests/test_experiment.py` (experiment pipeline and its guards, using stand-in models: it tests the **code**, not the AI quality).
Test logs are written to `logs/last_run/` so that re-running never overwrites the submitted weekly logs.

---

## 7. Status and known issues

| Item | Status | Evidence / note |
|---|---|---|
| Five methods implemented and compared | done, verified | `results/week5/plain/`, byte-identical re-computation by `scripts/reproduce_experiment.py` |
| Real models actually run (not stand-ins) | done | `results/week5/plain/model_log.json` (`stub_models: false`, Colab GPU) |
| Experiment pipeline code | done, tested | `tests/test_experiment.py` (21 of 21 pass) |
| Prototype uses V2 or V3 | **not done** | `app.py` still runs TF-IDF next to the keyword baseline |
| `config.json` thresholds | **stale** | still the Week 4 values (60-entry FAQ); the Week 5 locked values are in `results/week5/plain/lock.json` |
| Older test suites (baseline, assistant, protocol) on the final 134-entry data | **partly failing** | they were written for the smaller FAQs of earlier weeks and rely on `config.json`; `test_protocol.py` stops at D08 because `data/split_manifest.json` (Week 4) is not in the repository. Being corrected and re-tested; see `logs/Defect_Log.csv` (DEF-W6-01) |
| Test questions written by other people | **not done** | all 302 questions were written by the author and an AI assistant (87 of 302); a second set from other students is planned |
| FAQ content against the live SEEU website | **partly verified** | entries FAQ003, FAQ011 and FAQ012 (registration process) have not been checked against SEEU's actual procedure |
| SQLite database in the runtime path | not used | `db/schema.sql` and `scripts/build_db.py` are a data-model deliverable only; the prototype reads `data/faq.csv` |
| Live deployment, user study, Albanian-language support | not done / out of scope | the assistant is English only |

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
checked and edited them. The retrieval methods themselves use pretrained models (MiniLM embeddings, MS MARCO cross-encoder)
and no generative model.
