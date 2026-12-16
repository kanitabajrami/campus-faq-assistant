# Collecting fresh student questions (Week 6)

Goal: test the system on questions I did not write, so the result does not depend on my own wording.
Target: 20 to 30 questions (fewer than 20 are reported as "too few to conclude").

## How to collect
1. Ask 5 to 10 classmates (or other students). Do **not** show them the FAQ or the system. Say only:
   "Imagine you want to ask the university's help assistant a question about studying at SEEU. Write 3 to 5 questions you really would ask."
2. Anonymous: no names, no student numbers, no personal data. If someone writes personal data, remove it.
3. Write each question exactly as received (typos and all). Do not rephrase and do not fix grammar.
4. Put them in `data/fresh_questions.csv` (copy `data/fresh_questions_template.csv`): `query_id` F-001, F-002, ...; `collected_from` such as "classmate, anonymous".

## Label afterwards, before running the system
5. For each question fill `expected_faq_id`: the FAQ id that answers it (several joined with `|` if two are acceptable) or `OUT_OF_SCOPE`.
   Look only at `data/faq.csv`; do **not** run the system first. If you cannot decide, ask a second person and write the disagreement in `notes`.
6. Do not delete questions the system gets wrong, and do not edit the FAQ to make a question match. Keep a copy of the CSV before running.

## Run (real models needed)
```
pip install -r requirements.txt -r requirements-models.txt
python scripts/score_fresh_questions.py data/fresh_questions.csv
```
Thresholds are the locked Week 5 values (and the tentative 'agree' rule); nothing is tuned on these questions.
Results are written to `results/final/fresh_questions_summary.md`, plus one row per question and method in `fresh_questions_per_question.csv`.

## How to report
Report every number as it comes out, with the confidence interval, and the count of questions.
If the result is worse than on my own questions, say so. Until this file exists, the report states "fresh-question test: not yet done".
