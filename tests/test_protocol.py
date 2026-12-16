"""Protocol tests (written in Week 4): normal, boundary and exceptional cases, data integrity, privacy and oversight.
Expected values were written down before running (what a correct system should do).
Writes logs/last_run/protocol_tests.csv.   Run:  python tests/test_protocol.py
"""
import csv
import os
import hashlib
import json
import re
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGDIR = Path(os.environ.get("TEST_LOG_DIR", ROOT / "logs" / "last_run"))   # re-running never overwrites the submitted weekly logs
LOGDIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
from campus_faq import assistant as A  # noqa: E402
from campus_faq.assistant import FAQAssistant, mask_pii, validate_question  # noqa: E402
from campus_faq.baseline import load_faq, normalize  # noqa: E402
from campus_faq.evaluation.experiment import select  # noqa: E402
from campus_faq.evaluation.metrics import decide, outcome  # noqa: E402
from campus_faq.retrieval import KeywordRetriever, TfidfRetriever, build_docs  # noqa: E402

GRIDS = {"keyword_baseline": [1, 2, 3, 4], "tfidf": [round(x, 2) for x in np.arange(0.01, 0.81, 0.01)]}


def select_threshold(questions, ranks, grid):
    """Tuning rule of the protocol: max overall accuracy with false acceptance <= 10 %, ties -> smallest threshold."""
    return (select(questions, ranks, grid, 0.10)[0]["threshold"],)


def load_questions():
    rows = list(csv.DictReader(open(ROOT / "data" / "archive" / "test_questions_week4.csv", encoding="utf-8")))
    for r in rows:
        r["expected"] = set(r["expected_faq_id"].split("|"))
    return rows


def keyword_baseline(rows):
    return KeywordRetriever(build_docs(rows), [r["faq_id"] for r in rows])


def tfidf(rows):
    return TfidfRetriever(build_docs(rows), [r["faq_id"] for r in rows])

TMP = Path(tempfile.mkdtemp())
LOG = []


def record(tid, cat, desc, inp, expected, actual, notes=""):
    LOG.append({"test_id": tid, "category": cat, "description": desc, "input": inp, "expected": expected,
                "actual": actual, "status": "PASS" if expected == actual else "FAIL", "notes": notes,
                "date": date.today().isoformat()})


def label(r):
    if r["status"] == "ok":
        return r["ai"]["predicted_faq_id"]
    if r["status"] == "no_match":
        return "NO_MATCH (fallback)"
    return f"{r['status'].upper()}:{r.get('error_code', '')}".rstrip(":")


# Week 4 suite: it tests the Week 4 system, so it runs on the archived Week 4 FAQ (60 entries) and the archived
# Week 4 config (TF-IDF 0.74). The final FAQ (134 entries) is covered by tests/test_final.py (DEF-W5-01, DEF-W6-01).
W4_FAQ = ROOT / "data" / "archive" / "faq_week4_60.csv"
W4_CONFIG = ROOT / "data" / "archive" / "config_week4.json"
faq_rows, _ = load_faq(W4_FAQ)
func = FAQAssistant(method="tfidf", faq_path=W4_FAQ, threshold=0.20, log_path=None)          # functional tests: fixed threshold 0.20
cfg = json.load(open(W4_CONFIG))
strict = FAQAssistant(method="tfidf", faq_path=W4_FAQ, threshold=cfg["tfidf_threshold"], log_path=None)   # Week 4 tuned, strict

# ---------------- Normal cases ----------------
for tid, desc, q, exp in [
    ("N01", "Exact FAQ question (exams)", "Where can students find the exam schedule?", "FAQ002"),
    ("N02", "Exact FAQ question (online payment)", "How can students pay their invoices online?", "FAQ009"),
    ("N03", "Exact FAQ question (credits)", "How many ECTS credits are required to graduate?", "FAQ007"),
    ("N04", "Exact FAQ question (library hours)", "What are the library opening hours?", "FAQ054"),
    ("N05", "Exact FAQ question (Erasmus+ duration)", "How long does an Erasmus+ study exchange last?", "FAQ031"),
    ("N06", "Unrelated question gets the fallback", "What is the best pizza in town?", "NO_MATCH (fallback)")]:
    record(tid, "Normal case", desc, q, exp, label(func.ask(q)), "threshold 0.20")
record("N07", "Normal case", "Exact question answered in strict mode (tuned threshold from config.json)",
       "Where can students find the exam schedule?", "FAQ002", label(strict.ask("Where can students find the exam schedule?")),
       f"threshold {strict.threshold}")
r = func.ask("Where can students find the library catalogue and thesis repository?")
e = r["ai"]["entry"] or {}
record("N08", "Normal case", "Answer carries source URL and verification date", "library catalogue question",
       "FAQ056, https source, ISO date",
       f"{label(r)}, {'https source' if str(e.get('source_url','')).startswith('https') else 'no source'}, {'ISO date' if re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(e.get('last_verified',''))) else 'no date'}")

# ---------------- Boundary cases ----------------
record("B01", "Boundary case", "Score exactly equal to the threshold is accepted", "score 0.5, threshold 0.5",
       "accepted", "accepted" if decide([("F1", 0.5)], 0.5)[0] else "rejected")
record("B02", "Boundary case", "Score just below the threshold is rejected", "score 0.5, threshold 0.5000001",
       "rejected", "accepted" if decide([("F1", 0.5)], 0.5000001)[0] else "rejected")
record("B03", "Boundary case", "Score 0 is never accepted, even with threshold 0", "score 0, threshold 0",
       "rejected", "accepted" if decide([("F1", 0.0)], 0.0)[0] else "rejected")
record("B04", "Boundary case", "300 characters accepted", "300 x 'a'", "valid", "valid" if validate_question("a" * 300)[1] is None else "invalid")
record("B05", "Boundary case", "301 characters rejected", "301 x 'a'", "TOO_LONG", (validate_question("a" * 301)[1] or ("valid",))[0])
record("B06", "Boundary case", "Exactly 3 letters accepted", "abc", "valid", "valid" if validate_question("abc")[1] is None else "invalid")
record("B07", "Boundary case", "2 letters plus digits rejected", "ab 12", "NO_LETTERS", (validate_question("ab 12")[1] or ("valid",))[0])
mini = [{"faq_id": "F2", "question": "library hours"}, {"faq_id": "F1", "question": "library hours"}]
record("B08", "Boundary case", "Tie: the smaller faq_id ranks first", "two identical FAQ questions", "F1", keyword_baseline(mini).rank("library hours")[0][0])
record("B09", "Boundary case", "Question with two acceptable answers: either one is correct", "expected FAQ004|FAQ020, predicted FAQ020",
       "correct", "correct" if outcome({"expected": {"FAQ004", "FAQ020"}}, [("FAQ020", 0.9), ("FAQ004", 0.5)], 0.5)["correct"] else "wrong")
record("B10", "Boundary case", "Out-of-scope question is correct only if rejected", "OUT_OF_SCOPE, score 0.4, threshold 0.5",
       "correct", "correct" if outcome({"expected": {"OUT_OF_SCOPE"}}, [("FAQ001", 0.4)], 0.5)["correct"] else "wrong")

# ---------------- Exceptional cases ----------------
for tid, desc, q, exp in [
    ("E01", "Albanian question in strict mode (English-only system)", "Ku mund ta gjej orarin e provimeve?", "NO_MATCH (fallback)"),
    ("E02", "Empty question", "", "INVALID:EMPTY"),
    ("E03", "Not text", None, "INVALID:NOT_TEXT"),
    ("E04", "HTML/script text is handled as plain text", "<script>alert(1)</script> library opening hours", "FAQ054"),
    ("E05", "Control characters are removed", "What are the library\x00 opening\nhours?\x1b", "FAQ054"),
    ("E06", "Near-miss question must not get a confident wrong answer in strict mode", "How do I pay for parking?", "NO_MATCH (fallback)")]:
    r = strict.ask(q) if tid in ("E01", "E06") else func.ask(q)
    record(tid, "Exceptional case", desc, q if q is None or len(q) < 70 else q[:60], exp, label(r),
           "strict mode" if tid in ("E01", "E06") else "threshold 0.20")

# ---------------- Privacy and oversight ----------------
lg = TMP / "q.csv"
pbot = FAQAssistant(threshold=0.20, log_path=lg)
pbot.ask("My student id is 123456, email a.b@seeu.edu.mk, phone +389 44 356 000: when are the library opening hours?")
row = list(csv.DictReader(open(lg, encoding="utf-8")))[0]
record("P01", "Privacy and oversight", "E-mail, phone and ID digits are masked in the query log", "question with id, e-mail and phone",
       "no digits and no @ in logged text", "no digits and no @ in logged text" if not re.search(r"\d|@", row["query_text"]) else row["query_text"])
record("P02", "Privacy and oversight", "Masked text still contains the question words", "same question",
       "contains 'library opening hours'", "contains 'library opening hours'" if "library opening hours" in row["query_text"] else row["query_text"])
fb = TMP / "fb.csv"
A.FEEDBACK_LOG = fb
pbot.record_feedback("my card 4111 1111 1111 1111 question", False, "FAQ054")
frow = list(csv.DictReader(open(fb, encoding="utf-8")))[0]
record("P03", "Privacy and oversight", "Feedback is stored with masked text and the helpful flag", "thumbs down with a card number",
       "[number] and helpful=0", f"{'[number]' if '[number]' in frow['query_text'] and not re.search(r'\d', frow['query_text']) else frow['query_text']} and helpful={frow['helpful']}")
blocker = TMP / "not_a_folder"          # a path inside a regular file cannot be written on any OS
blocker.write_text("x")
A.FEEDBACK_LOG = blocker / "fb.csv"
record("P04", "Privacy and oversight", "Unwritable feedback file returns a warning and does not crash", "bad path", "warning text",
       "warning text" if pbot.record_feedback("q", True) else "no warning")
r = func.ask("What is the best pizza in town?")
record("P05", "Privacy and oversight", "No-match question is flagged for staff review", "pizza question", "needs_review with 'no reliable match'",
       "needs_review with 'no reliable match'" if r["needs_review"] and "no reliable match" in r["review_reason"] else r["review_reason"])
r = func.ask("Where can students find the exam schedule?")
record("P06", "Privacy and oversight", "Confident answer is not flagged", "exact exam question", "not flagged", "flagged" if r["needs_review"] else "not flagged")
fake = {"status": "ok", "ai": {"score": func.threshold + 0.05}}
record("P07", "Privacy and oversight", "Answer within 0.10 above the threshold is flagged as low confidence", "score = threshold + 0.05",
       "low-confidence answer", func._review_reason(fake))
fake["ai"]["score"] = func.threshold + 0.30
record("P08", "Privacy and oversight", "Clearly confident answer is not flagged", "score = threshold + 0.30", "", func._review_reason(fake))
r = strict.ask("Where can I check the exam timetable?")
record("P09", "Privacy and oversight", "Rejected question shows the closest FAQ questions as suggestions", "exam timetable question (strict mode)",
       "FAQ002 suggested first", f"{r['suggestions'][0][0] if r['suggestions'] else 'none'} suggested first" if r["suggestions"] else "none")
record("P10", "Privacy and oversight", "archived Week 4 config holds valid thresholds", "data/archive/config_week4.json",
       "0<tfidf<=1 and baseline in 1..4", "0<tfidf<=1 and baseline in 1..4" if 0 < cfg["tfidf_threshold"] <= 1 and cfg["baseline_min_overlap"] in (1, 2, 3, 4) else str(cfg))

# ---------------- Data integrity and protocol ----------------
ids = [r["faq_id"] for r in faq_rows]
raw = list(csv.DictReader(open(W4_FAQ, encoding="utf-8")))
record("D01", "Data integrity", "FAQ file loads with no dropped rows", "data/faq.csv", f"{len(raw)} rows kept", f"{len(faq_rows)} rows kept")
record("D02", "Data integrity", "FAQ ids and questions are unique", "data/faq.csv", "0 duplicates", f"{len(ids) - len(set(ids)) + len(raw) - len({normalize(r['question']) for r in raw})} duplicates")
record("D03", "Data integrity", "Every FAQ entry has a https source and an ISO verification date", "data/faq.csv", "0 entries without",
       f"{sum(not (r['source_url'].startswith('https://') and re.fullmatch(r'\d{4}-\d{2}-\d{2}', r['last_verified'])) for r in raw)} entries without")
qs = load_questions()
bad = [q["query_id"] for q in qs for e in q["expected"] if e != "OUT_OF_SCOPE" and e not in ids]
record("D04", "Data integrity", "All expected FAQ ids in the test questions exist", "data/test_questions_week4.csv", "0 unknown ids", f"{len(bad)} unknown ids")
record("D05", "Data integrity", "No duplicate test question texts", "data/test_questions_week4.csv", "0 duplicates",
       f"{len(qs) - len({normalize(q['query_text']) for q in qs})} duplicates")
covered = {e for q in qs if q["split"] != "albanian_stress" for e in q["expected"]}
record("D06", "Data integrity", "Every FAQ entry has at least one English test question", "all FAQ ids", "0 entries without", f"{len(set(ids) - covered)} entries without")
record("D07", "Data integrity", "Albanian questions are only in the stress split", "split column",
       "albanian only in albanian_stress", "albanian only in albanian_stress" if all((q["query_type"] == "in_scope_albanian") == (q["split"] == "albanian_stress") for q in qs) else "mixed")
# D08 (hash of the test questions against split_manifest.json) is retired: that manifest was never committed, so the
# check cannot be run. Final-data split integrity is tested in tests/test_final.py (T-F03). See DEF-W6-04.
tun = [q for q in qs if q["split"] == "tuning"]
fin = [q for q in qs if q["split"] == "final"]
record("D09", "Data integrity", "No question is in both the tuning and the final set", "split column", "0 shared", f"{len({q['query_id'] for q in tun} & {q['query_id'] for q in fin})} shared")
tf, kb = tfidf(faq_rows), keyword_baseline(faq_rows)
t_thr = select_threshold(tun, {q["query_id"]: tf.rank(q["query_text"]) for q in tun}, GRIDS["tfidf"])[0]
b_thr = select_threshold(tun, {q["query_id"]: kb.rank(q["query_text"]) for q in tun}, GRIDS["keyword_baseline"])[0]
record("D10", "Data integrity", "Thresholds in config.json are reproduced from the tuning set alone", "re-run tuning on tuning questions only",
       f"tfidf {cfg['tfidf_threshold']}, baseline {cfg['baseline_min_overlap']}", f"tfidf {t_thr}, baseline {b_thr}")
agree = sum(func._ai(q["query_text"])["predicted_faq_id"] == decide(tf.rank(q["query_text"]), 0.20)[1] for q in qs)
record("D11", "Data integrity", "Prototype and evaluation code give the same TF-IDF answer for every question", f"{len(qs)} questions",
       f"{len(qs)}/{len(qs)} agree", f"{agree}/{len(qs)} agree")

cols = ["test_id", "category", "description", "input", "expected", "actual", "status", "notes", "date"]
with open(LOGDIR / "protocol_tests.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(LOG)
from collections import OrderedDict
by = OrderedDict()
for c in LOG: by.setdefault(c["category"], []).append(c["status"] == "PASS")
print("Week 4 tests:", sum(c["status"] == "PASS" for c in LOG), "/", len(LOG), "passed")
for k, v in by.items(): print(f"  {k:24s} {sum(v)}/{len(v)}")
for c in LOG:
    if c["status"] == "FAIL": print("  FAIL", c["test_id"], c["description"], "| expected:", c["expected"], "| actual:", c["actual"])
