"""Final-version tests (Week 6): final data, V3 prototype plumbing, low-score message, fallback, logging.
Neural models are NOT available to these tests, so V3 is exercised with stand-in encoders: they check the CODE
(wiring, accept rules, messages, logs), not the AI quality. AI quality = results/week5 (Colab) + scripts/verify_models.py.
Expected values were written before running. Writes logs/last_run/final_tests.csv.   Run: python tests/test_final.py
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGDIR = Path(os.environ.get("TEST_LOG_DIR", ROOT / "logs" / "last_run"))
LOGDIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
from campus_faq import assistant as A  # noqa: E402
from campus_faq import retrieval as R  # noqa: E402
from campus_faq.baseline import load_faq  # noqa: E402

LOG = []
TMP = Path(tempfile.mkdtemp())


def record(tid, cat, desc, expected, actual, notes=""):
    LOG.append({"test_id": tid, "category": cat, "description": desc, "expected": expected, "actual": str(actual),
                "status": "PASS" if str(expected) == str(actual) else "FAIL", "notes": notes, "date": date.today().isoformat()})


def stub_v3(faq_rows):
    return R.build_retriever("hybrid_rerank", faq_rows, encoder=R.stub_encoder(), cross=R.stub_cross)


faq, issues = load_faq(ROOT / "data" / "faq.csv")
rows = list(csv.DictReader(open(ROOT / "data" / "faq.csv", encoding="utf-8-sig")))
qs = list(csv.DictReader(open(ROOT / "data" / "test_questions_week5.csv", encoding="utf-8-sig")))
lock = json.load(open(ROOT / "results" / "week5" / "plain" / "lock.json"))
cfg = json.load(open(ROOT / "config.json"))
man = json.load(open(ROOT / "data" / "split_manifest_week5.json"))

# ---- Data (T-F01..T-F05)
record("T-F01", "Final data", "FAQ loads with no dropped rows, unique ids", "134 rows kept, 0 issues, 134 unique ids",
       f"{len(faq)} rows kept, {len(issues)} issues, {len({r['faq_id'] for r in rows})} unique ids")
record("T-F02", "Final data", "Every FAQ entry has an https source and an ISO date", "0 entries without",
       f"{sum(not (r['source_url'].startswith('https://') and len(r['last_verified']) == 10) for r in rows)} entries without")
ids = {r["faq_id"] for r in rows}
# a question may have several acceptable entries, written FAQ004|FAQ020
bad = [q["query_id"] for q in qs for e in q["expected_faq_id"].split("|") if e != "OUT_OF_SCOPE" and e not in ids]
record("T-F03", "Final data", "Test questions: 302, split 152/150, ids unique, expected ids exist, counts match the manifest",
       "302; 152/150; 0 duplicate ids; 0 unknown ids; manifest ok",
       f"{len(qs)}; {sum(q['split']=='tuning' for q in qs)}/{sum(q['split']=='final' for q in qs)}; {len(qs)-len({q['query_id'] for q in qs})} duplicate ids; {len(bad)} unknown ids; "
       + ("manifest ok" if man["totals"] == {"tuning": 152, "final": 150} else "manifest differs"))
record("T-F04", "Final data", "config.json thresholds equal the locked Week 5 thresholds (no re-tuning after the lock)", "all 5 equal",
       "all 5 equal" if all(cfg["thresholds"][k] == lock["thresholds"][k]["threshold"] for k in
                            ["keyword_baseline", "tfidf", "bm25", "semantic", "hybrid_rerank"]) else "differs")
extra = ROOT / "data" / "faq_extra.csv"
if extra.exists():
    ex = {r["faq_id"] for r in csv.DictReader(open(extra, encoding="utf-8-sig"))}
    record("T-F05", "Final data", "faq_extra.csv ids are disjoint from the evaluated FAQ (extras are never measured)", "0 shared", f"{len(ex & ids)} shared")

# ---- V3 prototype plumbing (T-F10..)  (stand-in scores are small, so these tests use threshold 0.1)
v3 = A.FAQAssistant(method="hybrid_rerank", acceptance_rule="threshold", threshold=0.1, retriever=stub_v3(faq), log_path=None)
r = v3.ask("Where can students find the academic calendar?")
record("T-F10", "Prototype V3", "V3 assistant answers an exact FAQ question (stand-in models)", "ok FAQ001 hybrid_rerank",
       f"{r['status']} {r['ai']['predicted_faq_id']} {r['ai']['method']}")
r = v3.ask("")
record("T-F11", "Prototype V3", "Empty input is rejected before retrieval", "invalid, ai None", f"{r['status']}, ai {r['ai']}")
r = v3.ask("x" * 400)
record("T-F12", "Prototype V3", "Over-long input is rejected", "invalid", r["status"])

# accept rules with a controlled fake retriever
class Fake:
    def __init__(self, ranked, sem_top):
        self.ranked, self.sem = ranked, sem_top
    def rank_traced(self, q):
        return self.ranked, self.sem

for tid, rule, sem, expected in [
    ("T-F13", "threshold", ("FAQ002", 0.9), "ok"),      # threshold rule ignores the second model
    ("T-F14", "agree", ("FAQ002", 0.9), "no_match"),     # models disagree -> reject
    ("T-F15", "agree", ("FAQ001", 0.9), "ok")]:          # models agree and V3 score >= floor
    bot = A.FAQAssistant(method="hybrid_rerank", acceptance_rule=rule, threshold=0.8, log_path=None,
                         retriever=Fake([("FAQ001", 0.9), ("FAQ002", 0.1)], sem))
    record(tid, "Prototype V3", f"Accept rule '{rule}' with second model top-1 {sem[0]} (V3 top-1 FAQ001, 0.9)", expected, bot.ask("Where is the calendar?")["status"])
bot = A.FAQAssistant(method="hybrid_rerank", acceptance_rule="agree", threshold=0.8, log_path=None,
                     retriever=Fake([("FAQ001", 0.6), ("FAQ002", 0.1)], ("FAQ001", 0.9)))
record("T-F16", "Prototype V3", "Rule 'agree': agreement alone is not enough when V3 score is below the floor", "no_match", bot.ask("Where is the calendar?")["status"])

# "did you mean" list: second model's top-1 first, then the re-ranked top 5, no duplicates, at most 6, each with answer + source
sbot = A.FAQAssistant(method="hybrid_rerank", acceptance_rule="threshold", threshold=0.99, log_path=None,
                      retriever=Fake([("FAQ001", .3), ("FAQ002", .2), ("FAQ003", .1), ("FAQ004", .05), ("FAQ005", .04), ("FAQ006", 0)], ("FAQ050", .9)))
sr = sbot.ask("Where is the calendar?")
record("T-F17", "Prototype V3", "Rejected question: 'did you mean' lists V2 top-1 first, then V3 top 5, no duplicates, max 6",
       "FAQ050,FAQ001,FAQ002,FAQ003,FAQ004,FAQ005", ",".join(x[0] for x in sr["suggestions"]))
record("T-F18", "Prototype V3", "Each suggestion carries its answer and source URL", "6 with answer and https source",
       f"{sum(bool(e['answer']) and e['source_url'].startswith('https://') for e in sr['suggestion_entries'])} with answer and https source")
sbot2 = A.FAQAssistant(method="hybrid_rerank", acceptance_rule="threshold", threshold=0.99, log_path=None,
                       retriever=Fake([("FAQ001", .3), ("FAQ002", .2)], ("FAQ001", .9)))
record("T-F19", "Prototype V3", "Duplicate between V2 top-1 and V3 top 5 is listed once", "FAQ001,FAQ002",
       ",".join(x[0] for x in sbot2.ask("Where is the calendar?")["suggestions"]))

# ---- low-score message (T-F20..)
r = bot.ask("Where is the calendar?")
msg = r["message"]
record("T-F20", "Contact message", "Low score: message names the closest topic and its official source URL", "topic and url present",
       "topic and url present" if "Calendar" in msg and "https://" in msg else msg)
import re
record("T-F21", "Contact message", "Message invents no phone number or e-mail address", "none", "none" if not re.search(r"@|\+?\d[\d ()-]{6,}", msg) else "found")
record("T-F22", "Contact message", "No usable candidate (score 0) gives the generic fallback", A.FALLBACK, A.FAQAssistant.contact_message(None))
record("T-F23", "Contact message", "Low-score answer is flagged for staff review", "no reliable match (possible missing FAQ entry)", r["review_reason"])

# ---- fallback and config (T-F30..)
real_build = A.build_retriever
def broken(method, faq_rows, **kw):
    if method == "hybrid_rerank":
        raise R.ModelsUnavailable("sentence_transformers missing")
    return real_build(method, faq_rows, **kw)
A.build_retriever = broken
fb = A.FAQAssistant(method="hybrid_rerank", log_path=None)
A.build_retriever = real_build
res = fb.ask("How can students pay their invoices online?")
record("T-F30", "Fallback", "Models missing: assistant falls back to TF-IDF and states it", "tfidf, note shown, answer still given",
       f"{fb.method}, {'note shown' if 'NOT those of hybrid_rerank' in res['method_note'] else 'no note'}, {'answer still given' if res['status']=='ok' else res['status']}")
record("T-F31", "Fallback", "Fallback uses the locked TF-IDF threshold, not the V3 rule", "threshold 0.68, rule threshold", f"threshold {fb.threshold}, rule {fb.rule}")
for tid, fn in [("T-F32", lambda: A.FAQAssistant(method="gpt", log_path=None)),
                ("T-F33", lambda: A.FAQAssistant(method="tfidf", threshold=2, log_path=None)),
                ("T-F34", lambda: A.FAQAssistant(method="tfidf", acceptance_rule="agree", log_path=None))]:
    try:
        fn(); out = "no error"
    except ValueError:
        out = "ValueError"
    record(tid, "Config", {"T-F32": "Unknown method name is rejected", "T-F33": "Out-of-range threshold is rejected",
                           "T-F34": "'agree' rule on a non-V3 method is rejected"}[tid], "ValueError", out)

# ---- logging / privacy (T-F40..)
lg = TMP / "q.csv"
bot = A.FAQAssistant(method="tfidf", log_path=lg)
bot.ask("My email is student@seeu.edu.mk, how do I pay my invoice?")
log = open(lg, encoding="utf-8-sig").read()
record("T-F40", "Privacy", "Log masks the e-mail address", "no raw e-mail in log", "no raw e-mail in log" if "student@seeu.edu.mk" not in log else "raw e-mail logged")
head = log.splitlines()[0].split(",")
record("T-F41", "Privacy", "Log records the method used", "method column present", "method column present" if "method" in head else head)

# ---- reproducibility (T-F50)
p = subprocess.run([sys.executable, str(ROOT / "scripts" / "reproduce_experiment.py")], capture_output=True, text=True)
record("T-F50", "Reproducibility", "Week 5 final results re-computed from stored rankings are byte-identical", "exit 0", f"exit {p.returncode}", p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-200:])

cols = ["test_id", "category", "description", "expected", "actual", "status", "notes", "date"]
with open(LOGDIR / "final_tests.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(LOG)
print("Final tests:", sum(c["status"] == "PASS" for c in LOG), "/", len(LOG), "passed")
for c in LOG:
    if c["status"] == "FAIL":
        print("  FAIL", c["test_id"], c["description"], "| expected:", c["expected"], "| actual:", c["actual"])
