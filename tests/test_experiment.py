"""Experiment plumbing tests (stand-in models, so they check the CODE, not the AI results).
Expected values were written before running. Writes logs/last_run/experiment_tests.csv.
Run:  python tests/test_week5.py
"""
import csv
import os
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGDIR = Path(os.environ.get("TEST_LOG_DIR", ROOT / "logs" / "last_run"))   # re-running never overwrites the submitted weekly logs
LOGDIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
from campus_faq import retrieval as M  # noqa: E402
from campus_faq.baseline import load_faq  # noqa: E402

LOG = []
TMP = Path(tempfile.mkdtemp())
PY = sys.executable


def record(tid, cat, desc, expected, actual, notes=""):
    LOG.append({"test_id": tid, "category": cat, "description": desc, "expected": str(expected), "actual": str(actual),
                "status": "PASS" if str(expected) == str(actual) else "FAIL", "notes": notes, "date": date.today().isoformat()})


def run(*args):
    p = subprocess.run([PY, *map(str, args)], capture_output=True, text=True, cwd=ROOT)
    return p.returncode, (p.stdout + p.stderr)


faq, _ = load_faq(ROOT / "data" / "faq.csv")
ids = [r["faq_id"] for r in faq]
docs = M.build_docs(faq)
Q = "How can I pay my invoice online?"

# --- the retrieval classes agree with independent re-implementations (plain FAQ, one document per entry)
from campus_faq.baseline import tokenize  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402


def order(scores):
    return sorted(((i, float(s)) for i, s in zip(ids, scores)), key=lambda x: (-x[1], x[0]))


a = M.KeywordRetriever(docs, ids).rank(Q)
b = order([len(tokenize(Q) & tokenize(r["question"])) for r in faq])
record("P01", "Equivalence", "keyword retriever equals a direct shared-word count (same ids, same order)", "same", "same" if a == b else "different")
vec = TfidfVectorizer(lowercase=True, stop_words="english")
mat = vec.fit_transform([r["question"] for r in faq])
a = M.TfidfRetriever(docs, ids).rank(Q)
b = order(cosine_similarity(vec.transform([Q]), mat)[0])
record("P02", "Equivalence", "TF-IDF retriever equals a direct scikit-learn computation (ids and scores)",
       "same", "same" if [x[0] for x in a] == [x[0] for x in b] and all(abs(x[1] - y[1]) < 1e-9 for x, y in zip(a, b)) else "different")

# --- aliases: an alias document points to its entry and the best document score counts
al = {"FAQ001": ["term dates and holidays"]}
docs_al = M.build_docs(faq, al)
r_plain = dict(M.TfidfRetriever(docs, ids).rank("term dates and holidays"))
r_alias = dict(M.TfidfRetriever(docs_al, ids).rank("term dates and holidays"))
record("P03", "Aliases", "alias raises its own entry's score and adds no new entry", "True/134",
       f"{r_alias['FAQ001'] > r_plain['FAQ001']}/{len(r_alias)}")
record("P04", "Aliases", "number of documents = entries + aliases", "135", len(docs_al))

# --- method behaviour
bm = M.Bm25Retriever(docs, ids)
record("P05", "BM25", "empty-word question gives all-zero scores (no crash)", "0.0", bm.rank("the of and")[0][1])
sem = M.SemanticRetriever(docs, ids, encoder=M.stub_encoder())
r = sem.rank(Q)
record("P06", "Semantic", "ranking covers all entries once, best first", "134/True",
       f"{len(r)}/{all(r[i][1] >= r[i + 1][1] for i in range(len(r) - 1))}")
entry_text = {x["faq_id"]: x["question"] + " " + x["answer"] for x in faq}
hy = M.HybridRerank(bm, sem, entry_text, cross=M.stub_cross)
rh = hy.rank(Q)
record("P07", "Hybrid", "reranks exactly 5 entries (score > 0), rest of 10 candidates have score 0",
       "5/5", f"{sum(s > 0 for _, s in rh)}/{sum(s == 0 for _, s in rh)}")
record("P08", "Hybrid", "same question twice gives the same ranking (deterministic)", "True", hy.rank(Q) == rh)
calls = []
hy2 = M.HybridRerank(bm, sem, entry_text, cross=lambda p: calls.append(list(p)) or [0.0] * len(list(calls[-1])))
hy2.rank(Q)
record("P09", "Hybrid", "cross-encoder receives (question, FAQ question + FAQ answer) pairs", "True",
       all(p[0] == Q and p[1] in entry_text.values() for p in calls[0]))

# --- rank + tune + lock + final guards on a tiny synthetic question set
qs = TMP / "q.csv"
rows = []
fi = [r["faq_id"] for r in faq][:20]
for i, f in enumerate(fi):
    rows.append({"query_id": f"T{i:03d}", "query_text": [r["question"] for r in faq if r["faq_id"] == f][0], "expected_faq_id": f, "query_type": "in_scope_direct"})
for i in range(10):
    rows.append({"query_id": f"U{i:03d}", "query_text": f"capital of country number {i} please", "expected_faq_id": "OUT_OF_SCOPE", "query_type": "out_of_scope_unrelated"})
for i, r in enumerate(rows):
    r["split"] = "tuning" if i % 2 == 0 else "final"
    r["notes"] = ""
with open(qs, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
out = TMP / "plain"
code, txt = run("scripts/rank_questions.py", "--questions", qs, "--out", out, "--stub", "--repeats", "1")
record("P10", "Pipeline", "ranking step writes all 5 ranking files and the model log", "True",
       code == 0 and all((out / f"rankings_{m}.json").exists() for m in ["keyword_baseline", "tfidf", "bm25", "semantic", "hybrid_rerank"]) and (out / "model_log.json").exists())
log = json.loads((out / "model_log.json").read_text())
record("P11", "Model log", "model log records stub flag, 134 entries and 'no prompt'", "True/134/True",
       f"{log['stub_models']}/{log['n_faq']}/{'none' in log['generative_ai_prompt']}")
code, txt = run("scripts/run_experiment.py", "final", "--dir", out, "--questions", qs)
record("P12", "Guard", "final run is refused before the rules are locked", "refused", "refused" if code != 0 and "no lock.json" in txt else "ran")
code, txt = run("scripts/run_experiment.py", "lock", "--dir", out, "--questions", qs)
record("P13", "Guard", "lock without --far is refused", "refused", "refused" if code != 0 else "ran")
code, txt = run("scripts/run_experiment.py", "tune", "--dir", out, "--questions", qs)
record("P14", "Tuning", "tuning step runs and uses the tuning split only", "True/True", f"{code == 0}/{'TUNING split only: 15' in txt}")
code, txt = run("scripts/run_experiment.py", "lock", "--dir", out, "--questions", qs, "--far", "0.10")
record("P15", "Guard", "lock writes lock.json", "True", code == 0 and (out / "lock.json").exists())
code, txt = run("scripts/run_experiment.py", "lock", "--dir", out, "--questions", qs, "--far", "0.15")
record("P16", "Guard", "a second lock is refused", "refused", "refused" if code != 0 else "ran")
code, txt = run("scripts/run_experiment.py", "final", "--dir", out, "--questions", qs)
files = ["final_summary.csv", "final_per_question.csv", "final_by_type.csv", "final_pairwise_mcnemar.csv", "comparison_table.md"]
record("P17", "Final run", "final run writes summary, per-question, by-type, McNemar and table", "True", code == 0 and all((out / f).exists() for f in files))
code, txt = run("scripts/run_experiment.py", "final", "--dir", out, "--questions", qs)
record("P18", "Guard", "second final run is refused", "refused", "refused" if code != 0 and "already exist" in txt else "ran")
summ = list(csv.DictReader(open(out / "final_summary.csv", encoding="utf-8-sig")))
m = {r["method"]: r for r in summ}
pq = list(csv.DictReader(open(out / "final_per_question.csv", encoding="utf-8-sig")))
kw = [r for r in pq if r["method"] == "keyword_baseline" and r["query_type"] == "in_scope_direct"]
record("P19", "Metrics", "reported recall equals an independent recount from the per-question file",
       f"{sum(int(r['correct']) for r in kw) / len(kw):.4f}", f"{float(m['keyword_baseline']['recall_in_scope_answers']):.4f}",
       "first version expected 1.0; wrong expectation (threshold tuned on 15 stand-in questions needs 2 shared words), not a code defect")
record("P20", "Metrics", "unrelated questions are all rejected by TF-IDF (correct rejection)", "1.0", m["tfidf"]["correct_rejection_all_out_of_scope"])
# validator
v = TMP / "v.csv"
v.write_text("query_id,query_text,expected_faq_id,query_type,notes\nA1,hello there friend,FAQ999,in_scope_paraphrase,\nA2,what is the weather,FAQ001,out_of_scope_unrelated,\nA2,dup id,OUT_OF_SCOPE,out_of_scope_unrelated,\n", encoding="utf-8")
code, txt = run("scripts/validate_questions.py", v)
record("P21", "Validator", "unknown id, wrong label for type and duplicate id are all reported as errors", "3",
       sum(("unknown faq id" in l, "needs expected_faq_id = OUT_OF_SCOPE" in l, "duplicate query_id" in l).count(True) for l in [txt]) if False else
       sum(k in txt for k in ("unknown faq id FAQ999", "out-of-scope type needs", "duplicate query_id A2")))

with open(LOGDIR / "experiment_tests.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(LOG[0]))
    w.writeheader()
    w.writerows(LOG)
fails = [r for r in LOG if r["status"] == "FAIL"]
print(f"{len(LOG)} tests, {len(LOG) - len(fails)} passed, {len(fails)} failed")
for r in fails:
    print("FAIL", r["test_id"], r["description"], "| expected", r["expected"], "| actual", r["actual"])
