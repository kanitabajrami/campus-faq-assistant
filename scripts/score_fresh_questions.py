"""Score the fresh student questions with the LOCKED thresholds (nothing is tuned here).
Needs the real models.  Usage:  python scripts/score_fresh_questions.py data/fresh_questions.csv

CSV columns: query_id, query_text, expected_faq_id (an FAQ id, several joined by |, or OUT_OF_SCOPE), query_type (free label),
collected_from (e.g. 'classmate, anonymous'), notes.  The expected_faq_id must be filled in AFTER the question is collected
and BEFORE running this script, without looking at what the system answers.
Writes results/final/fresh_questions_*.csv/.md.  With fewer than 20 questions the output is labelled 'too few to conclude'."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from campus_faq import retrieval as R  # noqa: E402
from campus_faq.baseline import load_faq  # noqa: E402
from campus_faq.evaluation.metrics import metrics, outcome, wilson  # noqa: E402

LOCK = json.load(open(ROOT / "results" / "week5" / "plain" / "lock.json"))["thresholds"]
CAP = 0.10


def main(path):
    faq, _ = load_faq(ROOT / "data" / "faq.csv")
    ids = {r["faq_id"] for r in faq}
    qs = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        if not r["query_text"].strip():
            continue
        exp = {e.strip() for e in r["expected_faq_id"].split("|") if e.strip()}
        if not exp or any(e != "OUT_OF_SCOPE" and e not in ids for e in exp):
            sys.exit(f"{r['query_id']}: expected_faq_id is empty or not an FAQ id: {r['expected_faq_id']!r}")
        qs.append({"query_id": r["query_id"], "query_text": r["query_text"].strip(), "expected": exp})
    if not qs:
        sys.exit("No questions found in the file.")
    rows, per_q = [], []
    cfg = json.load(open(ROOT / "config.json"))
    plan = [(m, m, i["threshold"]) for m, i in LOCK.items()]
    plan.append(("hybrid_rerank+agree (tentative)", "hybrid_rerank", cfg["agree_min_v3_score"]))   # near-miss rule B, chosen on tuning data
    cache = {}
    for label, method, thr in plan:
        ret = cache.setdefault(method, R.build_retriever(method, faq))
        if label.endswith("(tentative)"):
            ranks = {}
            for q in qs:
                ranked, sem = ret.rank_traced(q["query_text"])
                ranks[q["query_id"]] = ranked if sem[0] == ranked[0][0] else [(f, 0.0) for f, _ in ranked]   # models disagree -> reject
        else:
            ranks = {q["query_id"]: ret.rank(q["query_text"]) for q in qs}
        m = metrics(qs, ranks, thr)
        k_oos = round(m["false_acceptance_rate"] * m["n_out_of_scope"])
        lo, hi = wilson(k_oos, m["n_out_of_scope"]) if m["n_out_of_scope"] else (0, 0)
        rows.append({"method": label, "threshold": thr, "n": m["n"], "n_in_scope": m["n_in_scope"], "n_out_of_scope": m["n_out_of_scope"],
                     "overall_accuracy": round(m["overall_accuracy"], 3), "in_scope_answer_accuracy": round(m["recall"], 3),
                     "false_acceptance_rate": round(m["false_acceptance_rate"], 3),
                     "far_ci95": f"{lo:.2f}-{hi:.2f}" if m["n_out_of_scope"] else "n/a",
                     "far_within_cap": m["false_acceptance_rate"] <= CAP if m["n_out_of_scope"] else "n/a"})
        for q in qs:
            o = outcome(q, ranks[q["query_id"]], thr)
            per_q.append({"query_id": q["query_id"], "method": label, "accepted": o["accepted"], "predicted": o["pred"],
                          "expected": "|".join(sorted(q["expected"])), "correct": o["correct"], "score": round(o["score"], 3)})
    out = ROOT / "results" / "final"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("fresh_questions_summary.csv", rows), ("fresh_questions_per_question.csv", per_q)):
        with open(out / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    note = "" if len(qs) >= 20 else f"\n**Only {len(qs)} questions: too few to conclude anything.**\n"
    md = [f"# Fresh-question results ({len(qs)} questions, locked thresholds, nothing tuned)\n", note,
          "| method | threshold | in scope / out of scope | overall accuracy | in-scope answer accuracy | false acceptance (95% CI) |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['method']} | {r['threshold']} | {r['n_in_scope']} / {r['n_out_of_scope']} | {r['overall_accuracy']:.1%} | {r['in_scope_answer_accuracy']:.1%} | {r['false_acceptance_rate']:.1%} ({r['far_ci95']}) |")
    (out / "fresh_questions_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__))
