"""Week 5, step B (no models needed): tune on the TUNING split, lock the rules, run the FINAL split once.

  python src/week5_eval.py tune  --dir results/week5/plain --questions data/test_questions_week5.csv
  python src/week5_eval.py lock  --dir results/week5/plain --questions ... --far 0.10
  python src/week5_eval.py final --dir results/week5/plain --questions ...

tune  reads only the tuning split. It shows, for several false-acceptance caps, the threshold each
      method would get, so that the cap can be chosen BEFORE the final run.
lock  freezes cap + thresholds + data hashes in lock.json (refuses to overwrite without --force).
final refuses to run without lock.json, checks the data hashes, and refuses to overwrite earlier
      final results without --force. Rule: pick the highest tuning accuracy whose false acceptance <= cap
      (ties -> smallest threshold), the same rule for every method.
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from baseline import load_faq, tokenize  # noqa: E402
from evaluate import error_category, metrics, outcome, wilson  # noqa: E402

OOS = "OUT_OF_SCOPE"
CAPS = [0.05, 0.10, 0.15]
METHOD_ORDER = ["keyword_baseline", "tfidf", "bm25", "semantic", "hybrid_rerank"]
LABEL = {"keyword_baseline": "Reference: keyword (no AI)", "tfidf": "V1: TF-IDF", "bm25": "BM25 (component)",
         "semantic": "V2: embeddings", "hybrid_rerank": "V3: BM25+embeddings+cross-encoder"}
GRID = {"keyword_baseline": [1, 2, 3, 4],
        "tfidf": [round(x, 2) for x in np.arange(0.01, 1.0, 0.01)],
        "semantic": [round(x, 2) for x in np.arange(0.01, 1.0, 0.01)],
        "hybrid_rerank": [round(x, 3) for x in np.arange(0.005, 1.0, 0.005)],
        "bm25": [round(x, 2) for x in np.arange(0.25, 25.0, 0.25)]}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_questions(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    for r in rows:
        r["expected"] = set(x.strip() for x in r["expected_faq_id"].split("|"))
    return rows


def load_rankings(d):
    d = Path(d)
    out = {}
    for m in METHOD_ORDER:
        f = d / f"rankings_{m}.json"
        if f.exists():
            raw = json.loads(f.read_text())
            out[m] = ({q: [(a, b) for a, b in v["ranked"]] for q, v in raw.items()}, {q: v["ms"] for q, v in raw.items()})
    return out


def select(questions, ranks, grid, cap):
    table = [metrics(questions, ranks, t) for t in grid]
    ok = [m for m in table if m["false_acceptance_rate"] <= cap]
    if ok:
        return max(ok, key=lambda m: (m["overall_accuracy"], -m["threshold"])), True, table
    return max(table, key=lambda m: (-m["false_acceptance_rate"], m["overall_accuracy"], -m["threshold"])), False, table


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_hashes(d, qpath, faq_path):
    log = json.loads((Path(d) / "model_log.json").read_text())
    if log["questions_sha256"] != sha256(qpath):
        sys.exit("STOP: the question file changed after the rankings were made. Re-run week5_rank.py.")
    if log["faq_sha256"] != sha256(faq_path):
        sys.exit("STOP: the FAQ file changed after the rankings were made. Re-run week5_rank.py.")
    return log


def cmd_tune(a):
    qs = [q for q in load_questions(a.questions) if q["split"] == "tuning"]
    log = check_hashes(a.dir, a.questions, a.faq)
    R = load_rankings(a.dir)
    rows, curves = [], {}
    for m, (ranks, _t) in R.items():
        for cap in CAPS:
            best, met, table = select(qs, ranks, GRID[m], cap)
            curves[m] = table
            rows.append({"method": m, "far_cap": cap, "cap_met_on_tuning": met, "threshold": best["threshold"],
                         "tuning_accuracy": round(best["overall_accuracy"], 3), "tuning_recall": round(best["recall"], 3),
                         "tuning_precision": round(best["precision"], 3), "tuning_far": round(best["false_acceptance_rate"], 3)})
        write(Path(a.dir) / f"tuning_curve_{m}.csv", curves[m])
    write(Path(a.dir) / "tuning_by_cap.csv", rows)
    print(f"TUNING split only: {len(qs)} questions" + ("   [STUB models: dry run]" if log["stub_models"] else ""))
    print(f"{'method':17s} {'cap':>5s} {'thr':>7s} {'acc':>6s} {'recall':>6s} {'prec':>6s} {'FAR':>6s}  cap met")
    for r in rows:
        print(f"{r['method']:17s} {r['far_cap']:5.2f} {r['threshold']:7} {r['tuning_accuracy']:6.3f} {r['tuning_recall']:6.3f} "
              f"{r['tuning_precision']:6.3f} {r['tuning_far']:6.3f}  {r['cap_met_on_tuning']}")
    print("Now choose the cap, write it down, then run: lock --far <cap>")


def cmd_lock(a):
    lock_path = Path(a.dir) / "lock.json"
    if lock_path.exists() and not a.force:
        sys.exit("STOP: lock.json exists. The rules are already locked (use --force only if you will disclose it).")
    log = check_hashes(a.dir, a.questions, a.faq)
    qs = [q for q in load_questions(a.questions) if q["split"] == "tuning"]
    R = load_rankings(a.dir)
    thr = {}
    for m, (ranks, _t) in R.items():
        best, met, _ = select(qs, ranks, GRID[m], a.far)
        thr[m] = {"threshold": best["threshold"], "cap_met_on_tuning": met, "tuning_accuracy": round(best["overall_accuracy"], 4),
                  "tuning_far": round(best["false_acceptance_rate"], 4)}
    lock = {"locked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "far_cap": a.far,
            "rule": "highest tuning accuracy with false acceptance <= cap; ties -> smallest threshold; same rule for every method",
            "thresholds": thr, "faq_sha256": log["faq_sha256"], "questions_sha256": log["questions_sha256"],
            "rankings_sha256": {m: sha256(Path(a.dir) / f"rankings_{m}.json") for m in R},
            "stub_models": log["stub_models"], "n_tuning": len(qs)}
    lock_path.write_text(json.dumps(lock, indent=2))
    print("LOCKED", lock_path)
    print(json.dumps({m: v["threshold"] for m, v in thr.items()}), "cap", a.far)


def mcnemar(x, y, ids):
    a_only = sum(x[i] and not y[i] for i in ids)
    b_only = sum(y[i] and not x[i] for i in ids)
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return a_only, b_only, float(p)


def cmd_final(a):
    d = Path(a.dir)
    lock_path = d / "lock.json"
    if not lock_path.exists():
        sys.exit("STOP: no lock.json. Run tune, choose the cap, then lock, before the final run.")
    lock = json.loads(lock_path.read_text())
    log = check_hashes(d, a.questions, a.faq)
    if lock["faq_sha256"] != log["faq_sha256"] or lock["questions_sha256"] != log["questions_sha256"]:
        sys.exit("STOP: data changed after the lock.")
    if (d / "final_summary.csv").exists() and not a.force:
        sys.exit("STOP: final results already exist. The final set is run once (use --force only if you will disclose it).")
    faq, _ = load_faq(a.faq)
    ftok = {r["faq_id"]: tokenize(r["question"]) for r in faq}
    qs = [q for q in load_questions(a.questions) if q["split"] == "final"]
    R = load_rankings(d)
    for m, (ranks, _t) in R.items():
        got = sha256(d / f"rankings_{m}.json")
        if lock["rankings_sha256"].get(m) != got:
            sys.exit(f"STOP: rankings for {m} changed after the lock.")
    cap = lock["far_cap"]
    summary, perq, bytype, corr = [], [], [], {}
    for m, (ranks, ms) in R.items():
        thr = lock["thresholds"][m]["threshold"]
        mt = metrics(qs, ranks, thr)
        unrel = [q for q in qs if q["query_type"] == "out_of_scope_unrelated"]
        near = [q for q in qs if q["query_type"] == "out_of_scope_near_miss"]
        rej = lambda sub: (sum(not outcome(q, ranks[q["query_id"]], thr)["accepted"] for q in sub) / len(sub)) if sub else None  # noqa: E731
        lat = [ms[q["query_id"]] for q in qs]
        lo, hi = wilson(mt["correct_overall"], mt["n"])
        rlo, rhi = wilson(round(mt["recall"] * mt["n_in_scope"]), mt["n_in_scope"])
        summary.append({"method": m, "label": LABEL[m], "threshold": thr, "n": mt["n"], "n_in_scope": mt["n_in_scope"],
                        "n_out_of_scope": mt["n_out_of_scope"], "accuracy": round(mt["overall_accuracy"], 4),
                        "accuracy_ci_low": round(lo, 4), "accuracy_ci_high": round(hi, 4),
                        "top1_ranking_accuracy": round(mt["top1_ranking_accuracy"], 4), "top3_accuracy": round(mt["top3_accuracy"], 4),
                        "precision": round(mt["precision"], 4), "recall_in_scope_answers": round(mt["recall"], 4),
                        "recall_ci_low": round(rlo, 4), "recall_ci_high": round(rhi, 4), "f1": round(mt["f1"], 4),
                        "correct_rejection_all_out_of_scope": round(1 - mt["false_acceptance_rate"], 4),
                        "correct_rejection_unrelated": None if rej(unrel) is None else round(rej(unrel), 4),
                        "correct_rejection_near_miss": None if rej(near) is None else round(rej(near), 4),
                        "false_acceptance_rate": round(mt["false_acceptance_rate"], 4),
                        "false_rejection_rate": round(mt["false_rejection_rate"], 4),
                        "wrong_answer_rate": round(mt["wrong_answer_rate"], 4), "median_ms": round(float(np.median(lat)), 3),
                        "p95_ms": round(float(np.percentile(lat, 95)), 3),
                        "model_load_s": log["load_seconds"].get(m, "")})
        corr[m] = {}
        for q in qs:
            o = outcome(q, ranks[q["query_id"]], thr)
            corr[m][q["query_id"]] = o["correct"]
            perq.append({"query_id": q["query_id"], "query_text": q["query_text"], "query_type": q["query_type"],
                         "expected": q["expected_faq_id"], "method": m, "threshold": thr, "predicted": o["pred"],
                         "score": round(o["score"], 4), "correct": int(o["correct"]), "top3_hit": int(o["top3_hit"]),
                         "error_category": error_category(q, ranks[q["query_id"]], o, ftok)})
        for ty in sorted({q["query_type"] for q in qs}):
            sub = [q for q in qs if q["query_type"] == ty]
            bytype.append({"method": m, "query_type": ty, "correct": sum(corr[m][q["query_id"]] for q in sub), "total": len(sub)})
    in_ids = [q["query_id"] for q in qs if OOS not in q["expected"]]
    all_ids = [q["query_id"] for q in qs]
    pairs = []
    for x, y in combinations(list(R), 2):
        ao, bo, p_all = mcnemar(corr[x], corr[y], all_ids)
        ai, bi, p_in = mcnemar(corr[x], corr[y], in_ids)
        pairs.append({"method_a": x, "method_b": y, "a_only_correct_all": ao, "b_only_correct_all": bo, "p_all": round(p_all, 4),
                      "a_only_correct_in_scope": ai, "b_only_correct_in_scope": bi, "p_in_scope": round(p_in, 4)})
    write(d / "final_summary.csv", summary)
    write(d / "final_per_question.csv", perq)
    write(d / "final_by_type.csv", bytype)
    write(d / "final_pairwise_mcnemar.csv", pairs)

    S = {r["method"]: r for r in summary}
    P = {(r["method_a"], r["method_b"]): r for r in pairs}
    verdict = []
    if "semantic" in S:
        for ref in ("keyword_baseline", "tfidf"):
            if ref not in S:
                continue
            gain = S["semantic"]["recall_in_scope_answers"] - S[ref]["recall_in_scope_answers"]
            pr = P.get((ref, "semantic")) or P.get(("semantic", ref))
            ok_gain, ok_p = gain >= 0.15, pr["p_in_scope"] < 0.05
            ok_far = S["semantic"]["false_acceptance_rate"] <= cap
            verdict.append({"comparison": f"V2 embeddings vs {ref}", "gain_in_scope_points": round(100 * gain, 1),
                            "gain_ge_15": ok_gain, "mcnemar_p_in_scope": pr["p_in_scope"], "p_lt_0.05": ok_p,
                            "semantic_far_final": S["semantic"]["false_acceptance_rate"], "far_cap": cap, "far_ok": ok_far,
                            "measurable_value": bool(ok_gain and ok_p and ok_far)})
        if "hybrid_rerank" in S:
            gain = S["hybrid_rerank"]["recall_in_scope_answers"] - S["semantic"]["recall_in_scope_answers"]
            pr = P.get(("semantic", "hybrid_rerank"))
            verdict.append({"comparison": "SECONDARY: V3 hybrid vs V2 embeddings", "gain_in_scope_points": round(100 * gain, 1),
                            "gain_ge_15": gain >= 0.15, "mcnemar_p_in_scope": pr["p_in_scope"], "p_lt_0.05": pr["p_in_scope"] < 0.05,
                            "semantic_far_final": S["hybrid_rerank"]["false_acceptance_rate"], "far_cap": cap,
                            "far_ok": S["hybrid_rerank"]["false_acceptance_rate"] <= cap, "measurable_value": None})
    if verdict:
        write(d / "final_decision.csv", verdict)
    md = ["| Method | Accuracy (95% CI) | Top-1 | Precision | Recall | F1 | Correct rejection (all / unrelated / near-miss) | FAR | Median ms |",
          "|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    for r in summary:
        md.append(f"| {r['label']} | {f(r['accuracy'])} ({f(r['accuracy_ci_low'])}-{f(r['accuracy_ci_high'])}) | {f(r['top1_ranking_accuracy'])} | "
                  f"{f(r['precision'])} | {f(r['recall_in_scope_answers'])} | {f(r['f1'])} | {f(r['correct_rejection_all_out_of_scope'])} / "
                  f"{f(r['correct_rejection_unrelated'])} / {f(r['correct_rejection_near_miss'])} | {f(r['false_acceptance_rate'])} | {r['median_ms']} |")
    (d / "comparison_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tag = "   [STUB MODELS: DRY RUN, NOT AI RESULTS]" if log["stub_models"] else ""
    print(f"FINAL split: {len(qs)} questions ({len(in_ids)} in scope), cap {cap}{tag}")
    print("\n".join(md))
    for v in verdict:
        print(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "lock", "final"])
    ap.add_argument("--dir", default=str(ROOT / "results" / "week5" / "plain"))
    ap.add_argument("--questions", default=str(ROOT / "data" / "test_questions_week5.csv"))
    ap.add_argument("--faq", default=str(ROOT / "data" / "faq.csv"))
    ap.add_argument("--far", type=float, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "lock" and a.far is None:
        sys.exit("lock needs --far <cap>, for example --far 0.10")
    {"tune": cmd_tune, "lock": cmd_lock, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
