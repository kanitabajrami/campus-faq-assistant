"""Week 4 evaluation: tune on the TUNING set only, then run once on the FINAL set.

Protocol (fixed before any result was looked at):
  1. Methods: keyword baseline (no AI) and TF-IDF (AI). Same questions, same accept rule.
  2. Accept rule: answer if best score >= threshold (and > 0), otherwise fall back.
  3. Threshold selection on the TUNING set:
        maximise overall accuracy subject to false-acceptance rate <= 10 %;
        ties -> smallest threshold; if no threshold satisfies the limit -> lowest false acceptance.
  4. The chosen thresholds are saved to config.json and then used ONCE on the FINAL set.
     The untuned defaults (TF-IDF 0.20, baseline 1 shared word) are reported next to them.
  5. Albanian questions are a separate stress test and are not part of the accuracy numbers.
Run:  python src/evaluate.py          (writes results/*.csv|json and config.json)
"""
import csv
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from baseline import load_faq, tokenize  # noqa: E402
from methods import KeywordBaseline, TfidfRetriever, decide  # noqa: E402

FAR_LIMIT = 0.10
GRIDS = {"keyword_baseline": [1, 2, 3, 4],
         "tfidf": [round(x, 2) for x in np.arange(0.01, 0.81, 0.01)],
         "semantic": [round(x, 2) for x in np.arange(0.10, 0.91, 0.02)]}
DEFAULTS = {"keyword_baseline": 1, "tfidf": 0.20, "semantic": 0.50}
OOS = "OUT_OF_SCOPE"


def load_questions():
    rows = list(csv.DictReader(open(ROOT / "data" / "test_questions_week4.csv", encoding="utf-8")))
    for r in rows:
        r["expected"] = set(r["expected_faq_id"].split("|"))
    return rows


def rank_all(method, questions, repeats=5):
    """Rank every question; also time the ranking (median of `repeats` runs, in ms)."""
    out = {}
    for q in questions:
        times, ranked = [], None
        for _ in range(repeats):
            t0 = time.perf_counter()
            ranked = method.rank(q["query_text"])
            times.append((time.perf_counter() - t0) * 1000)
        out[q["query_id"]] = (ranked, statistics.median(times))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def outcome(q, ranked, threshold):
    ok, pred = decide(ranked, threshold)
    in_scope = OOS not in q["expected"]
    correct = (pred in q["expected"]) if in_scope else (not ok)
    top3 = [fid for fid, s in ranked[:3] if s > 0]
    return {"accepted": ok, "pred": pred, "score": ranked[0][1], "in_scope": in_scope, "correct": correct,
            "top3_hit": bool(in_scope and q["expected"] & set(top3)),
            "top1_hit": bool(in_scope and ranked[0][1] > 0 and ranked[0][0] in q["expected"])}


def metrics(questions, ranks, threshold):
    res = [outcome(q, ranks[q["query_id"]], threshold) for q in questions]
    n = len(res)
    ins = [r for r in res if r["in_scope"]]
    oos = [r for r in res if not r["in_scope"]]
    acc_ans = [r for r in res if r["accepted"]]
    right_ans = [r for r in ins if r["accepted"] and r["correct"]]
    precision = len(right_ans) / len(acc_ans) if acc_ans else 0.0
    recall = len(right_ans) / len(ins) if ins else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": n, "n_in_scope": len(ins), "n_out_of_scope": len(oos), "threshold": threshold,
            "overall_accuracy": sum(r["correct"] for r in res) / n,
            "in_scope_answer_accuracy": recall,
            "top3_accuracy": sum(r["top3_hit"] for r in ins) / len(ins) if ins else 0.0,
            "top1_ranking_accuracy": sum(r["top1_hit"] for r in ins) / len(ins) if ins else 0.0,
            "precision": precision, "recall": recall, "f1": f1,
            "fallback_rate": sum(not r["accepted"] for r in res) / n,
            "false_acceptance_rate": sum(r["accepted"] for r in oos) / len(oos) if oos else 0.0,
            "false_rejection_rate": sum(not r["accepted"] for r in ins) / len(ins) if ins else 0.0,
            "wrong_answer_rate": sum(r["accepted"] and not r["correct"] for r in res) / n,
            "correct_overall": sum(r["correct"] for r in res)}


def select_threshold(questions, ranks, grid):
    table = [metrics(questions, ranks, t) for t in grid]
    ok = [m for m in table if m["false_acceptance_rate"] <= FAR_LIMIT]
    if ok:
        best = max(ok, key=lambda m: (m["overall_accuracy"], -m["threshold"]))
        rule = "max overall accuracy with false acceptance <= 10%"
    else:
        best = max(table, key=lambda m: (-m["false_acceptance_rate"], m["overall_accuracy"], -m["threshold"]))
        rule = "no threshold reaches false acceptance <= 10%: lowest false acceptance"
    return best["threshold"], rule, table


def error_category(q, ranked, o, faq_tokens):
    """Rule-based failure category (for the error analysis). Refined after a first look at the
    failures; the methods, thresholds and results themselves were not changed."""
    if o["correct"]:
        return ""
    if not o["in_scope"]:
        return "false acceptance (near-miss)" if q["query_type"] == "out_of_scope_near_miss" else "false acceptance (unrelated)"
    top_id, top_score = ranked[0]
    qt = tokenize(q["query_text"])
    shared = max((len(qt & faq_tokens[e]) for e in q["expected"] if e in faq_tokens), default=0)
    if not o["accepted"]:
        if top_score == 0:
            return "false rejection: no word matches any FAQ (vocabulary mismatch)"
        if top_id in q["expected"]:
            return "false rejection: right entry ranked first, score below threshold"
        if shared == 0:
            return "false rejection: no word shared with the right entry (vocabulary mismatch)"
        return "false rejection: another entry ranked first"
    return "wrong FAQ returned (right entry in top 3)" if o["top3_hit"] else "wrong FAQ returned (right entry not in top 3)"


def main():
    faq, _ = load_faq(ROOT / "data" / "archive" / "faq_week4_60.csv")  # Week 4 experiment is reproduced on the frozen 60-entry FAQ
    faq_tokens = {r["faq_id"]: tokenize(r["question"]) for r in faq}
    qs = load_questions()
    tun = [q for q in qs if q["split"] == "tuning"]
    fin = [q for q in qs if q["split"] == "final"]
    alb = [q for q in qs if q["split"] == "albanian_stress"]
    methods = {"keyword_baseline": KeywordBaseline(faq), "tfidf": TfidfRetriever(faq)}
    ranks = {name: rank_all(m, qs) for name, m in methods.items()}
    R = {n: {qid: v[0] for qid, v in ranks[n].items()} for n in methods}
    T = {n: {qid: v[1] for qid, v in ranks[n].items()} for n in methods}

    # ---- 1. tuning (tuning set only) ----
    chosen, sweeps = {}, {}
    for name in methods:
        thr, rule, table = select_threshold(tun, R[name], GRIDS[name])
        chosen[name] = thr
        sweeps[name] = (rule, table)
    json.dump({"tfidf_threshold": chosen["tfidf"], "baseline_min_overlap": chosen["keyword_baseline"],
               "selection_rule": "max overall accuracy on the tuning set with false acceptance <= 10%",
               "tuned_on": "tuning split only"}, open(ROOT / "config.json", "w"), indent=2)

    # ---- 2. final set, run once ----
    summary, per_q = [], []
    for name in methods:
        for label, thr in (("tuned", chosen[name]), ("default", DEFAULTS[name])):
            m = metrics(fin, R[name], thr)
            lat = [T[name][q["query_id"]] for q in fin]
            m.update({"method": name, "setting": label, "median_ms": statistics.median(lat),
                      "p95_ms": float(np.percentile(lat, 95)), "errors": 0})
            lo, hi = wilson(m["correct_overall"], m["n"])
            m["overall_ci_low"], m["overall_ci_high"] = lo, hi
            summary.append(m)
    for name in methods:
        thr = chosen[name]
        for q in fin:
            o = outcome(q, R[name][q["query_id"]], thr)
            per_q.append({"query_id": q["query_id"], "query_text": q["query_text"], "query_type": q["query_type"],
                          "expected": q["expected_faq_id"], "method": name, "threshold": thr,
                          "predicted": o["pred"], "score": round(o["score"], 4), "correct": int(o["correct"]),
                          "top3_hit": int(o["top3_hit"]), "latency_ms": round(T[name][q["query_id"]], 3),
                          "error_category": error_category(q, R[name][q["query_id"]], o, faq_tokens)})

    # ---- 3. paired comparison on the final set (tuned settings) ----
    A = {r["query_id"]: r["correct"] for r in per_q if r["method"] == "tfidf"}
    B = {r["query_id"]: r["correct"] for r in per_q if r["method"] == "keyword_baseline"}
    both = sum(A[i] and B[i] for i in A); a_only = sum(A[i] and not B[i] for i in A)
    b_only = sum(B[i] and not A[i] for i in A); neither = sum(not A[i] and not B[i] for i in A)
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    paired = {"both_correct": both, "tfidf_only": a_only, "baseline_only": b_only, "both_wrong": neither,
              "exact_mcnemar_p": p}

    # ---- 4. by query type (final set, tuned) ----
    by_type = []
    for name in methods:
        for ty in sorted({q["query_type"] for q in fin}):
            sub = [q for q in fin if q["query_type"] == ty]
            ms = [outcome(q, R[name][q["query_id"]], chosen[name])["correct"] for q in sub]
            by_type.append({"method": name, "query_type": ty, "correct": sum(ms), "total": len(sub)})

    # ---- 5. Albanian stress test ----
    stress = []
    for name in methods:
        for q in alb:
            o = outcome(q, R[name][q["query_id"]], chosen[name])
            stress.append({"method": name, "query_id": q["query_id"], "query_text": q["query_text"],
                           "expected": q["expected_faq_id"], "predicted": o["pred"], "correct": int(o["correct"])})

    # ---- 6. end-to-end latency of the prototype (validation + both methods), final set ----
    from assistant import FAQAssistant
    bot = FAQAssistant(log_path=None)
    e2e = []
    for q in fin:
        t0 = time.perf_counter(); bot.ask(q["query_text"]); e2e.append((time.perf_counter() - t0) * 1000)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    def dump(name, rows):
        with open(out / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for name in methods:
        dump(f"tuning_sweep_{name}.csv", sweeps[name][1])
    dump("final_summary.csv", summary)
    dump("final_per_question.csv", per_q)
    dump("final_by_type.csv", by_type)
    dump("albanian_stress.csv", stress)
    meta = {"chosen": chosen, "rules": {n: sweeps[n][0] for n in methods}, "paired_final": paired,
            "n_tuning": len(tun), "n_final": len(fin), "n_albanian": len(alb),
            "tuning_at_chosen": {n: next(m for m in sweeps[n][1] if m["threshold"] == chosen[n]) for n in methods},
            "e2e_ms": {"median": statistics.median(e2e), "p95": float(np.percentile(e2e, 95))},
            "error_categories_final": {n: dict(Counter(r["error_category"] for r in per_q if r["method"] == n and r["error_category"])) for n in methods}}
    json.dump(meta, open(out / "evaluation_meta.json", "w"), indent=2, default=str)

    print(f"tuning n={len(tun)}  final n={len(fin)}  albanian n={len(alb)}")
    for n in methods:
        t = meta["tuning_at_chosen"][n]
        print(f"[tuning] {n}: chosen threshold {chosen[n]}  ({sweeps[n][0]}); tuning acc {t['overall_accuracy']:.3f}, FAR {t['false_acceptance_rate']:.3f}")
    for m in summary:
        print(f"[final] {m['method']:16s} {m['setting']:7s} thr={m['threshold']:<5} acc={m['overall_accuracy']:.3f} "
              f"inscope={m['in_scope_answer_accuracy']:.3f} top1rank={m['top1_ranking_accuracy']:.3f} top3={m['top3_accuracy']:.3f} P={m['precision']:.3f} "
              f"R={m['recall']:.3f} F1={m['f1']:.3f} fallback={m['fallback_rate']:.3f} FAR={m['false_acceptance_rate']:.3f} "
              f"FRR={m['false_rejection_rate']:.3f} med={m['median_ms']:.2f}ms p95={m['p95_ms']:.2f}ms")
    print("paired:", paired)
    print("e2e ms:", meta["e2e_ms"])


if __name__ == "__main__":
    main()
