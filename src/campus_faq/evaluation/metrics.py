"""Metrics shared by every evaluation: accept rule, per-question outcome, KPIs, confidence interval,
rule-based error categories.

Accept rule (the same for every method): answer if best score >= threshold and best score > 0,
otherwise fall back (OUT_OF_SCOPE).
"""
from ..baseline import tokenize

OOS = "OUT_OF_SCOPE"


def decide(ranked, threshold):
    """(accepted, predicted_faq_id) for a ranking and a threshold."""
    best_id, best = ranked[0]
    ok = best >= threshold and best > 0
    return ok, (best_id if ok else OOS)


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
