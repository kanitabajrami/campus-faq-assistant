"""Week 6: can a stricter acceptance rule reduce near-miss acceptance? (exploratory, uses stored rankings only)

Candidate rules for V3 (all use scores that were already stored in results/week5/plain/rankings_*.json):
  A  baseline        accept if V3 score >= t                                  (the locked Week 5 rule)
  B  agree           accept if V3 score >= t  AND  V2 and V3 pick the same top-1 entry
  C  v2floor         accept if V3 score >= t  AND  V2 score >= s
  D  margin          accept if V3 score >= t  AND  V3 top-1 minus top-2 score >= m

Protocol (fixed before looking at any result):
  * parameters are chosen on the TUNING half only: highest tuning accuracy with false acceptance <= the locked cap
    (0.10); ties -> the smaller / simpler parameters;
  * a candidate is ADOPTED only if on the tuning half: false acceptance <= cap, accuracy >= accuracy of rule A - 0.02,
    and strictly fewer near-miss questions accepted than rule A;
  * the FINAL half was already scored once for the Week 5 report, so numbers on it are shown for information only:
    they cannot confirm a rule. Confirmation needs fresh questions (see docs/fresh_questions_instructions.md).

  python scripts/explore_near_miss_rules.py            writes results/week6/near_miss_rules.csv and .md
"""
import csv
import json
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from campus_faq.evaluation.experiment import load_questions, load_rankings  # noqa: E402

OOS = "OUT_OF_SCOPE"
PLAIN = ROOT / "results" / "week5" / "plain"
CAP = json.loads((PLAIN / "lock.json").read_text())["far_cap"]
T_LOCKED = json.loads((PLAIN / "lock.json").read_text())["thresholds"]["hybrid_rerank"]["threshold"]


def features(ranks, qid):
    v3, v2 = ranks["hybrid_rerank"][0][qid], ranks["semantic"][0][qid]
    return {"v3_id": v3[0][0], "v3": v3[0][1], "v3_2": v3[1][1] if len(v3) > 1 else 0.0, "v2_id": v2[0][0], "v2": v2[0][1]}


def accept(rule, f, p):
    if f["v3"] < p["t"] or f["v3"] <= 0:
        return False
    if rule == "A_baseline":
        return True
    if rule == "B_agree":
        return f["v2_id"] == f["v3_id"]
    if rule == "C_v2floor":
        return f["v2"] >= p["s"]
    if rule == "D_margin":
        return f["v3"] - f["v3_2"] >= p["m"]


def evaluate(qs, feats, rule, p):
    n_ok = n_in = n_out = acc_out = right = acc_near = n_near = 0
    for q in qs:
        f = feats[q["query_id"]]
        a = accept(rule, f, p)
        if OOS in q["expected"]:
            n_out += 1
            acc_out += a
            if q["query_type"] == "out_of_scope_near_miss":
                n_near += 1
                acc_near += a
            n_ok += (not a)
        else:
            n_in += 1
            hit = a and f["v3_id"] in q["expected"]
            right += hit
            n_ok += hit or False
    n = len(qs)
    return {"accuracy": n_ok / n, "recall": right / n_in, "far": acc_out / n_out, "near_miss_accepted": acc_near,
            "near_miss_total": n_near, "n": n}


def grid(rule):
    ts = [round(x, 3) for x in [i / 200 for i in range(100, 200)]]  # 0.50 .. 0.995
    if rule in ("A_baseline", "B_agree"):
        return [{"t": t} for t in ts]
    if rule == "C_v2floor":
        return [{"t": t, "s": round(s, 2)} for t, s in product(ts, [i / 100 for i in range(30, 91, 2)])]
    if rule == "D_margin":
        return [{"t": t, "m": round(m, 2)} for t, m in product(ts, [i / 100 for i in range(0, 81, 4)])]


def main():
    qs = load_questions(ROOT / "data" / "test_questions_week5.csv")
    tun = [q for q in qs if q["split"] == "tuning"]
    fin = [q for q in qs if q["split"] == "final"]
    ranks = load_rankings(PLAIN)
    feats = {q["query_id"]: features(ranks, q["query_id"]) for q in qs}
    rows, chosen = [], {}
    for rule in ["A_baseline", "B_agree", "C_v2floor", "D_margin"]:
        best = None
        for p in grid(rule):
            m = evaluate(tun, feats, rule, p)
            if m["far"] <= CAP:
                key = (m["accuracy"], -sum(p.values()))      # highest accuracy; ties -> smaller parameters
                if best is None or key > best[0]:
                    best = (key, p, m)
        chosen[rule] = best
    a_tun = chosen["A_baseline"][2]
    for rule, (_k, p, mt) in chosen.items():
        mf = evaluate(fin, feats, rule, p)
        adopt = (rule != "A_baseline" and mt["far"] <= CAP and mt["accuracy"] >= a_tun["accuracy"] - 0.02
                 and mt["near_miss_accepted"] < a_tun["near_miss_accepted"])
        rows.append({"rule": rule, "params": json.dumps(p), "tuning_accuracy": round(mt["accuracy"], 4), "tuning_recall": round(mt["recall"], 4),
                     "tuning_far": round(mt["far"], 4), "tuning_near_miss_accepted": f"{mt['near_miss_accepted']}/{mt['near_miss_total']}",
                     "meets_adoption_criteria": "n/a (reference)" if rule == "A_baseline" else adopt,
                     "final_accuracy_INFO_ONLY": round(mf["accuracy"], 4), "final_recall_INFO_ONLY": round(mf["recall"], 4),
                     "final_far_INFO_ONLY": round(mf["far"], 4), "final_near_miss_accepted_INFO_ONLY": f"{mf['near_miss_accepted']}/{mf['near_miss_total']}"})
    out = ROOT / "results" / "week6"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "near_miss_rules.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| Rule | Parameters (tuned on tuning half) | Tuning acc | Tuning FAR | Tuning near-miss accepted | Meets adoption criteria | Final acc (info only) | Final FAR (info only) | Final near-miss accepted (info only) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['rule']} | {r['params']} | {100*r['tuning_accuracy']:.1f}% | {100*r['tuning_far']:.1f}% | {r['tuning_near_miss_accepted']} | "
                  f"{r['meets_adoption_criteria']} | {100*r['final_accuracy_INFO_ONLY']:.1f}% | {100*r['final_far_INFO_ONLY']:.1f}% | {r['final_near_miss_accepted_INFO_ONLY']} |")
    (out / "near_miss_rules.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nlocked Week 5 V3 threshold: {T_LOCKED}; cap {CAP}. The final half was already used once: numbers marked INFO_ONLY do not confirm a rule.")


if __name__ == "__main__":
    main()
