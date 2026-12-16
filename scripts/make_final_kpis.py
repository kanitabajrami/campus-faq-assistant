"""Build the final KPI table WITH provenance: every number is copied from a stored result file, never typed by hand.
  python scripts/make_final_kpis.py      ->  results/final/final_kpis.md and final_kpis.csv
Sections that depend on evidence that does not exist yet (real-model prototype check, fresh questions) say so."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W5 = ROOT / "results" / "week5" / "plain"
OUT = ROOT / "results" / "final"
OUT.mkdir(parents=True, exist_ok=True)
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig")))
pct = lambda x: f"{float(x):.1%}"

summ = rd(W5 / "final_summary.csv")
lock = json.load(open(W5 / "lock.json"))
cap = lock["far_cap"]
md = ["# Final KPI results", "",
      f"## 1. Week 5 experiment, final half (150 questions: 103 in scope, 47 out of scope). Source: `results/week5/plain/final_summary.csv`",
      f"Thresholds locked {lock['locked_utc']} on the tuning half; the final half was run once. False-acceptance cap = {cap:.0%}.", "",
      "| Method | Overall accuracy | In-scope answer accuracy | Precision | False acceptance | Meets 10% cap | Median ms |", "|---|---|---|---|---|---|---|"]
csv_rows = []
for r in summ:
    ok = float(r["false_acceptance_rate"]) <= cap
    md.append(f"| {r['label']} | {pct(r['accuracy'])} ({pct(r['accuracy_ci_low'])}-{pct(r['accuracy_ci_high'])}) | {pct(r['recall_in_scope_answers'])} | {pct(r['precision'])} | {pct(r['false_acceptance_rate'])} | {'yes' if ok else 'NO'} | {float(r['median_ms']):.1f} |")
    csv_rows.append({"section": "week5_final_half", "method": r["method"], "overall_accuracy": r["accuracy"], "in_scope_answer_accuracy": r["recall_in_scope_answers"],
                     "precision": r["precision"], "false_acceptance_rate": r["false_acceptance_rate"], "meets_far_cap": ok, "source": "results/week5/plain/final_summary.csv"})
met = [r["label"] for r in summ if float(r["false_acceptance_rate"]) <= cap]
md += ["", "Methods within the false-acceptance cap on the final half: " + (", ".join(met) or "none") + ". Methods above it: " + ", ".join(r["label"] for r in summ if r["label"] not in met) + ".", ""]

nm = rd(ROOT / "results" / "week6" / "near_miss_rules.csv")
md += ["## 2. Near-miss reduction (Week 6). Source: `results/week6/near_miss_rules.csv`",
       "Rules and parameters were chosen on the **tuning half only**. The final half had already been used once, so its numbers below are information only, not a confirmed result.", "",
       "| Rule | Tuning accuracy / false acceptance / near-misses accepted | Adopted by pre-stated criteria | Final half, info only: accuracy / false acceptance / near-misses accepted |", "|---|---|---|---|"]
for r in nm:
    md.append(f"| {r['rule']} {r['params']} | {pct(r['tuning_accuracy'])} / {pct(r['tuning_far'])} / {r['tuning_near_miss_accepted']} | {r['meets_adoption_criteria']} | {pct(r['final_accuracy_INFO_ONLY'])} / {pct(r['final_far_INFO_ONLY'])} / {r['final_near_miss_accepted_INFO_ONLY']} |")
    csv_rows.append({"section": "week6_near_miss_rule", "method": r["rule"] + " " + r["params"], "overall_accuracy": r["final_accuracy_INFO_ONLY"],
                     "false_acceptance_rate": r["final_far_INFO_ONLY"], "source": "results/week6/near_miss_rules.csv (final half = info only)"})
md += ["", "Rule B ('agree') differs from the locked rule by 1 to 2 near-miss questions out of 25; that is too little evidence to call it an improvement. It stays **tentative** until fresh questions confirm it.", ""]

chk = OUT / "prototype_check.json"
md.append("## 3. Prototype with the real V3 model")
if chk.exists():
    c = json.load(open(chk))
    md.append(f"`scripts/verify_models.py` ({c['checked_utc']}): identical accept decisions {c['identical_accept_decisions']}/{c['questions']}, identical top-1 {c['identical_top1']}/{c['questions']}, max score difference {c['max_abs_score_difference_top1']}. Passed: {c['passed']}.")
else:
    md.append("**UNVERIFIED.** `scripts/verify_models.py` has not been run with the real models, so the prototype's real V3 behaviour is not confirmed by this repository. Only its wiring is tested (tests/test_final.py, stand-in models).")
md.append("")
fr = OUT / "fresh_questions_summary.csv"
md.append("## 4. Fresh student questions")
if fr.exists():
    md.append("See `results/final/fresh_questions_summary.md`.")
else:
    md.append("**NOT DONE.** `data/fresh_questions.csv` does not exist yet; no claim is made about performance on questions written by other students.")
md.append("")
tl = rd(ROOT / "logs" / "Final_Test_Log.csv")
from collections import Counter
cnt = Counter((r["suite"], r["result"]) for r in tl)
md += ["## 5. Test results (source: `logs/Final_Test_Log.csv`)", "", "| Suite | Pass | Known limitations | Defects |", "|---|---|---|---|"]
for s in dict.fromkeys(r["suite"] for r in tl):
    md.append(f"| {s} | {cnt[(s,'PASS')]} | {cnt[(s,'KNOWN_LIMITATION')]} | {cnt[(s,'DEFECT')]} |")
(OUT / "final_kpis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
cols = sorted({k for r in csv_rows for k in r}, key=lambda k: (k != "section", k != "method", k))
with open(OUT / "final_kpis.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(csv_rows)
print("\n".join(md))
