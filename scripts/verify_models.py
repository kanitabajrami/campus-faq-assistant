"""Check that the PROTOTYPE (not the experiment code) gives the same V3 results as the stored Colab run.
Needs the real models (pip install -r requirements-models.txt; first run downloads about 100 MB).

  python scripts/verify_models.py            # real models: this is the check that matters
  python scripts/verify_models.py --stub     # dry run of the script itself with stand-in models (NOT valid evidence)

For the 150 final-half questions it runs FAQAssistant (method hybrid_rerank, rule 'threshold', locked threshold 0.805),
compares every accept/reject decision and top-1 entry with results/week5/plain/rankings_hybrid_rerank.json, then also
reports accuracy of the two accept rules ('threshold' = locked; 'agree' = tentative). Writes results/final/prototype_check.json.
Passing = at least 99% identical decisions (GPU and CPU differ in the last decimals)."""
import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from campus_faq import retrieval as R  # noqa: E402
from campus_faq.assistant import FAQAssistant  # noqa: E402
from campus_faq.baseline import load_faq  # noqa: E402
from campus_faq.evaluation.metrics import OOS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    a = ap.parse_args()
    faq, _ = load_faq(ROOT / "data" / "faq.csv")
    kw = {}
    if a.stub:
        kw["retriever"] = R.build_retriever("hybrid_rerank", faq, encoder=R.stub_encoder(), cross=R.stub_cross)
    bots = {rule: FAQAssistant(method="hybrid_rerank", acceptance_rule=rule, log_path=None,
                               threshold=0.805 if rule == "threshold" else None, **kw) for rule in ("threshold", "agree")}
    if bots["threshold"].method != "hybrid_rerank":
        sys.exit("The real V3 models could not be loaded, so nothing was verified:\n" + bots["threshold"].method_note)
    stored = json.load(open(ROOT / "results" / "week5" / "plain" / "rankings_hybrid_rerank.json"))
    qs = [q for q in csv.DictReader(open(ROOT / "data" / "test_questions_week5.csv", encoding="utf-8-sig")) if q["split"] == "final"]
    same = same_top = 0
    maxdiff = 0.0
    right = {"threshold": 0, "agree": 0}
    for q in qs:
        exp = set(q["expected_faq_id"].split("|"))
        for rule, bot in bots.items():
            r = bot._ai(q["query_text"])
            right[rule] += (r["predicted_faq_id"] in exp) if r["accepted"] else (OOS in exp)
            if rule == "threshold":
                s = stored[q["query_id"]]["ranked"]
                st_accept = s[0][1] >= 0.805 and s[0][1] > 0
                same += (r["accepted"] == st_accept)
                same_top += (r["closest"]["faq_id"] == s[0][0]) if r["closest"] else 0
                maxdiff = max(maxdiff, abs(r["score"] - s[0][1]))
    n = len(qs)
    out = {"checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stub_models": a.stub,
           "python": platform.python_version(), "questions": n, "identical_accept_decisions": same,
           "identical_top1": same_top, "max_abs_score_difference_top1": round(maxdiff, 4),
           "overall_accuracy_threshold_rule": round(right["threshold"] / n, 3),
           "overall_accuracy_agree_rule": round(right["agree"] / n, 3),
           "passed": (not a.stub) and same >= 0.99 * n}
    (ROOT / "results" / "final").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "final" / ("prototype_check_STUB_NOT_EVIDENCE.json" if a.stub else "prototype_check.json")).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print("PASSED" if out["passed"] else ("DRY RUN ONLY - not evidence" if a.stub else "FAILED: investigate before reporting prototype results"))


if __name__ == "__main__":
    main()
