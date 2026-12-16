"""For each fresh question: is the right FAQ entry found at all, and what stops it being shown?
  python scripts/diagnose_fresh.py data/fresh_questions.csv   (real models needed)
Prints one line per question and a summary; writes results/final/fresh_diagnosis.csv."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from campus_faq.assistant import FAQAssistant  # noqa: E402

LOCKED = 0.805
bot = FAQAssistant(method="hybrid_rerank", acceptance_rule="threshold", log_path=None)
if bot.method != "hybrid_rerank":
    sys.exit("The real models are not loaded: " + bot.method_note)
rows, out = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))), []
for r in rows:
    exp = set(r["expected_faq_id"].split("|"))
    ranked, sem = bot.retriever.rank_traced(r["query_text"])
    ids = [f for f, _ in ranked]
    pos = next((i + 1 for i, f in enumerate(ids) if f in exp), None)
    top, score = ranked[0]
    agree = sem[0] == top
    if top in exp:
        why = "SHOWN" if (score >= LOCKED and agree) else ("score below 0.805" if score < LOCKED else "models disagree")
        if score >= LOCKED and not agree:
            why = "right entry, but V2 disagrees"
    elif pos and pos <= 5:
        why = f"right entry is only #{pos} in V3 ranking"
    elif pos:
        why = f"right entry ranked #{pos} (not reranked)"
    else:
        why = "right entry not in the 10 candidates"
    sug = ([sem[0]] + ids[:5])
    hit = any(f in exp for f in sug[:6])
    out.append({"id": r["query_id"], "question": r["query_text"][:70], "expected": r["expected_faq_id"], "v3_top": top, "v3_score": round(score, 3),
                "v2_top": sem[0], "rank_of_right_entry": pos or "none", "right_score": next((round(s, 3) for f, s in ranked if f in exp), ""), "in_did_you_mean": hit, "why": why})
    print(f"{r['query_id']} exp {r['expected_faq_id']:<22} V3 {top} {score:.2f} | V2 {sem[0]} | right at #{pos} | {why}")
from collections import Counter
c = Counter(o["why"].split(" #")[0] if o["why"].startswith("right entry is only") else o["why"] for o in out)
print("\nRight entry shown as an answer or in the \"did you mean\" list:", sum(o["in_did_you_mean"] for o in out), "of", len(out))
print("\nSUMMARY"); [print(f"  {n:3d}  {w}") for w, n in c.most_common()]
(ROOT / "results" / "final").mkdir(parents=True, exist_ok=True)
with open(ROOT / "results" / "final" / "fresh_diagnosis.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
