"""Run data/demo_questions.csv through the prototype and save what it really answered (results/final/demo_run.csv).
Use the real models for the demonstration:  python scripts/run_demo.py
The expected column is the correct answer; the 'result' column is what the system did, so a miss is visible, not hidden."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from campus_faq.assistant import FAQAssistant  # noqa: E402


def main():
    bot = FAQAssistant(log_path=None)
    print(f"method={bot.method} rule={bot.rule} threshold={bot.threshold}" + (f"\nNOTE: {bot.method_note}" if bot.method_note else ""))
    out = []
    for r in csv.DictReader(open(ROOT / "data" / "demo_questions.csv", encoding="utf-8-sig")):
        a = bot.ask(r["question"])
        got = a["ai"]["predicted_faq_id"] if a["ai"] else a["status"].upper()
        exp = r["expected_faq_id"]
        verdict = "as expected" if (got == exp or (exp == "INVALID" and a["status"] == "invalid")) else "NOT as expected"
        out.append({"demo_id": r["demo_id"], "question": r["question"], "expected": exp, "got": got, "status": a["status"],
                    "score": a["ai"]["score"] if a["ai"] else "", "verdict": verdict, "method": bot.method})
        print(f"{r['demo_id']}  expected {exp:13s} got {got:13s} {verdict}")
    (ROOT / "results" / "final").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results" / "final" / "demo_run.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main()
