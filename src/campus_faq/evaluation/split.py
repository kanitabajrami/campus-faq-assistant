"""Split the experiment questions into tuning and final ONCE (fixed seed) and write a manifest.
  python scripts/make_split.py            (refuses to run again unless --force)
Stratified by query_type, about 50/50. """
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEED = 42


def main():
    src = ROOT / "data" / "test_questions_week5.csv"
    man = ROOT / "data" / "split_manifest_week5.json"
    if man.exists() and "--force" not in sys.argv:
        sys.exit("STOP: the split already exists (data/split_manifest_week5.json). Use --force only if you will disclose it.")
    rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
    by = defaultdict(list)
    for r in rows:
        by[r["query_type"]].append(r)
    for t, items in by.items():
        items.sort(key=lambda r: r["query_id"])
        random.Random(f"{SEED}-{t}").shuffle(items)
        for i, r in enumerate(items):
            r["split"] = "tuning" if i % 2 == 0 else "final"
    rows.sort(key=lambda r: r["query_id"])
    cols = ["query_id", "query_text", "expected_faq_id", "query_type", "split", "notes"]
    with open(src, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows([{c: r.get(c, "") for c in cols} for r in rows])
    out = {"seed": SEED, "rule": "stratified by query_type, about 50/50", "totals": Counter(r["split"] for r in rows),
           "counts": {s: Counter(r["query_type"] for r in rows if r["split"] == s) for s in ("tuning", "final")}}
    man.write_text(json.dumps(out, indent=2))
    print(dict(out["totals"]))
    for s in ("tuning", "final"):
        print(s, dict(out["counts"][s]))


if __name__ == "__main__":
    main()
