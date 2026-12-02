"""Create the tuning / final split of the test questions ONCE (fixed seed).

 - The split is stratified by query_type, about half of each type goes to each set.
 - Albanian questions are not split: they form a separate stress test (the assistant is English only).
 - The manifest stores a hash of the question texts and labels, so a later change is detectable.
Run:  python src/make_split.py
"""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
src = ROOT / "data" / "test_questions_week4.csv"
rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
by_type = defaultdict(list)
for r in rows:
    by_type[r["query_type"]].append(r)
for t, items in by_type.items():
    items.sort(key=lambda r: r["query_id"])
    if t == "in_scope_albanian":
        for r in items:
            r["split"] = "albanian_stress"
        continue
    random.Random(f"{SEED}-{t}").shuffle(items)
    for i, r in enumerate(items):
        r["split"] = "tuning" if i % 2 == 0 else "final"
rows.sort(key=lambda r: r["query_id"])
cols = ["query_id", "query_text", "expected_faq_id", "query_type", "split", "notes"]
with open(src, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows([{c: r.get(c, "") for c in cols} for r in rows])
digest = hashlib.sha256("\n".join(f"{r['query_id']}|{r['query_text']}|{r['expected_faq_id']}" for r in rows).encode()).hexdigest()
manifest = {"seed": SEED, "rule": "stratified by query_type, about 50/50, Albanian kept separate",
            "counts": {s: Counter(r["query_type"] for r in rows if r["split"] == s) for s in ("tuning", "final", "albanian_stress")},
            "totals": Counter(r["split"] for r in rows), "questions_sha256": digest}
json.dump(manifest, open(ROOT / "data" / "split_manifest.json", "w"), indent=2)
print(dict(manifest["totals"]))
for s in ("tuning", "final"):
    print(s, dict(manifest["counts"][s]))
