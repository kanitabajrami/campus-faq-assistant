"""Check the Week 5 question file before splitting / running anything.
  python src/validate_questions5.py data/test_questions_week5.csv
Errors (must fix) and warnings (look at them). Also prints the quota table and a wording-overlap
check: how much the question copies the wording of its FAQ entry (a copied question makes the
keyword methods look better than they are)."""
import csv
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from baseline import load_faq, normalize, tokenize  # noqa: E402

OOS = "OUT_OF_SCOPE"
IN_TYPES = {"in_scope_direct", "in_scope_paraphrase"}
OUT_TYPES = {"out_of_scope_unrelated", "out_of_scope_near_miss"}
# targets for the whole file (tuning + final together); final half should be >= 150 questions
QUOTA = {"in_scope_direct": 60, "in_scope_paraphrase": 150, "out_of_scope_unrelated": 40, "out_of_scope_near_miss": 50}
COLS = ["query_id", "query_text", "expected_faq_id", "query_type"]


def main(path):
    errs, warns = [], []
    faq, _ = load_faq(ROOT / "data" / "faq.csv")
    fq = {r["faq_id"]: r["question"] for r in faq}
    fq_norm = {normalize(q) for q in fq.values()}
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    if not rows:
        sys.exit("empty file")
    for c in COLS:
        if c not in rows[0]:
            errs.append(f"missing column {c}")
    if errs:
        sys.exit("\n".join(errs))
    old = set()
    p4 = ROOT / "data" / "test_questions_week4.csv"
    if p4.exists():
        old = {normalize(r["query_text"]) for r in csv.DictReader(open(p4, encoding="utf-8"))}
    seen, ids = {}, Counter()
    overlap, covered = [], set()
    for i, r in enumerate(rows, start=2):
        qid, text, exp, ty = (r["query_id"] or "").strip(), (r["query_text"] or "").strip(), (r["expected_faq_id"] or "").strip(), (r["query_type"] or "").strip()
        ids[qid] += 1
        if not qid or not text:
            errs.append(f"row {i}: empty query_id or query_text")
            continue
        if ty not in IN_TYPES | OUT_TYPES:
            errs.append(f"{qid}: unknown query_type '{ty}'")
        expected = [x.strip() for x in exp.split("|") if x.strip()]
        if ty in OUT_TYPES and expected != [OOS]:
            errs.append(f"{qid}: out-of-scope type needs expected_faq_id = {OOS}")
        if ty in IN_TYPES:
            if not expected or OOS in expected:
                errs.append(f"{qid}: in-scope type needs one or more FAQ ids (a|b for two correct answers)")
            for e in expected:
                if e not in fq:
                    errs.append(f"{qid}: unknown faq id {e}")
            covered |= set(expected)
            if expected and expected[0] in fq:
                a, b = tokenize(text), tokenize(fq[expected[0]])
                overlap.append(len(a & b) / len(a | b) if a | b else 0)
        n = normalize(text)
        if n in seen:
            warns.append(f"{qid}: same text as {seen[n]}")
        seen[n] = qid
        if n in fq_norm:
            warns.append(f"{qid}: identical to an FAQ question (not a real test)")
        if n in old:
            warns.append(f"{qid}: also in the Week 4 set (re-check its label against the 134-entry FAQ)")
        if len(text) > 300 or len(re.findall(r"[A-Za-z]", text)) < 3:
            warns.append(f"{qid}: outside the assistant's input limits (3 letters min, 300 chars max)")
    for q, c in ids.items():
        if c > 1:
            errs.append(f"duplicate query_id {q} x{c}")
    cnt = Counter(r["query_type"] for r in rows)
    print(f"{len(rows)} questions in {Path(path).name}")
    print(f"{'type':26s} {'have':>5s} {'target':>6s}")
    for t, tgt in QUOTA.items():
        print(f"{t:26s} {cnt.get(t, 0):5d} {tgt:6d}" + ("   <-- short" if cnt.get(t, 0) < tgt else ""))
    ins = sum(cnt.get(t, 0) for t in IN_TYPES)
    outs = sum(cnt.get(t, 0) for t in OUT_TYPES)
    print(f"in scope {ins}, out of scope {outs}  (out of scope share {100 * outs / len(rows):.0f}%; aim 30-35%)")
    print(f"FAQ entries with at least one question: {len(covered)} of {len(fq)} (aim >= 100)")
    if overlap:
        close = sum(o >= 0.8 for o in overlap)
        print(f"wording overlap with the FAQ question (content-word Jaccard): median {statistics.median(overlap):.2f}, "
              f"{close} questions >= 0.80 ({100 * close / len(overlap):.0f}%)  [copying inflates keyword/TF-IDF results]")
    for w in warns[:40]:
        print("WARNING:", w)
    if len(warns) > 40:
        print(f"... {len(warns) - 40} more warnings")
    for e in errs:
        print("ERROR:", e)
    print("RESULT:", "FIX THE ERRORS ABOVE" if errs else "no errors")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "test_questions_week5.csv"))
