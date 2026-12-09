"""Week 5, step A (needs the models; run it in Colab): rank every question with every method.

It does NOT choose thresholds and does not score anything. It only stores, for each method and
question, the top-10 ranked FAQ ids with their scores and the ranking time. Thresholds are chosen
afterwards on the tuning split only (src/week5_eval.py). It also writes the model log.

  python src/week5_rank.py --questions data/test_questions_week5.csv --out results/week5/plain
  python src/week5_rank.py --questions ... --aliases data/faq_aliases.csv --out results/week5/alias
  python src/week5_rank.py ... --stub        # dry run with stand-in models (NOT AI results)
"""
import argparse
import csv
import hashlib
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from baseline import load_faq  # noqa: E402
import methods5 as M  # noqa: E402

TOP = 10
ALL_METHODS = ["keyword_baseline", "tfidf", "bm25", "semantic", "hybrid_rerank"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_aliases(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        if r.get("faq_id") and r.get("alias"):
            out.setdefault(r["faq_id"].strip(), []).append(r["alias"].strip())
    return out


def lib_version(name):
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:  # noqa: BLE001
        return "not installed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faq", default=str(ROOT / "data" / "faq.csv"))
    ap.add_argument("--questions", default=str(ROOT / "data" / "test_questions_week5.csv"))
    ap.add_argument("--aliases", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "week5" / "plain"))
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--stub", action="store_true", help="stand-in encoders: plumbing test, not AI results")
    a = ap.parse_args()

    faq, _ = load_faq(a.faq)
    aliases = load_aliases(a.aliases) if a.aliases else None
    docs = M.build_docs(faq, aliases)
    ids = [r["faq_id"] for r in faq]
    entry_text = {r["faq_id"]: f"{r['question']} {r['answer']}" for r in faq}
    qs = list(csv.DictReader(open(a.questions, encoding="utf-8-sig")))
    want = a.methods.split(",")

    t0 = time.perf_counter()
    built, load_s = {}, {}

    def build(name, fn):
        s = time.perf_counter()
        built[name] = fn()
        load_s[name] = round(time.perf_counter() - s, 2)

    enc = M.stub_encoder() if a.stub else None
    cross = M.stub_cross if a.stub else None
    if "keyword_baseline" in want:
        build("keyword_baseline", lambda: M.KeywordRetriever(docs, ids))
    if "tfidf" in want:
        build("tfidf", lambda: M.TfidfRetriever(docs, ids))
    need_bm25 = "bm25" in want or "hybrid_rerank" in want
    need_sem = "semantic" in want or "hybrid_rerank" in want
    if need_bm25:
        build("bm25", lambda: M.Bm25Retriever(docs, ids))
    if need_sem:
        build("semantic", lambda: M.SemanticRetriever(docs, ids, encoder=enc))
    if "hybrid_rerank" in want:
        build("hybrid_rerank", lambda: M.HybridRerank(built["bm25"], built["semantic"], entry_text, cross=cross))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "stub_models": bool(a.stub), "condition": "alias" if aliases else "plain",
           "faq_file": str(Path(a.faq).name), "faq_sha256": sha256(a.faq), "n_faq": len(ids), "n_documents": len(docs),
           "questions_file": str(Path(a.questions).name), "questions_sha256": sha256(a.questions), "n_questions": len(qs),
           "aliases_file": str(Path(a.aliases).name) if a.aliases else None,
           "aliases_sha256": sha256(a.aliases) if a.aliases else None,
           "python": platform.python_version(), "platform": platform.platform(),
           "libraries": {k: lib_version(k) for k in ("scikit-learn", "rank-bm25", "sentence-transformers", "torch",
                                                     "transformers", "numpy")},
           "models": {"embedding_model": None if a.stub else M.EMBED_MODEL,
                      "embedding_dim": getattr(built.get("semantic"), "dim", None),
                      "cross_encoder": None if a.stub else M.CROSS_MODEL,
                      "tfidf": "TfidfVectorizer(lowercase=True, stop_words='english')",
                      "bm25": "rank_bm25.BM25Okapi (k1=1.5, b=0.75 defaults)",
                      "hybrid": {"fusion": "reciprocal rank fusion k=60", "n_candidates": 10, "n_rerank": 5,
                                 "cross_input": "question + FAQ question + FAQ answer"}},
           "generative_ai_prompt": "none: no generative model and no prompt is used in this system",
           "random_seed": "none needed: no training, no sampling; all methods are deterministic",
           "load_seconds": load_s, "methods": {}}
    try:
        import torch
        log["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        log["device"] = "cpu (torch not installed)"

    for name in [m for m in ALL_METHODS if m in built and m in want]:
        meth, res, times_all = built[name], {}, []
        for q in qs:
            ts, ranked = [], None
            for _ in range(a.repeats):
                s = time.perf_counter()
                ranked = meth.rank(q["query_text"])
                ts.append((time.perf_counter() - s) * 1000)
            res[q["query_id"]] = {"ranked": [[f, round(float(sc), 6)] for f, sc in ranked[:TOP]],
                                  "ms": round(statistics.median(ts), 3)}
            times_all.append(statistics.median(ts))
        (out / f"rankings_{name}.json").write_text(json.dumps(res))
        log["methods"][name] = {"median_ms": round(statistics.median(times_all), 3),
                                "p95_ms": round(sorted(times_all)[int(0.95 * (len(times_all) - 1))], 3)}
        print(f"{name:17s} ranked {len(qs)} questions, median {log['methods'][name]['median_ms']} ms")
    log["total_seconds"] = round(time.perf_counter() - t0, 1)
    (out / "model_log.json").write_text(json.dumps(log, indent=2))
    print("wrote", out, "(STUB / dry run)" if a.stub else "")


if __name__ == "__main__":
    main()
