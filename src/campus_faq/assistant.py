"""Campus FAQ Assistant: the final prototype core.

Workflow: validate input -> AI retrieval (V3 hybrid by default; TF-IDF fallback if the neural models cannot be
loaded) + keyword baseline (no AI) -> accept / "contact this office" message -> response -> masked log.
Run:  python scripts/ask.py "How do I sign up for courses?"   (or: streamlit run app.py)
"""
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from .baseline import OUT_OF_SCOPE, load_faq, match as baseline_match
from .evaluation.metrics import decide
from .retrieval import METHODS, ModelsUnavailable, build_retriever

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FAQ = ROOT / "data" / "faq.csv"
DEFAULT_LOG = ROOT / "logs" / "query_log.csv"
CONFIG_PATH = ROOT / "config.json"          # locked Week 5 thresholds + the chosen method (see README)
FEEDBACK_LOG = ROOT / "logs" / "feedback.csv"
SUGGEST_MAX = 6                             # "did you mean" entries shown when no answer is accepted
REVIEW_MARGIN = 0.10                        # answers this close to the threshold are flagged for review (unvalidated heuristic)
# methods whose score lies between 0 and 1; keyword and BM25 scores are counts / unbounded
UNIT_SCORE = {"tfidf", "semantic", "hybrid_rerank"}


def _load_config():
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


_CFG = _load_config()
DEFAULT_METHOD = _CFG.get("method", "tfidf")
FALLBACK_METHOD = _CFG.get("fallback_method", "tfidf")
THRESHOLDS = {"keyword_baseline": 3, "tfidf": 0.68, "bm25": 6.5, "semantic": 0.59, "hybrid_rerank": 0.805,
              **_CFG.get("thresholds", {})}
ACCEPTANCE_RULE = _CFG.get("acceptance_rule", "threshold")
AGREE_MIN_SCORE = float(_CFG.get("agree_min_v3_score", 0.5))
BASELINE_MIN_OVERLAP = int(THRESHOLDS["keyword_baseline"])
MAX_LEN = 300
MIN_LETTERS = 3
REQUIRED_COLUMNS = {"faq_id", "question", "answer"}
FALLBACK = ("Sorry, I could not find a reliable answer. Please check the official "
            "SEEU website or contact the relevant university office.")


class KnowledgeBaseError(Exception):
    """The FAQ file is missing, malformed or empty."""


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_DIGITS = re.compile(r"\+?\d(?:[\s\-().]?\d){3,}")


def mask_pii(text):
    """Replace e-mail addresses and digit sequences of 4+ digits (student IDs, phone numbers,
    card numbers) before anything is written to a log."""
    return _DIGITS.sub("[number]", _EMAIL.sub("[email]", text or ""))


def validate_question(raw):
    """Return (clean_text, error). error is None for valid input, else (code, message)."""
    if not isinstance(raw, str):
        return "", ("NOT_TEXT", "Please type your question as text.")
    text = " ".join(re.sub(r"[\x00-\x1f\x7f]+", " ", raw).split())
    if not text:
        return "", ("EMPTY", "Please type a question.")
    if len(text) > MAX_LEN:
        return text, ("TOO_LONG", f"Your question is too long (maximum {MAX_LEN} characters). Please shorten it.")
    if sum(ch.isalpha() for ch in text) < MIN_LETTERS:
        return text, ("NO_LETTERS", "Your question needs words. Please use letters, not only numbers or symbols.")
    return text, None


def load_knowledge_base(path):
    """Load and clean the FAQ file; raise KnowledgeBaseError with a clear message."""
    path = Path(path)
    if not path.exists():
        raise KnowledgeBaseError(f"FAQ file not found: {path}")
    try:
        with open(path, newline="", encoding="utf-8") as f:
            header = set(csv.DictReader(f).fieldnames or [])
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        raise KnowledgeBaseError(f"FAQ file cannot be read: {e}")
    missing = REQUIRED_COLUMNS - header
    if missing:
        raise KnowledgeBaseError(f"FAQ file is missing required columns: {sorted(missing)}")
    rows, issues = load_faq(path)
    if not rows:
        raise KnowledgeBaseError("FAQ file has no valid FAQ entries.")
    return rows, issues


class FAQAssistant:
    """method: one of retrieval.METHODS (default from config.json).  acceptance_rule: 'threshold' (the locked Week 5
    rule: score >= threshold) or 'agree' (V3 only: score >= floor AND V2 and V3 choose the same entry).
    retriever: a ready retriever (tests); otherwise it is built, and if the neural models cannot be loaded the
    assistant falls back to FALLBACK_METHOD and says so in `method_note`."""

    def __init__(self, faq_path=DEFAULT_FAQ, threshold=None, log_path=DEFAULT_LOG, method=None,
                 acceptance_rule=None, retriever=None):
        self.method = method or DEFAULT_METHOD
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}; choose one of {METHODS}")
        # the configured rule only applies to V3; any other method uses the plain threshold rule
        self.rule = acceptance_rule or (ACCEPTANCE_RULE if self.method == "hybrid_rerank" else "threshold")
        if self.rule not in ("threshold", "agree"):
            raise ValueError("acceptance_rule must be 'threshold' or 'agree'")
        self.log_path = Path(log_path) if log_path else None
        self.faq, self.kb_issues = load_knowledge_base(faq_path)
        self.method_note = ""
        try:
            self.retriever = retriever or build_retriever(self.method, self.faq)
        except ModelsUnavailable as e:
            self.method_note = (f"The {self.method} models could not be loaded ({e}); running the {FALLBACK_METHOD} "
                                f"fallback instead. Results are NOT those of {self.method}.")
            self.method, self.rule, threshold = FALLBACK_METHOD, "threshold", None
            self.retriever = build_retriever(self.method, self.faq)
        except ValueError as e:                       # e.g. empty vocabulary
            raise KnowledgeBaseError(f"FAQ questions cannot be indexed: {e}")
        if self.rule == "agree" and self.method != "hybrid_rerank":
            raise ValueError("the 'agree' rule needs method 'hybrid_rerank'")
        if threshold is None:
            threshold = AGREE_MIN_SCORE if self.rule == "agree" else THRESHOLDS[self.method]
        low_high = (0, 1) if self.method in UNIT_SCORE else (0, float("inf"))
        if not isinstance(threshold, (int, float)) or not low_high[0] <= threshold <= low_high[1]:
            raise ValueError("threshold must be a number between 0 and 1" if self.method in UNIT_SCORE
                             else "threshold must be a number of at least 0")
        self.threshold = float(threshold)

    # ---- AI step: the chosen retrieval method + accept rule ----
    def _ai(self, question):
        if hasattr(self.retriever, "rank_traced"):
            ranked, sem_top = self.retriever.rank_traced(question)
        else:
            ranked, sem_top = self.retriever.rank(question), None
        by_id = {r["faq_id"]: r for r in self.faq}
        best_id, best = ranked[0]
        accepted, _ = decide(ranked, self.threshold)
        agreement = None if sem_top is None else sem_top[0] == best_id
        if self.rule == "agree":
            accepted = accepted and bool(agreement)
        top3 = [(by_id[f], round(float(sc), 3)) for f, sc in ranked[:3] if sc > 0]
        # "Did you mean": the second model's favourite first, then the re-ranked top 5; never more than SUGGEST_MAX.
        # Shown when no answer is accepted, so a wrong guess costs a click, not a wrong answer.
        sug_ids = ([sem_top[0]] if sem_top else []) + [f for f, sc in ranked[:5] if sc > 0]
        sug = []
        for f in sug_ids:
            if f not in [x[0]["faq_id"] for x in sug]:
                sug.append((by_id[f], round(float(dict(ranked).get(f, 0.0)), 3)))
        sug = sug[:SUGGEST_MAX]
        return {"method": self.method, "rule": self.rule, "accepted": accepted, "score": round(float(best), 3),
                "predicted_faq_id": best_id if accepted else OUT_OF_SCOPE, "agreement": agreement,
                "entry": by_id[best_id] if accepted else None,
                "closest": by_id[best_id] if best > 0 else None, "top3": top3, "suggest": sug}

    @staticmethod
    def contact_message(closest):
        """Low-score message: name the closest topic and its official source, never an invented contact."""
        if not closest:
            return FALLBACK
        topic, url = closest.get("category", "").strip(), closest.get("source_url", "").strip()
        where = f" See {url}." if url else ""
        return (f"I could not find a reliable answer. The closest topic I have is \u201c{topic}\u201d, but it may not answer "
                f"your question.{where} Please contact the university office responsible for this topic, or check the "
                f"official SEEU website.") if topic else FALLBACK

    def ask(self, raw_question):
        """Full workflow for one question. Never raises for bad user input."""
        t0 = time.perf_counter()
        text, error = validate_question(raw_question)
        result = {"question": text, "status": None, "message": None, "ai": None,
                  "baseline": None, "log_warning": None, "suggestions": [], "suggestion_entries": [], "method": self.method,
                  "method_note": self.method_note}
        if error:
            result.update(status="invalid", message=error[1], error_code=error[0])
        else:
            try:
                result["ai"] = self._ai(text)
                b = baseline_match(text, self.faq, min_overlap=BASELINE_MIN_OVERLAP)
                result["baseline"] = {"accepted": b["accepted"], "overlap": b["overlap_score"],
                                      "predicted_faq_id": b["predicted_faq_id"],
                                      "entry": next((r for r in self.faq if r["faq_id"] == b["predicted_faq_id"]), None)}
                if result["ai"]["accepted"]:
                    result["status"], result["message"] = "ok", result["ai"]["entry"]["answer"]
                else:
                    result["status"] = "no_match"
                    result["message"] = self.contact_message(result["ai"]["closest"])
                    result["suggestions"] = [(e["faq_id"], e["question"], sc) for e, sc in result["ai"]["suggest"]]
                    result["suggestion_entries"] = [e for e, _ in result["ai"]["suggest"]]
            except Exception as e:                      # unexpected internal error
                result.update(status="error", message="Something went wrong. Please try again.",
                              error_detail=str(e))
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        result["review_reason"] = self._review_reason(result)
        result["needs_review"] = bool(result["review_reason"])
        result["log_warning"] = self._log(result)
        return result

    def _review_reason(self, r):
        """Why a human should look at this question (empty = no review needed)."""
        if r["status"] == "error":
            return "internal error"
        if r["status"] == "no_match":
            return "no reliable match (possible missing FAQ entry)"
        if r["status"] == "ok" and r["ai"]["score"] < self.threshold + REVIEW_MARGIN:
            return "low-confidence answer"
        return ""

    def record_feedback(self, question, helpful, faq_id=""):
        """Store a student's thumbs up/down (question text is masked). Never raises."""
        try:
            FEEDBACK_LOG.parent.mkdir(parents=True, exist_ok=True)
            new = not FEEDBACK_LOG.exists()
            with open(FEEDBACK_LOG, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["timestamp", "query_text", "faq_id", "helpful"])
                w.writerow([datetime.now().isoformat(timespec="seconds"), mask_pii(question)[:MAX_LEN], faq_id, int(bool(helpful))])
            return None
        except OSError as e:
            return f"Feedback could not be stored: {e}"

    def _log(self, r):
        """Append one row to the query log. A logging failure never breaks the answer."""
        if not self.log_path:
            return None
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            new = not self.log_path.exists()
            with open(self.log_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["timestamp", "query_text", "status", "method", "ai_id", "ai_score",
                                "baseline_id", "baseline_overlap", "latency_ms", "needs_review", "review_reason"])
                t, b = r["ai"], r["baseline"]
                w.writerow([datetime.now().isoformat(timespec="seconds"), mask_pii(r["question"])[:MAX_LEN], r["status"],
                            self.method, t["predicted_faq_id"] if t else "", t["score"] if t else "",
                            b["predicted_faq_id"] if b else "", b["overlap"] if b else "", r["latency_ms"],
                            int(r["needs_review"]), r["review_reason"]])
            return None
        except OSError as e:
            return f"Query log could not be written: {e}"


def show(result):
    print(f"Question : {result['question']!r}")
    print(f"Status   : {result['status']}  ({result['latency_ms']} ms)")
    if result.get("method_note"):
        print("Note     :", result["method_note"])
    if result["status"] in ("ok", "no_match"):
        t, b = result["ai"], result["baseline"]
        print(f"AI ({t['method']}): {t['predicted_faq_id']} (score {t['score']})   Baseline: {b['predicted_faq_id']} (overlap {b['overlap']})")
        if t["entry"]:
            print(f"Matched  : {t['entry']['question']}")
            print(f"Source   : {t['entry'].get('source_url', '')}")
    print(f"Response : {result['message']}")
    for fid, q, sc in result.get("suggestions", []):
        print(f"  closest FAQ (not confident enough to answer): {fid} ({sc})  {q}")
    if result["log_warning"]:
        print("Warning  :", result["log_warning"])


def main():
    try:
        bot = FAQAssistant()
    except KnowledgeBaseError as e:
        sys.exit(f"Cannot start: {e}")
    qs = sys.argv[1:]
    if qs:
        for i, q in enumerate(qs):
            if i:
                print()
            show(bot.ask(q))
    else:
        print("Campus FAQ Assistant (empty line to quit)")
        while True:
            q = input("\nYour question: ")
            if not q.strip():
                break
            show(bot.ask(q))


if __name__ == "__main__":
    main()
