"""Streamlit page for the Campus FAQ Assistant.  Run: streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from campus_faq.assistant import FAQAssistant, KnowledgeBaseError, MAX_LEN  # noqa: E402

st.set_page_config(page_title="Campus FAQ Assistant", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Loading the models (the first run downloads about 100 MB)...")
def get_bot():
    return FAQAssistant()


st.title("🎓 Campus FAQ Assistant")
st.caption("ECS-609 prototype · answers come only from the verified FAQ entries · always confirm with the official SEEU office")

try:
    bot = get_bot()
except KnowledgeBaseError as e:
    st.error(f"The FAQ could not be loaded. {e}")
    st.stop()

with st.sidebar:
    st.markdown(f"**AI method:** `{bot.method}`  \n**Accept rule:** `{bot.rule}`")
    if bot.method_note:
        st.warning(bot.method_note)
    if bot.rule == "agree":
        st.caption("Rule 'agree' is tentative: chosen on the tuning data and not yet confirmed on new questions.")
    bot.threshold = st.slider("Minimum score", 0.0, 1.0 if bot.method in ("tfidf", "semantic", "hybrid_rerank") else 12.0,
                              float(bot.threshold), 0.01,
                              help="Answers with a score below this value are not shown. Default = the value chosen on the tuning set.")
    st.markdown("**Try an example**")
    examples = ["How do I sign up for courses?", "Where can I check the exam timetable?",
                "My MySEEU account is locked", "What is the best pizza in town?"]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["q"] = ex

st.sidebar.caption(f"FAQ entries loaded: {len(bot.faq)}")

question = st.text_input("Ask a question about the university", key="q", max_chars=None,
                         placeholder="e.g. How can I request a transcript?")
if st.button("Ask", type="primary") or question:
    r = bot.ask(question)
    if r["status"] == "invalid":
        st.warning(r["message"])
    elif r["status"] == "error":
        st.error(r["message"])
    else:
        left, right = st.columns(2)
        t, b = r["ai"], r["baseline"]
        with left:
            st.subheader(f"AI: {t['method']}")
            if r["status"] == "ok":
                st.success(r["message"])
                st.markdown(f"**Matched FAQ:** {t['entry']['question']}  \n**Score:** {t['score']}  \n"
                            f"**Source:** {t['entry'].get('source_url', '')}  \n**Last verified:** {t['entry'].get('last_verified', '')}")
            else:
                st.info(r["message"])
                st.caption(f"Best score {t['score']}; minimum score {bot.threshold}" + ("; the two models did not agree." if t.get("agreement") is False else "."))
                if r["suggestion_entries"]:
                    st.markdown("**Did you mean one of these?** I am not confident enough to answer automatically, "
                                "so check whether one of these FAQ entries is what you need:")
                    for e in r["suggestion_entries"]:
                        with st.expander(e["question"]):
                            st.write(e["answer"])
                            st.caption(f"Source: {e.get('source_url', '')}  |  Last verified: {e.get('last_verified', '')}  |  "
                                       "Suggested, not confirmed: please check it against the source.")
        with right:
            st.subheader("Keyword baseline (no AI)")
            if b["accepted"]:
                st.success(b["entry"]["answer"])
                st.markdown(f"**Matched FAQ:** {b['entry']['question']}  \n**Shared words:** {b['overlap']}")
            else:
                st.info("No FAQ shares a content word with your question.")
        with st.expander("Top 3 candidates"):
            for entry, score in t["top3"] or []:
                st.write(f"{entry['faq_id']} · {score} · {entry['question']}")
            if not t["top3"]:
                st.write("No candidate has a score above zero.")
        st.caption(f"Response time: {r['latency_ms']} ms")
        if r["status"] == "ok" and r["needs_review"]:
            st.warning("Low-confidence answer: please confirm it with the responsible SEEU office.")
        if r["needs_review"]:
            st.caption(f"Flagged for staff review: {r['review_reason']}.")
        c1, c2, _ = st.columns([1, 1, 6])
        fid = t["predicted_faq_id"] if t["accepted"] else ""
        if c1.button("👍 Helpful", key="up_" + r["question"]):
            w = bot.record_feedback(r["question"], True, fid); st.caption(w or "Thank you for your feedback.")
        if c2.button("👎 Not helpful", key="down_" + r["question"]):
            w = bot.record_feedback(r["question"], False, fid); st.caption(w or "Thank you. The question was flagged for review.")
    if r.get("log_warning"):
        st.caption("⚠️ " + r["log_warning"])
