"""Charts for the Week 4 report, drawn only from results/week4/*.csv.  Run: python scripts/make_charts.py"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "results" / "week4"; E = R.parent.parent / "evidence"
C = {"keyword_baseline": "#7a8794", "tfidf": "#1f5f99"}; N = {"keyword_baseline": "Keyword baseline (no AI)", "tfidf": "TF-IDF (AI)"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

s = pd.read_csv(R / "final_summary.csv")
fig, ax = plt.subplots(figsize=(8, 4.2)); labs = ["Overall accuracy", "In-scope answer\naccuracy", "Fallback rate", "False acceptance\nrate"]
cols = ["overall_accuracy", "in_scope_answer_accuracy", "fallback_rate", "false_acceptance_rate"]
for j, setting in enumerate(["tuned", "default"]):
    for i, m in enumerate(["keyword_baseline", "tfidf"]):
        pass
w = 0.2
for k, (m, st) in enumerate([(m, st) for m in ["keyword_baseline", "tfidf"] for st in ["tuned"]]):
    row = s[(s.method == m) & (s.setting == st)].iloc[0]
    xs = [x + (k - 0.5) * 0.35 for x in range(4)]
    b = ax.bar(xs, [row[c] * 100 for c in cols], 0.35, color=C[m], label=N[m])
    for x, c in zip(xs, cols): ax.text(x, row[c] * 100 + 1, f"{row[c]*100:.0f}%", ha="center", fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_ylabel("%"); ax.set_ylim(0, 100)
ax.set_title("Final set (n=79), tuned thresholds"); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(E / "chart_final_metrics.png", dpi=200); plt.close()

t = pd.read_csv(R / "tuning_sweep_tfidf.csv")
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(t.threshold, t.overall_accuracy * 100, color="#1f5f99", lw=2, label="Overall accuracy")
ax.plot(t.threshold, t.false_acceptance_rate * 100, color="#c0392b", lw=2, label="False acceptance")
ax.plot(t.threshold, t.false_rejection_rate * 100, color="#e08e0b", lw=2, label="False rejection")
ax.axhline(10, color="#c0392b", ls=":", lw=1); ax.text(0.01, 11.5, "10% false-acceptance limit", color="#c0392b", fontsize=9)
ax.axvline(0.74, color="k", ls="--", lw=1); ax.text(0.745, 90, "chosen 0.74", fontsize=9)
ax.set_ylim(0, 100); ax.set_xlabel("TF-IDF threshold"); ax.set_ylabel("%"); ax.set_title("Threshold sweep, tuning set only (n=83)"); ax.legend(frameon=False, loc="center left")
fig.tight_layout(); fig.savefig(E / "chart_threshold_sweep.png", dpi=200); plt.close()

b = pd.read_csv(R / "tuning_sweep_keyword_baseline.csv")
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(b.iloc[:, 3].astype(int), b.overall_accuracy * 100, "o-", color="#7a8794", label="Overall accuracy")
ax.plot(b.iloc[:, 3].astype(int), b.false_acceptance_rate * 100, "o-", color="#c0392b", label="False acceptance")
ax.set_xlabel("Minimum shared words"); ax.set_ylabel("%"); ax.set_xticks(b.iloc[:, 3].astype(int)); ax.set_title("Baseline sweep, tuning set"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(E / "chart_baseline_sweep.png", dpi=200); plt.close()

q = pd.read_csv(R / "final_by_type.csv"); q["pct"] = q.correct / q.total * 100
types = ["in_scope_direct", "in_scope_paraphrase", "out_of_scope_unrelated", "out_of_scope_near_miss"]
nice = {"in_scope_direct": "In scope:\nclose wording", "in_scope_paraphrase": "In scope:\nparaphrase", "out_of_scope_unrelated": "Out of scope:\nunrelated", "out_of_scope_near_miss": "Out of scope:\nnear miss"}
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for k, m in enumerate(["keyword_baseline", "tfidf"]):
    d = q[q.method == m].set_index("query_type").loc[types]; xs = [x + (k - 0.5) * 0.35 for x in range(4)]
    ax.bar(xs, d.pct, 0.35, color=C[m], label=N[m])
    for x, (_, r) in zip(xs, d.iterrows()): ax.text(x, r.pct + 1, f"{int(r.correct)}/{int(r.total)}", ha="center", fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels([nice[t] for t in types]); ax.set_ylabel("% correct"); ax.set_ylim(0, 110)
ax.set_title("Final set: correct answers by question type (tuned thresholds)"); ax.legend(frameon=False, loc="upper center", ncol=2); fig.tight_layout(); fig.savefig(E / "chart_by_type.png", dpi=200); plt.close()

pq = pd.read_csv(R / "final_per_question.csv"); pq = pq[pq.correct == 0].copy()
pq["grp"] = pq.error_category.str.replace(r" \(right entry.*\)", "", regex=True).str.replace(r"false rejection: .*mismatch\)", "false rejection: vocabulary mismatch", regex=True)
pq["grp"] = pq.grp.str.replace("false rejection: right entry ranked first, score below threshold", "false rejection: score below threshold").str.replace("false rejection: another entry ranked first", "false rejection: other entry ranked first")
g = pq.groupby(["grp", "method"]).size().unstack(fill_value=0).reindex(columns=["keyword_baseline", "tfidf"], fill_value=0)
g = g.loc[g.sum(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(9, 4.2)); y = range(len(g))
for k, m in enumerate(["keyword_baseline", "tfidf"]):
    ax.barh([i + (k - 0.5) * 0.38 for i in y], g[m], 0.38, color=C[m], label=N[m])
    for i, v in zip(y, g[m]): ax.text(v + 0.2, i + (k - 0.5) * 0.38, str(v), va="center", fontsize=9)
ax.set_yticks(list(y)); ax.set_yticklabels(g.index); ax.set_xlabel("Number of errors (final set)"); ax.set_title("What goes wrong: errors by category"); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(E / "chart_errors.png", dpi=200); plt.close(); print(g)
