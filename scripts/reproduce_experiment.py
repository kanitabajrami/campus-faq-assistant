"""Re-compute the experiment results from the stored model rankings (no models, no internet needed) and
compare them with the committed results.

    python scripts/reproduce_experiment.py            # plain FAQ condition (main result)
    python scripts/reproduce_experiment.py alias      # alias condition

It copies rankings + lock into a scratch folder, runs the final scoring there (the committed results are
never touched) and reports whether every result file is identical.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["final_summary.csv", "final_per_question.csv", "final_by_type.csv", "final_pairwise_mcnemar.csv",
         "final_decision.csv", "comparison_table.md"]


def main():
    cond = sys.argv[1] if len(sys.argv) > 1 else "plain"
    committed = ROOT / "results" / "week5" / cond
    work = Path(tempfile.mkdtemp())
    for f in list(committed.glob("rankings_*.json")) + [committed / "model_log.json", committed / "lock.json"]:
        shutil.copy(f, work / f.name)
    cmd = [sys.executable, str(ROOT / "scripts" / "run_experiment.py"), "final", "--dir", str(work)]
    if cond == "alias":
        cmd += ["--faq", str(ROOT / "data" / "faq.csv")]
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if run.returncode != 0:
        sys.exit(run.stdout + run.stderr)
    ok = True
    for name in FILES:
        a, b = work / name, committed / name
        if not b.exists():
            print(f"  not committed: {name}")
            continue
        same = a.exists() and a.read_bytes().replace(b"\r\n", b"\n") == b.read_bytes().replace(b"\r\n", b"\n")   # Windows checkouts may use CRLF
        ok &= same
        print(f"  {'identical' if same else 'DIFFERENT'}: {name}")
    print("RESULT:", "all committed results reproduced exactly" if ok else "differences found")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
