"""Run every test suite and print one summary.  Usage:  python tests/run_all_tests.py

Each suite runs in its own process and writes its log to logs/last_run/ (the submitted weekly logs are never
overwritten). A suite that crashes is reported as ABORTED, not silently skipped. Exit code 1 if anything failed."""
import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGDIR = ROOT / "logs" / "last_run"
SUITES = [("baseline", "test_baseline.py", "baseline_tests.csv"),
          ("assistant", "test_assistant.py", "assistant_tests.csv"),
          ("protocol", "test_protocol.py", "protocol_tests.csv"),
          ("experiment", "test_experiment.py", "experiment_tests.csv"),
          ("final", "test_final.py", "final_tests.csv")]


def known():
    """Failures that are documented limitations of a method (tests/known_limitations.csv), not defects."""
    path = ROOT / "tests" / "known_limitations.csv"
    return {(r["suite"], r["test_id"]): r for r in csv.DictReader(open(path, encoding="utf-8"))} if path.exists() else {}


def main():
    KNOWN = known()
    LOGDIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TEST_LOG_DIR=str(LOGDIR))
    merged, bad = [], False
    print(f"{'suite':12s} {'result':10s} detail")
    for name, script, log in SUITES:
        (LOGDIR / log).unlink(missing_ok=True)
        run = subprocess.run([sys.executable, str(ROOT / "tests" / script)], capture_output=True, text=True, cwd=ROOT, env=env)
        if run.returncode != 0 or not (LOGDIR / log).exists():
            last = (run.stderr.strip().splitlines() or ["no output"])[-1]
            print(f"{name:12s} {'ABORTED':10s} {last}")
            bad = True
            continue
        rows = list(csv.DictReader(open(LOGDIR / log, encoding="utf-8-sig")))
        for r in rows:   # classify every row: pass / known limitation / defect
            r["result"] = "PASS" if r["status"] == "PASS" else ("KNOWN_LIMITATION" if (name, r["test_id"]) in KNOWN else "DEFECT")
        failed = [r for r in rows if r["result"] == "DEFECT"]
        lim = [r for r in rows if r["result"] == "KNOWN_LIMITATION"]
        bad |= bool(failed)
        print(f"{name:12s} {'FAIL' if failed else 'PASS':10s} {len(rows) - len(failed) - len(lim)} passed, {len(lim)} known limitations, {len(failed)} defects, of {len(rows)}"
              + (f"; defects: {', '.join(r['test_id'] for r in failed)}" if failed else ""))
        merged += [dict(r, suite=name) for r in rows]
    if merged:
        cols = ["suite"] + [c for c in merged[0] if c != "suite"]
        with open(LOGDIR / "all_tests.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(merged)
        print("combined log: logs/last_run/all_tests.csv")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
