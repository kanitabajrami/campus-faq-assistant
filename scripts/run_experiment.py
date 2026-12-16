"""Experiment step B: tune / lock / final. See README."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from campus_faq.evaluation.experiment import main  # noqa: E402

if __name__ == "__main__":
    main()
