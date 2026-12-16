"""Split the experiment questions into tuning and final once (seed 42). See README."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from campus_faq.evaluation.split import main  # noqa: E402

if __name__ == "__main__":
    main()
