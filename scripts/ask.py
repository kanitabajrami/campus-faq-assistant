"""Ask the assistant from the command line:  python scripts/ask.py "your question"."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from campus_faq.assistant import main  # noqa: E402

if __name__ == "__main__":
    main()
