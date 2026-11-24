"""Interactive viewer: underhand tosses from 3-5 m and the arm moving to catch them (same as watch_throws.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from watch_throws import main  # noqa: E402

if __name__ == "__main__":
    main()
