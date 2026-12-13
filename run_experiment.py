"""Entry point: ``python run_experiment.py --config configs/paysim.yaml``.

Works from a fresh clone without installing the package (``src`` is added to the
import path), and identically after ``pip install -e .``.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from delayed_feedback_fraud.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
