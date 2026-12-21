"""Score trained members of one model on a split of their site amplification draws.

Usage, from the repository root:

    python -m src.site_amplification.evaluation --model geoqno --draws 30-49 --split test

Every member is first reloaded and its validation error recomputed; scoring stops if it differs from the run record by
more than a relative 1e-6. Writes runs/site_amplification/<model>/draw<d>_init<i>.<split>.json. Splits of the paper:
validation on 16-29 (from the run records), test on 30-49.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import evaluation_main  # noqa: E402

if __name__ == '__main__':
    evaluation_main('site_amplification')
