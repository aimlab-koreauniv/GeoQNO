"""Score trained members of one model on a split of their infiltration draws.

Usage, from the repository root:

    python -m src.infiltration.evaluation --model geoqno --draws 35-54 --split test

Every member is first reloaded and its validation error recomputed; scoring stops if it differs from the run record by
more than a relative 1e-6. Writes runs/infiltration/<model>/draw<d>_init<i>.<split>.json. Splits of the paper:
validation on 1-14 (from the run records), test on 0-14 (diagnosis) and 35-54, ood_ks (tripled conductivity) on 0-14
and 35-54.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import evaluation_main  # noqa: E402

if __name__ == '__main__':
    evaluation_main('infiltration')
