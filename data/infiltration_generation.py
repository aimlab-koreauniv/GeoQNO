"""Generate the datasets of the infiltration task (rainfall infiltration, Richards equation).

Usage, from the repository root:

    python data/infiltration_generation.py --draws 0-14,35-54 [--out data/infiltration] [--workers N]

A draw is fully determined by its number: every split has its own random seed, made from the task, the draw number and
the split name (src/seeds.py). The paper uses draws 0-14 for the exploratory comparisons, with draw 0 for tuning, and
draws 35-54 for the confirmations; every model trains on the first 1,000 of the 3,000 training functions of a draw.

Each draw holds 3,000 training, 500 validation and 1,000 test functions and 500 functions in each shifted set:
ood_ks (tripled reference conductivity, the shifted set of the comparisons), ood_ell (halved correlation length, used
only in the digital-twin section) and ood_sigma (1.5 times the standard deviation, not used). The files are
<out>/draw<d>/<split>.npz with meta.json (see src/geotech/draws.py). Every function is one soil column solved by the
Richards solver; a draw takes about 6,600 solves of 0.1 to 0.3 s each, which --workers spreads over processes without
changing the data. Existing draws are never overwritten; a draw folder without meta.json is incomplete and must be
deleted before that draw is generated again.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.geotech.draws import generation_cli  # noqa: E402


def main(argv=None):
    generation_cli('infiltration', argv, __doc__, Path(__file__).resolve().parent / 'infiltration')


if __name__ == '__main__':
    main()
