"""Generate the datasets of the site amplification task (seismic site response of a layered soil column).

Usage, from the repository root:

    python data/site_amplification_generation.py --draws 15-49 [--out data/site_amplification]

A draw is fully determined by its number: every split has its own random seed, made from the task, the draw number and
the split name (src/seeds.py). The paper uses draws 15-29 for the exploratory comparisons, with draw 15 for tuning, and
draws 30-49 for the confirmation; every model trains on the first 1,000 of the 3,000 training functions of a draw.

Each draw holds 3,000 training, 500 validation and 1,000 test functions and 500 functions in each shifted set
(ood_sigma and ood_ell, not used in the paper). The files are <out>/draw<d>/<split>.npz with meta.json (see
src/geotech/draws.py). The transfer functions come from an exact recursion, so a draw takes a few seconds. Existing
draws are never overwritten; a draw folder without meta.json is incomplete and must be deleted before that draw is
generated again.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.geotech.draws import generation_cli  # noqa: E402


def main(argv=None):
    generation_cli('site_amplification', argv, __doc__, Path(__file__).resolve().parent / 'site_amplification',
                   workers_option=False)


if __name__ == '__main__':
    main()
