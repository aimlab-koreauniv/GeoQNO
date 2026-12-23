"""Train members of one model on site amplification draws, two initializations per draw (configs/paper.json).

Usage, from the repository root:

    python -m src.site_amplification.training --model geoqno --draws 30-49 [--device cuda]

Runs of the paper: deeponet, tf_quanonet and geoqno on draws 15-29 (draw 15 is the tuning draw) and 30-49, c_don and
c_iso on 30-49. Appendix D adds c_iso with --trunk-blocks 20 and geoqno with --trunk-blocks 24 on 30-49, whose runs go
to c_iso_trunk20 and geoqno_trunk24. Each member writes runs/site_amplification/<model>/draw<d>_init<i>.npz (weights)
and .json (run record with the validation error of the restored checkpoint). --config trains another configuration, e.g.
runs/.../tuning/selected.json.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import training_main  # noqa: E402

if __name__ == '__main__':
    training_main('site_amplification')
