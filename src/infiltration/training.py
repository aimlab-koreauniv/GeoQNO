"""Train members of one model on infiltration draws, two initializations per draw (configs/paper.json).

Usage, from the repository root:

    python -m src.infiltration.training --model geoqno --draws 35-54 [--device cuda]

Runs of the paper: deeponet, tf_quanonet and geoqno on draws 0-14 (draw 0 is the tuning draw) and 35-54, c_don and
c_iso on 35-54, and the diagnosis models (classical_branch_classical_trunk, classical_branch_circuit_trunk,
circuit_branch_classical_trunk, fixed_frequencies, random_observable) on 0-14. Appendix D adds c_iso with
--trunk-blocks 8 and geoqno with --trunk-blocks 14 on 35-54, whose runs go to c_iso_trunk8 and geoqno_trunk14. Each
member writes runs/infiltration/<model>/draw<d>_init<i>.npz (weights) and .json (run record with the validation error of
the restored checkpoint). --config trains another configuration, e.g. runs/.../tuning/selected.json.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import training_main  # noqa: E402

if __name__ == '__main__':
    training_main('infiltration')
