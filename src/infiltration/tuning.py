"""Tune one model on the infiltration tuning draw (draw 0): the 32 settings of its scrambled Sobol design
(src/tuning.py), one member each, and the setting with the lowest validation error.

Usage, from the repository root:

    python -m src.infiltration.tuning --model geoqno [--device cuda]

Writes runs/infiltration/<model>/tuning/point<k>.{npz,json} and selected.json, in the format of
configs/infiltration/<model>.json. Tuned models: deeponet, tf_quanonet, geoqno, c_don, c_iso and the diagnosis models
classical_branch_classical_trunk, classical_branch_circuit_trunk, circuit_branch_classical_trunk and fixed_frequencies
(random_observable uses the TF-QuanONet configuration). c_don and c_iso use the encoder of
configs/infiltration/geoqno.json unless --encoder-config names another GeoQNO configuration.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import tuning_main  # noqa: E402

if __name__ == '__main__':
    tuning_main('infiltration')
