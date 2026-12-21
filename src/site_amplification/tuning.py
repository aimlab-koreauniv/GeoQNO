"""Tune one model on the site amplification tuning draw (draw 15): the 32 settings of its scrambled Sobol design
(src/tuning.py), one member each, and the setting with the lowest validation error.

Usage, from the repository root:

    python -m src.site_amplification.tuning --model geoqno [--device cuda]

Writes runs/site_amplification/<model>/tuning/point<k>.{npz,json} and selected.json, in the format of
configs/site_amplification/<model>.json. Tuned models: deeponet, tf_quanonet, geoqno, c_don and c_iso. c_don and c_iso
use the encoder of configs/site_amplification/geoqno.json unless --encoder-config names another GeoQNO configuration.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import tuning_main  # noqa: E402

if __name__ == '__main__':
    tuning_main('site_amplification')
