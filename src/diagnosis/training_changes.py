"""The seven training changes of Section IV-A: TF-QuanONet in its selected infiltration configuration
(configs/infiltration/tf_quanonet.json) on the tuning draw (infiltration draw 0), with one change at a time, then the
first three combined. Every change trains with the same four seed pairs as the unchanged control, and all 32 members
train together as one ensemble; the error is the float64 validation error of the restored checkpoint.

Usage, from the repository root (after python data/infiltration_generation.py --draws 0):

    python -m src.diagnosis.training_changes [--device cuda]       # train the 32 members (runs/diagnosis/...)
    python -m src.diagnosis.training_changes --summary              # ratios of every change to the control

The changes:
- centred_observable: the observable range keeps its width but is centred on 0, the mean of the standardised
  training targets (instead of the middle of their range);
- wider_observable: observable range factor 4.0 instead of the selected 2.5;
- loguniform_trunk_frequencies: the trunk encoding frequencies start log-uniform on [0.3, 3.0];
- smaller_ansatz: the initial ansatz angles are scaled by 0.25;
- lower_final_learning_rate: the cosine schedule ends at 1e-4 of the peak learning rate instead of 1e-2;
- lower_learning_rate: the learning rate of every parameter group is multiplied by 0.3;
- combined: centred_observable, wider_observable and loguniform_trunk_frequencies together.
The summary gives, for every change, the per-pair log ratios of its validation error to the control's and their
geometric mean (the paper: no change lowers the error by more than 2 %).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import experiment as EX  # noqa: E402
from src import seeds as SD  # noqa: E402

TASK, MODEL, DRAW = 'infiltration', 'tf_quanonet', 0
PAIRS = 4
CENTRED = {'observable_centre': 'mean'}
WIDER = {'ham_width': 4.0}
LOGUNIFORM = {'trunk_tf_w_loguniform': [0.3, 3.0]}
CHANGES = (
    ('control', {}),
    ('centred_observable', {'hyperparameters': CENTRED}),
    ('wider_observable', {'hyperparameters': WIDER}),
    ('loguniform_trunk_frequencies', {'hyperparameters': LOGUNIFORM}),
    ('smaller_ansatz', {'hyperparameters': {'ansatz_scale': 0.25}}),
    ('lower_final_learning_rate', {'final_factor': 1e-4}),
    ('lower_learning_rate', {'group_multiplier': 0.3}),
    ('combined', {'hyperparameters': dict(CENTRED, **WIDER, **LOGUNIFORM)}),
)
OUT = EX.RUNS / 'diagnosis' / 'training_changes'


def members(pairs=PAIRS, config_path=None):
    """One dict per member (change-major, then pair): name, change, pair, hyperparameters, seeds, final factor and
    group learning-rate multipliers."""
    cfg = EX.read_json(config_path or EX.config_file(TASK, MODEL))
    base, point = dict(cfg['hyperparameters']), cfg['tuning']['selected_point']
    final = EX.train_config().final_factor
    out = []
    for change, spec in CHANGES:
        for p in range(pairs):
            mult = spec.get('group_multiplier')
            out.append({'name': f'{change}_pair{p}', 'change': change, 'pair': p,
                        'hyperparameters': dict(base, **spec.get('hyperparameters', {})),
                        'seeds': SD.training_change_seeds(p, point),
                        'final_factor': float(spec.get('final_factor', final)),
                        'group_mults': {} if mult is None else {g: float(mult) for g in EX.QNO_GROUPS}})
    return out


def run(out_dir=OUT, pairs=PAIRS, config=None, device='cpu', data_root=None, bundles=None, config_path=None,
        log=print):
    """Train every change with `pairs` seed pairs (one ensemble) and write the members to out_dir; returns the
    records in the order of members()."""
    ms = members(pairs, config_path)
    bundles = bundles if bundles is not None else EX.load_bundles(TASK, [DRAW], data_root)
    return EX.train_members(TASK, MODEL, [(DRAW, None)] * len(ms), [m['hyperparameters'] for m in ms], bundles,
                            out_dir, seeds=[m['seeds'] for m in ms], config=config, device=device,
                            final_factors=[m['final_factor'] for m in ms], group_mults=[m['group_mults'] for m in ms],
                            names=[m['name'] for m in ms],
                            extra=[{'name': m['name'], 'change': m['change'], 'pair': m['pair']} for m in ms], log=log)


def summary(records):
    """{change: {'log_ratios', 'mean_log_ratio', 'se', 'ratio'}} of every change against the control, paired by
    seed pair (validation errors of the restored checkpoints)."""
    ctrl = {r['pair']: r['val_err'] for r in records if r['change'] == 'control'}
    out = {}
    for change, _ in CHANGES[1:]:
        rows = sorted((r for r in records if r['change'] == change), key=lambda r: r['pair'])
        if not rows:
            continue
        lr = np.log(np.array([r['val_err'] for r in rows]) / np.array([ctrl[r['pair']] for r in rows]))
        se = float(lr.std(ddof=1) / math.sqrt(lr.size)) if lr.size > 1 else float('nan')
        out[change] = {'log_ratios': lr.tolist(), 'mean_log_ratio': float(lr.mean()), 'se': se,
                       'ratio': float(np.exp(lr.mean()))}
    return out


def read_records(out_dir=OUT, pairs=PAIRS):
    return [EX.read_json(Path(out_dir) / f'{m["name"]}.json') for m in members(pairs)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--summary', action='store_true', help='print the ratios of trained members instead of training')
    EX.add_run_options(ap)
    a = ap.parse_args(argv)
    out = Path(a.runs) / 'diagnosis' / 'training_changes' if a.runs else OUT
    if a.summary:
        res = summary(read_records(out))
        print(f'{"change":30s} {"ratio":>7s} {"mean log ratio":>15s} {"SE":>7s}')
        for change, s in res.items():
            print(f'{change:30s} {s["ratio"]:7.3f} {s["mean_log_ratio"]:+15.3f} {s["se"]:7.3f}')
        best = min(res.values(), key=lambda s: s['ratio'])['ratio']
        print(f'largest reduction of the validation error: {100 * (1 - best):.1f} %')
        return
    EX.set_threads(a.threads)
    run(out, config=EX.train_config(a.steps, a.batch, a.eval_every), device=a.device, data_root=a.data,
        config_path=a.config)


if __name__ == '__main__':
    main()
