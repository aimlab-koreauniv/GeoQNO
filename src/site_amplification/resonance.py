"""Errors of the fundamental resonance in the predicted transfer functions of one model (Section VI).

Usage, from the repository root, after training the model on the draws:

    python -m src.site_amplification.resonance --model geoqno --draws 30-49 [--split test]

The first local maximum of an amplification curve with a prominence of at least 0.3 marks the fundamental resonance.
The parabola through this maximum and its two neighbours, over the logarithm of the frequency, gives the resonance
frequency and the peak amplification. The reference and the prediction are treated alike. The two errors of a function
are |f_pred / f_ref - 1| and |A_pred / A_ref - 1|; a function whose reference has no such peak is left out, and a
prediction without one counts as an error of 1 in both.

Every member is first reloaded and its validation error recomputed, as in evaluation.py. Writes
runs/site_amplification/<model>/draw<d>_init<i>.<split>.resonance.json with the mean, median, 95th percentile and
maximum of both errors over the functions of the split. The paper scores deeponet, tf_quanonet and geoqno on the test
sets of draws 30-49; python -m src.tables --table resonance compares them.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

from src import experiment as EX  # noqa: E402
from src.geotech import draws as DR  # noqa: E402
from src.geotech.tasks import query_grid  # noqa: E402

TASK = 'site_amplification'
FREQUENCIES = query_grid(TASK)[0].ravel()                                  # 64 values in Hz, evenly spaced in log f
PROMINENCE = 0.3
QUANTITIES = ('frequency', 'amplification')


def first_peak(curves):
    """(frequency, amplification, found) of the fundamental resonance of every curve, rows of (n, 64); a curve
    without a peak gives NaN and found = False."""
    c = np.atleast_2d(np.asarray(curves, dtype=np.float64))
    if c.shape[1] != FREQUENCIES.size:
        raise ValueError(f'{c.shape}: rows of {FREQUENCIES.size} frequencies expected')
    x = np.log(FREQUENCIES)
    step = float(np.log(FREQUENCIES[-1] / FREQUENCIES[0]) / (FREQUENCIES.size - 1))
    freq, amp = np.full(c.shape[0], np.nan), np.full(c.shape[0], np.nan)
    for k, y in enumerate(c):
        peaks = find_peaks(y, prominence=PROMINENCE)[0]
        if peaks.size == 0:
            continue
        i = peaks[0]
        left, mid, right = y[i - 1], y[i], y[i + 1]
        curvature = left - 2.0 * mid + right
        t = 0.5 * (left - right) / curvature if curvature < 0.0 else 0.0                 # vertex, in grid steps
        freq[k], amp[k] = np.exp(x[i] + t * step), mid - 0.25 * (left - right) * t
    return freq, amp, np.isfinite(freq)


def peak_errors(pred, reference):
    """{'frequency', 'amplification': relative errors per function, 'n', 'n_without_reference_peak',
    'n_without_predicted_peak'} of predicted curves against reference curves, both (n, 64)."""
    pred = np.atleast_2d(np.asarray(pred, dtype=np.float64))
    reference = np.atleast_2d(np.asarray(reference, dtype=np.float64))
    if pred.shape != reference.shape:
        raise ValueError(f'prediction {pred.shape} and reference {reference.shape} differ')
    f_ref, a_ref, ok = first_peak(reference)
    f_pred, a_pred, found = first_peak(pred[ok])
    return {'frequency': np.where(found, np.abs(f_pred / f_ref[ok] - 1.0), 1.0),
            'amplification': np.where(found, np.abs(a_pred / a_ref[ok] - 1.0), 1.0),
            'n': int(ok.sum()), 'n_without_reference_peak': int((~ok).sum()),
            'n_without_predicted_peak': int((~found).sum())}


def summary(errors):
    """The numbers of one member: mean, median, 95th percentile and maximum of both errors, and the counts."""
    out = {q: {'mean': float(e.mean()), 'median': float(np.median(e)), 'p95': float(np.percentile(e, 95)),
               'max': float(e.max())} for q, e in ((q, errors[q]) for q in QUANTITIES)}
    out.update({k: v for k, v in errors.items() if k not in QUANTITIES})
    return out


def score_resonance(model, members, split, runs_dir, data_root=None, log=print):
    """Write the resonance errors of every trained member [(draw, init), ...] on `split` of its draw and return them."""
    runs_dir = Path(runs_dir)
    out, cache = {}, {}
    for d, i in members:
        name = EX.member_name(d, i)
        dst = runs_dir / f'{name}.{split}.resonance.json'
        if dst.exists():
            raise FileExistsError(f'{dst} exists')
        if EX.read_json(runs_dir / f'{name}.json')['failed']:
            raise RuntimeError(f'{name} is a failed run and predicts no curve')
        if d not in cache:
            cache[d] = DR.read_draw_split(EX.draw_dir(TASK, d, data_root), split)
        mdl, prep, stats, _ = EX.load_member(runs_dir / f'{name}.npz')
        res = summary(peak_errors(EX.predict_split(mdl, prep, stats, TASK, cache[d]), cache[d]['s']))
        EX.write_json(dst, dict({'task': TASK, 'model': model, 'draw': int(d), 'init': i, 'split': split}, **res))
        out[(d, i)] = res
        if log:
            log(f'{TASK} {model} {name} {split}: mean relative error of the resonance frequency '
                f'{res["frequency"]["mean"]:.4g}, of the peak amplification {res["amplification"]["mean"]:.4g}')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m src.site_amplification.resonance', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, choices=EX.MODELS)
    ap.add_argument('--draws', required=True, help='draw numbers and ranges, e.g. 30-49')
    ap.add_argument('--split', default='test', choices=EX.scored_splits(TASK), help='default %(default)s')
    ap.add_argument('--inits', default='0,1', help='initializations (default %(default)s)')
    ap.add_argument('--data', type=Path, help='folder of the draws (default: data/site_amplification)')
    ap.add_argument('--runs', type=Path, help='root of the runs (default: runs/)')
    ap.add_argument('--threads', type=int, help='CPU threads of torch')
    a = ap.parse_args(argv)
    EX.set_threads(a.threads)
    members = [(d, int(i)) for d in DR.parse_draws(a.draws) for i in a.inits.split(',')]
    runs = EX.runs_dir(TASK, a.model, a.runs)
    if a.split != 'val':
        EX.check_reload(TASK, a.model, members, runs, a.data)
    score_resonance(a.model, members, a.split, runs, a.data)


if __name__ == '__main__':
    main()
