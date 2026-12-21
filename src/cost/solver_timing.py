"""Solver times of Section VII, per function on one CPU thread (one BLAS thread through threadpoolctl).

infiltration: the Richards solver with the data generator's arguments (src.geotech.richards.run_many on the loam
column of src.geotech.tasks, one process) on stored columns: the saturated conductivity at the 200 solver cells, the
array aux_ks_cells of an infiltration split. Every column is solved once and timed around its solve (no warm-up), and
the pressure heads at the 100 output depths are compared with the stored outputs s. The paper times functions 1,000
to 1,099 of the training split of infiltration draw 35: median 146 ms.

site_amplification: the closed-form site response (src.geotech.site_response.site_amplification at the 64
frequencies) of one stored V_s profile per call; 100 untimed warm-up calls and then 1,000 timed calls cycle over the
profiles (the warm-up calls advance the cycle too). The outputs of all profiles are compared with the stored s. The
paper times the first 100 validation functions of site amplification draw 30: median 0.44 ms.

Run on an otherwise idle machine. Usage, from the repository root:

    python -m src.cost.solver_timing --task infiltration
    python -m src.cost.solver_timing --task site_amplification [--draw 30 --split val --functions 0-99]

Defaults are the paper's draws, splits and functions (DEFAULTS). The result goes to runs/cost/<task>_solver_timing.json
(or --out); an existing file is never overwritten.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import experiment as EX  # noqa: E402
from src.cost import timer as TM  # noqa: E402
from src.geotech import draws as DR  # noqa: E402
from src.geotech.richards import LOAM, run_many  # noqa: E402
from src.geotech.site_response import site_amplification  # noqa: E402
from src.geotech.tasks import COLUMN_CM, F64, INFILTRATION, OUTPUT_CELLS, SITE_THICKNESS  # noqa: E402

DEFAULTS = {'infiltration': {'draw': 35, 'split': 'train', 'functions': (1000, 1099)},
            'site_amplification': {'draw': 30, 'split': 'val', 'functions': (0, 99)}}


def solve_infiltration(ks_cells):
    """(heads (n, 100) at the output depths, converged (n,), wall seconds of each solve (n,)) of the columns with
    saturated conductivities ks_cells (n, 200) at the solver cells, solved one after the other in this process."""
    ks = np.atleast_2d(np.asarray(ks_cells, dtype=np.float64))
    s = INFILTRATION
    res, secs = run_many(ks, LOAM, n_workers=1, L=COLUMN_CM, t_end=s.T, h_init=s.h_init, q_top=s.q, bottom='free',
                         out_times=[s.T])
    heads = np.full((ks.shape[0], OUTPUT_CELLS), np.nan)
    ok = np.zeros(ks.shape[0], dtype=bool)
    for j, r in enumerate(res):
        if r['converged']:
            ok[j] = True
            heads[j] = np.asarray(r['h'][0], dtype=np.float64).reshape(OUTPUT_CELLS, -1).mean(axis=-1)
    return heads, ok, np.asarray(secs, dtype=np.float64)


def infiltration_timing(ks_cells, s=None):
    """Timing summary (ms) of one solve per column on one BLAS thread, the number of converged solves and, given
    the stored outputs s, their largest absolute difference from the solved heads (cm)."""
    with threadpool_limits(1):
        heads, ok, secs = solve_infiltration(ks_cells)
    out = dict(TM.summary_ms(secs * 1e9), converged=int(ok.sum()))
    if s is not None:
        out['max_abs_vs_stored'] = float(np.nanmax(np.abs(heads - np.asarray(s, dtype=np.float64))))
    return out


def site_amplification_solve(lnvs):
    """Amplification (n, 64) of the profiles with ln V_s (n, 30) of the layers."""
    return site_amplification(np.exp(np.asarray(lnvs, dtype=np.float64)), F64, thickness=SITE_THICKNESS)


def site_amplification_timing(lnvs, s=None, warmup=TM.WARMUP, repeats=TM.REPEATS):
    """Timing summary (ms) of one profile per call, cycling over the profiles lnvs (n, 30), on one BLAS thread; given
    the stored outputs s, the largest absolute difference of the solved amplification from them."""
    lnvs = np.atleast_2d(np.asarray(lnvs, dtype=np.float64))
    n = lnvs.shape[0]
    extra = {}
    if s is not None:
        extra['max_abs_vs_stored'] = float(np.abs(site_amplification_solve(lnvs) - np.asarray(s, dtype=np.float64))
                                           .max())
    k = {'i': 0}

    def one():
        i = k['i'] % n
        site_amplification_solve(lnvs[i:i + 1])
        k['i'] += 1
    with threadpool_limits(1):
        out = TM.time_calls(one, warmup, repeats)
    return dict(out, functions=n, **extra)


def parse_range(text):
    """'a-b' -> (a, b), inclusive."""
    try:
        lo, hi = (int(v) for v in str(text).split('-'))
    except ValueError:
        raise argparse.ArgumentTypeError(f'{text!r}: use first-last, e.g. 0-99') from None
    if lo < 0 or hi < lo:
        raise argparse.ArgumentTypeError(f'{text!r}: use first-last with 0 <= first <= last')
    return lo, hi


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--task', required=True, choices=EX.TASKS)
    ap.add_argument('--draw', type=int, default=None, help='default: the paper draw of the task (DEFAULTS)')
    ap.add_argument('--split', default=None, help='default: train (infiltration) or val (site amplification)')
    ap.add_argument('--functions', type=parse_range, default=None, help='first-last of the split, inclusive')
    ap.add_argument('--data', default=None, help='folder holding draw<d>/ (default data/<task>)')
    ap.add_argument('--warmup', type=int, default=TM.WARMUP, help='site amplification only')
    ap.add_argument('--repeats', type=int, default=TM.REPEATS, help='site amplification only')
    ap.add_argument('--out', default=None, help='default runs/cost/<task>_solver_timing.json')
    a = ap.parse_args(argv)
    d = DEFAULTS[a.task]
    draw = d['draw'] if a.draw is None else a.draw
    split = d['split'] if a.split is None else a.split
    lo, hi = d['functions'] if a.functions is None else a.functions
    out = Path(a.out) if a.out else EX.RUNS / 'cost' / f'{a.task}_solver_timing.json'
    if out.exists():
        raise FileExistsError(f'{out} exists; results are never overwritten')
    arrays = DR.read_draw_split(EX.draw_dir(a.task, draw, a.data), split)
    if hi >= arrays['s'].shape[0]:
        raise ValueError(f'{a.task} draw {draw} {split}: {arrays["s"].shape[0]} functions, asked for {lo}-{hi}')
    s = arrays['s'][lo:hi + 1]
    if a.task == 'infiltration':
        timing = infiltration_timing(arrays['aux_ks_cells'][lo:hi + 1], s)
        protocol = {'calls': 'one solve per column, no warm-up', 'threads': 1}
    else:
        timing = site_amplification_timing(arrays['u'][lo:hi + 1], s, a.warmup, a.repeats)
        protocol = {'calls': 'one profile per call, cycling over the functions', 'warmup': a.warmup,
                    'repeats': a.repeats, 'threads': 1}
    EX.write_json(out, {'task': a.task, 'draw': draw, 'split': split, 'functions': [lo, hi], 'timing': timing,
                        'protocol': protocol, 'environment': TM.environment('scipy')})
    print(f'{a.task} solver: median {timing["median_ms"]:.4g} ms per function ({timing["n"]} timed) -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
