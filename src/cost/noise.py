"""Gate and readout noise for the TF-QuanONet queries (Section VII), in density-matrix simulation (Qiskit Aer).

Every query is transpiled as in src.cost.quantum_resources (seeds 0-9, optimization level 3, FakeKingston); the
transpilation kept is the first in the order fewest CZ, then depth, then seed whose noiseless probabilities equal the
model's within 1e-8 (best_exact), reduced to its active qubits. Noise model: a depolarizing error with probability p2
after every CZ and p2 / 10 after every SX and X (RZ is virtual and error-free), and a symmetric readout flip r per qubit
(readout matrix C, the Kronecker product of [[1 - r, r], [r, 1 - r]]). Three estimates of a query's output:
- raw: the noisy probabilities after readout, q, give E = q @ h;
- ro: readout-error inversion, E = q @ g with g = C^-T h (exact for this readout model);
- ro_zne: zero-noise extrapolation of the readout-corrected values measured with every CZ repeated lam = 1, 3, 5 times
  (fold_cz), an exponential fit with the known limit mean(h) of a fully depolarized register (a linear one from lam =
  1, 3 when the values cross that limit).
For each estimate: its pooled relative L2 error e over the queries, delta = e / e0 - 1 against the noiseless error e0,
and the shots per query (per scale factor) that add at most c e0 (shots_needed_under_noise). The paper: TF-QuanONet of
infiltration draw 0 (init 0), validation functions 0-9 at all 100 query points, p2 = 1e-3, 3e-3, 1e-2, r = 1e-2; at
p2 = 1e-3 the corrected error is still about six times the noiseless one.

Usage, from the repository root (Qiskit and Qiskit Aer needed):

    python -m src.cost.noise --task infiltration --model tf_quanonet --draw 0 [--functions 0-9 --parallel 16]

The summary goes to runs/cost/<task>_<model>_draw<d>_init<i>_noise.json and the per-query values to the .npz of the
same name (or --out); existing files are never overwritten.
"""
import argparse
import math
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import experiment as EX  # noqa: E402
from src import training as TR  # noqa: E402
from src.circuits import N_QUBITS  # noqa: E402
from src.cost import quantum_resources as QR  # noqa: E402
from src.cost import timer as TM  # noqa: E402
from src.geotech.draws import read_draw_split  # noqa: E402

P2_LEVELS = (1e-3, 3e-3, 1e-2)            # two-qubit depolarizing probabilities (p1 = p2 / 10)
READOUT_R = 1e-2
ZNE_LAMS = (1, 3, 5)
NOISELESS_TOL = 1e-8
FUNCTIONS = (0, 9)                        # validation functions of the paper's study (inclusive)
PARALLEL, BATCH = 16, 200                 # Aer threads and experiments; circuits per simulator call


def noise_model(p2, p1):
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    nm = NoiseModel()
    if p1 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ['sx', 'x'])
    if p2 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cz'])
    return nm


def dm_probs(circuits, data_lists, p2, p1, parallel=1):
    """Density-matrix probabilities of the data qubits (in the given order) of every circuit."""
    from qiskit_aer import AerSimulator
    nm = noise_model(p2, p1) if (p2 > 0 or p1 > 0) else None
    sim = AerSimulator(method='density_matrix', noise_model=nm, max_parallel_experiments=int(parallel),
                       max_parallel_threads=int(parallel))
    circs = []
    for c, d in zip(circuits, data_lists):
        cc = c.copy()
        cc.save_probabilities(qubits=list(d))
        circs.append(cc)
    res = sim.run(circs, shots=1).result()
    return [np.asarray(res.data(i)['probabilities'], dtype=np.float64) for i in range(len(circs))]


def batched_dm_probs(circuits, data_lists, p2, p1, parallel=1, batch=BATCH):
    out = []
    for i in range(0, len(circuits), batch):
        out += dm_probs(circuits[i:i + batch], data_lists[i:i + batch], p2, p1, parallel)
    return np.asarray(out)


def readout_matrix(r, n=N_QUBITS):
    c1 = np.array([[1.0 - r, r], [r, 1.0 - r]])
    C = np.array([[1.0]])
    for _ in range(n):
        C = np.kron(c1, C)
    return C


def apply_readout(p, r, n=N_QUBITS):
    return np.asarray(p, dtype=np.float64) @ readout_matrix(r, n).T


def ro_values(h, r, n=N_QUBITS):
    """g = C^-T h, so that (C p) @ g = p @ h."""
    return np.linalg.solve(readout_matrix(r, n).T, np.asarray(h, dtype=np.float64))


def zne(E, lams, c):
    """Extrapolation of the rows of E (values at the scale factors lams) to zero noise with the known limit c: the fit
    of log|E - c| on lams, linear in lams (least squares), gives c + sign exp(intercept); rows whose E - c changes sign
    or is 0 fall back to the line through lams[0] and lams[1]. -> (values, their gradients in E, fallback flags)."""
    E, lams = np.atleast_2d(np.asarray(E, dtype=np.float64)), np.asarray(lams, dtype=np.float64)
    d = E - c
    sgn = np.sign(d)
    ok = np.all(sgn == sgn[:, :1], axis=1) & np.all(d != 0, axis=1)
    lbar = lams.mean()
    w = 1.0 / lams.size - lbar * (lams - lbar) / np.sum((lams - lbar) ** 2)
    out = np.empty(E.shape[0])
    grad = np.zeros_like(E)
    if ok.any():
        alpha = np.log(np.abs(d[ok])) @ w
        out[ok] = c + sgn[ok, 0] * np.exp(alpha)
        grad[ok] = np.exp(alpha)[:, None] * w[None, :] / np.abs(d[ok])
    fb = ~ok
    if fb.any():
        l0, l1 = lams[0], lams[1]
        out[fb] = (l1 * E[fb, 0] - l0 * E[fb, 1]) / (l1 - l0)
        grad[fb, 0], grad[fb, 1] = l1 / (l1 - l0), -l0 / (l1 - l0)
    return out, grad, fb


def shots_needed_under_noise(V, s_norm2, e_opt, e0, c):
    """Shots per query (per circuit) that raise an estimate's error e_opt by at most c e0; V = sigma^2 times the summed
    single-shot variance of the estimate."""
    return int(math.ceil(V / (s_norm2 * ((e_opt + c * e0) ** 2 - e_opt ** 2))))


def noise_study(model, x, y, s, stats, queries, *, p2_levels=P2_LEVELS, r=READOUT_R, lams=ZNE_LAMS, seeds=QR.SEEDS,
                levels=QR.LEVELS, be=None, parallel=1, batch=BATCH, log=None):
    """(summary, arrays) of the noise study of the queries (function, point) of a one-member circuit model with inputs
    x (n_fn, m), y (n_q, d), targets s (n_fn, n_q) in physical units and target statistics stats (sigma, mu)."""
    be = QR.backend() if be is None else be
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n_fn, n_q = x.shape[0], y.shape[0]
    ans, enc = QR.query_angles(model, np.repeat(x, n_q, axis=0), np.tile(y, (n_fn, 1)))
    enc = enc[0].reshape(n_fn, n_q, -1)
    p = QR.grid_probabilities(model, x, y)[0]
    h, bias = QR.observable(model)
    sigma, mu = float(stats['sigma']), float(stats['mu'])
    s_q = np.array([s[f, q] for f, q in queries], dtype=np.float64)
    p_ref = np.array([p[f, q] for f, q in queries])
    e0 = TR.pooled_rel_l2((p_ref @ h + bias) * sigma + mu, s_q)
    s_norm2 = float(np.sum(s_q ** 2))
    reds, durs, datas, counts = {lam: [] for lam in lams}, {lam: [] for lam in lams}, [], []
    for (f, q), pr in zip(queries, p_ref):
        trs = QR.transpile_seeds(QR.query_circuit(ans[0], enc[f, q]), be, seeds)
        t0, red, dpos, tdiff, skipped = QR.best_exact(trs, N_QUBITS, pr, QR.TRANSPILED_TOL)
        datas.append(dpos)
        counts.append({'cz': t0['cz'], 'n1q': t0['sx'] + t0['x'], 'n_active': len(t0['active']),
                       'seed': t0['seed'], 'skipped_inexact': skipped, 'transpiled_max_diff': tdiff})
        for lam in lams:
            reds[lam].append(red if lam == 1 else QR.fold_cz(red, lam))
            durs[lam].append(t0['duration_s'] if lam == 1 else
                             float(QR.fold_cz(t0['circuit'], lam).estimate_duration(be.target, unit='s')))
    if log:
        log(f'{len(queries)} queries transpiled; median CZ {statistics.median(c["cz"] for c in counts)}')
    pn = batched_dm_probs(reds[1], datas, 0.0, 0.0, parallel, batch)
    nd = float(np.abs(pn - p_ref).max())
    if not nd <= NOISELESS_TOL:
        raise RuntimeError(f'noiseless density-matrix probabilities differ from the model by {nd}')
    g, hbar = ro_values(h, r), float(h.mean())
    options = []
    arrays = {'functions': np.array([f for f, _ in queries]), 'points': np.array([q for _, q in queries]), 's': s_q,
              'p_ref': p_ref}
    for p2 in p2_levels:
        probs = {lam: batched_dm_probs(reds[lam], datas, p2, p2 / 10, parallel, batch) for lam in lams}
        qd = {lam: apply_readout(probs[lam], r) for lam in lams}
        E_raw = qd[1] @ h
        var_raw = np.maximum(qd[1] @ (h * h) - E_raw ** 2, 0.0)
        E_ro = qd[1] @ g
        var_ro = np.maximum(qd[1] @ (g * g) - E_ro ** 2, 0.0)
        Ez = np.stack([qd[lam] @ g for lam in lams], axis=1)
        varz = np.stack([np.maximum(qd[lam] @ (g * g) - (qd[lam] @ g) ** 2, 0.0) for lam in lams], axis=1)
        E0z, grad, fb = zne(Ez, lams, hbar)
        var_zne = (grad ** 2 * varz).sum(axis=1)
        for name, E, var in (('raw', E_raw, var_raw), ('ro', E_ro, var_ro), ('ro_zne', E0z, var_zne)):
            eo = TR.pooled_rel_l2((E + bias) * sigma + mu, s_q)
            V = sigma ** 2 * float(var.sum())
            options.append({'p2': p2, 'p1': p2 / 10, 'option': name, 'e': eo, 'delta': eo / e0 - 1, 'V': V,
                            'shots': {f'{c:g}': shots_needed_under_noise(V, s_norm2, eo, e0, c) for c in levels},
                            'zne_fallbacks': int(fb.sum()) if name == 'ro_zne' else None})
            if log:
                log(f'p2 {p2} {name}: e {eo:.4g} (noiseless {e0:.4g}, ratio {eo / e0:.3f})')
        arrays.update({f'p2_{p2}_E_raw': E_raw, f'p2_{p2}_E_ro': E_ro, f'p2_{p2}_E_ro_lam': Ez,
                       f'p2_{p2}_E_zne': E0z, f'p2_{p2}_zne_fallback': fb})
    summary = {'n_queries': len(queries), 'e0': e0, 's_norm2': s_norm2, 'noiseless_max_diff': nd, 'readout_r': r,
               'zne_lams': list(lams), 'duration_s': {str(lam): statistics.median(durs[lam]) for lam in lams},
               'counts': {k: QR.summarize(c[k] for c in counts) for k in ('cz', 'n1q', 'n_active')},
               'seeds': list(seeds), 'selection': 'fewest CZ, then depth, then seed among exact transpilations',
               'n_queries_with_skipped_inexact': int(sum(c['skipped_inexact'] > 0 for c in counts)),
               'skipped_inexact_total': int(sum(c['skipped_inexact'] for c in counts)),
               'transpiled_max_diff': max(c['transpiled_max_diff'] for c in counts), 'options': options}
    return summary, arrays


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--task', required=True, choices=EX.TASKS)
    ap.add_argument('--model', default='tf_quanonet', choices=QR.QUANTUM_MODELS)
    ap.add_argument('--draw', type=int, required=True)
    ap.add_argument('--init', type=int, default=0)
    ap.add_argument('--functions', default=f'{FUNCTIONS[0]}-{FUNCTIONS[1]}',
                    help='first-last validation function, inclusive')
    ap.add_argument('--points', type=int, default=None, help='the first n query points of each function (default all)')
    ap.add_argument('--p2', type=QR._floats, default=list(P2_LEVELS))
    ap.add_argument('--r', type=float, default=READOUT_R)
    ap.add_argument('--seeds', type=QR._ints, default=list(QR.SEEDS))
    ap.add_argument('--parallel', type=int, default=PARALLEL)
    ap.add_argument('--batch', type=int, default=BATCH)
    ap.add_argument('--runs', default=None, help='folder holding <task>/<model>/ (default runs/)')
    ap.add_argument('--data', default=None, help='folder holding draw<d>/ (default data/<task>)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    lo, hi = (int(v) for v in a.functions.split('-'))
    name = EX.member_name(a.draw, a.init)
    out = Path(a.out) if a.out else EX.RUNS / 'cost' / f'{a.task}_{a.model}_{name}_noise.json'
    npz = out.with_suffix('.npz')
    for path in (out, npz):
        if path.exists():
            raise FileExistsError(f'{path} exists; results are never overwritten')
    model, prep, stats, _ = EX.load_member(EX.runs_dir(a.task, a.model, a.runs) / f'{name}.npz')
    va = read_draw_split(EX.draw_dir(a.task, a.draw, a.data), 'val')
    x, y = QR.model_inputs(prep, a.task, va['u'])
    pts = range(y.shape[0]) if a.points is None else range(min(a.points, y.shape[0]))
    queries = [(f, q) for f in range(lo, hi + 1) for q in pts]
    be = QR.backend()
    summary, arrays = noise_study(model, x, y, np.asarray(va['s'], dtype=np.float64), stats, queries, p2_levels=a.p2,
                                  r=a.r, seeds=a.seeds, be=be, parallel=a.parallel, batch=a.batch, log=print)
    npz.parent.mkdir(parents=True, exist_ok=True)
    with open(npz, 'xb') as fh:
        np.savez(fh, **arrays)
    EX.write_json(out, {'task': a.task, 'model': a.model, 'draw': a.draw, 'init': a.init, 'split': 'val',
                        'functions': [lo, hi], 'points': a.points, 'device': QR.device_times(be), 'study': summary,
                        'arrays': npz.name, 'tolerance_noiseless': NOISELESS_TOL,
                        'environment': TM.environment('qiskit', 'qiskit_aer', 'qiskit_ibm_runtime')})
    print(f'noise study of {len(queries)} queries -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
