"""Quantum resources of the circuit models (Section VII): gate counts, transpiled circuits, shots and device time.

One query of a circuit model is one five-qubit circuit (src/circuits.py). Per block: RX(encoding angle) on every
qubit, then two sublayers of RY(a_i) RZ(b_i) RY(c_i) on qubit i, each followed by a ring of CNOTs (control (i + 1)
mod 5, target i). A TF-QuanONet query runs its n_blocks = 60 blocks (trunk blocks first); a GeoQNO query runs its d_t
trunk blocks and then its d_b branch blocks (src/geoqno.py), one circuit of d_t + d_b blocks (40 for infiltration and
52 for site amplification in the published configurations). Qubit i is bit i of the basis index, as in Qiskit.

- gate_counts, circuit_size: the closed-form counts (60 blocks: 300 encoding rotations, 1,800 trainable rotations,
  600 CNOTs); query_angles and query_circuit give the Qiskit circuit of one query, symbolic_circuit the same structure
  with a Parameter for every angle.
- Transpilation (Qiskit needed): Qiskit's preset pass manager at optimization level 3 for FakeKingston
  (qiskit-ibm-runtime, a calibration snapshot of the 156-qubit IBM Heron r2 processor ibm_kingston), one run per seed
  0-9. The run kept is the first in the order fewest CZ gates, then smallest depth, then lowest seed whose noiseless
  probabilities on its active qubits equal the model's within 1e-8 (the optimization stage can leave a run slightly
  inexact). Its duration is Qiskit's estimate_duration with the backend's gate times. The paper transpiles 5 queries
  of each of two TF-QuanONet members (infiltration draw 0, inits 0 and 1; queries drawn with default_rng(QUERY_SEED +
  init) from the validation split): median 1,794 CZ, about 121 us.
- Shots: with S shots per query the measured observable value of a query has the single-shot variance v of its basis
  probabilities, and the pooled relative L2 error over a split is expected to be sqrt(e0^2 + sigma^2 sum(v) / (S
  |s|^2)) for the noiseless error e0, the target scale sigma and the targets s. shots_needed is the smallest S with an
  error at most (1 + c) e0 (c = 0.01 in the paper, 0.05 as a second level); shot_check samples S multinomial shots per
  query to confirm it. The paper takes the median over members on the validation split of each draw (TF-QuanONet:
  infiltration draws 0-2; GeoQNO: infiltration draws 35-54 and site amplification draws 30-49; inits 0 and 1).
- Device time, a conversion from the backend's calibration (not a measurement): one shot takes the circuit duration
  plus the measurement time plus the repetition delay (the default delay, and the shortest allowed one as a lower
  bound); one query takes S shots and one function n_q queries. GeoQNO circuits are not transpiled: their CZ count and
  duration are those of the transpiled TF-QuanONet circuit scaled by the number of blocks (scale_by_blocks).

Usage, from the repository root:

    python -m src.cost.quantum_resources circuits --task infiltration --model tf_quanonet --draw 0
    python -m src.cost.quantum_resources counts --circuits runs/cost/infiltration_tf_quanonet_draw0_circuits.json
    python -m src.cost.quantum_resources shots --task infiltration --model geoqno --draws 35-54 \\
        --circuits runs/cost/infiltration_tf_quanonet_draw0_circuits.json

circuits needs Qiskit; counts and shots do not. Results go to runs/cost/ (or --out); existing files are never
overwritten.
"""
import argparse
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import experiment as EX  # noqa: E402
from src import models as M  # noqa: E402
from src import preprocessing as PP  # noqa: E402
from src import training as TR  # noqa: E402
from src.circuits import DIM, N_QUBITS, SUBLAYERS, probabilities, start_state, sweep  # noqa: E402
from src.cost import timer as TM  # noqa: E402
from src.geoqno import GeoQNO  # noqa: E402
from src.geotech.draws import read_draw_split  # noqa: E402
from src.geotech.tasks import query_grid  # noqa: E402
from src.tf_quanonet import TFQuanONet  # noqa: E402

QUANTUM_MODELS = ('tf_quanonet', 'geoqno')
REFERENCE_BLOCKS = 60                     # the transpiled TF-QuanONet circuit
SEEDS = tuple(range(10))                  # transpiler seeds
OPTIMIZATION_LEVEL = 3
PER_MEMBER = 5                            # transpiled queries per member
QUERY_SEED = 1540                         # queries of member init i: default_rng(QUERY_SEED + i)
LEVELS = (0.01, 0.05)                     # added shot noise allowed, as a fraction c of the noiseless error
GATE_TOL = 1e-10                          # probabilities vs float64 predictions (relative)
LOGICAL_TOL, TRANSPILED_TOL = 1e-10, 1e-8
CHECK_TOL = 0.3                           # multinomial check: |e_S / e0 - 1 - c| <= 0.3 c
CHUNK_PAIRS = 40000
SUMMARY_KEYS = ('cz', 'n1q', 'sx', 'x', 'rz', 'depth', 'duration_s', 'n_active')
KEEP = ('seed', 'cz', 'sx', 'x', 'rz', 'depth', 'duration_s')


# ------------------------------------------------------------------------------------------------ closed form
def gate_counts(n_blocks):
    """Gates of the logical circuit of one query with n_blocks blocks."""
    n = int(n_blocks)
    return {'rx': N_QUBITS * n, 'ry': 2 * SUBLAYERS * N_QUBITS * n, 'rz': SUBLAYERS * N_QUBITS * n,
            'cx': SUBLAYERS * N_QUBITS * n}


def circuit_size(n_blocks):
    n = int(n_blocks)
    return {'qubits': N_QUBITS, 'blocks': n, 'encoding_rotations': N_QUBITS * n,
            'trainable_rotations': 3 * SUBLAYERS * N_QUBITS * n, 'cnots': SUBLAYERS * N_QUBITS * n}


def n_blocks(arch):
    """Blocks of one query from an architecture record (src.models.architecture or a member's meta)."""
    return int(arch['n_blocks']) if 'n_blocks' in arch else int(arch['d_t']) + int(arch['d_b'])


def model_blocks(model):
    if isinstance(model, TFQuanONet):
        return int(model.n_blocks)
    if isinstance(model, GeoQNO):
        return int(model.trunk.n_blocks) + int(model.branch.n_blocks)
    raise TypeError(f'{type(model).__name__} is not a circuit model')


def scale_by_blocks(value, blocks, reference=REFERENCE_BLOCKS):
    """value (a CZ count or a duration of a circuit with `reference` blocks) scaled to `blocks` blocks."""
    return value if int(blocks) == int(reference) else value * int(blocks) / int(reference)


# ------------------------------------------------------------------------------------------------ probabilities
def _expand(a, E):
    a = torch.as_tensor(np.ascontiguousarray(a, dtype=np.float64))
    return a.unsqueeze(0).expand(E, -1, -1)


def query_angles(model, x, y):
    """(ansatz angles (E, 30 n_blocks), encoding angles (E, B, 5 n_blocks)) in float64 of the queries (x_b, y_b):
    the angles in circuit order (TF-QuanONet: the model's own; GeoQNO: trunk blocks, then branch blocks)."""
    with torch.no_grad():
        if isinstance(model, TFQuanONet):
            ans = model.ansatz.detach()
            enc = model.encoder_angles(torch.as_tensor(np.asarray(x, dtype=np.float64)),
                                       torch.as_tensor(np.asarray(y, dtype=np.float64)))
        elif isinstance(model, GeoQNO):
            ans = torch.cat([model.trunk.ansatz.detach(), model.branch.ansatz.detach()], dim=1)
            enc = torch.cat([model.trunk.angles(_expand(y, model.E)),
                             model.branch.angles(model.enc(_expand(x, model.E)))], dim=-1)
        else:
            raise TypeError(f'{type(model).__name__} is not a circuit model')
    return ans.double().cpu().numpy().copy(), enc.double().cpu().numpy().copy()


def basis_probabilities(model, x, y, K=None):
    """(E, B, 32) probabilities of the basis states at the end of the circuit of every query (x_b, y_b) (rows of x and
    y). K: TF-QuanONet block matrices, if already built."""
    with torch.no_grad():
        if isinstance(model, TFQuanONet):
            K = model.block_matrices() if K is None else K
            enc = model.encoder_angles(torch.as_tensor(np.asarray(x, dtype=np.float64)),
                                       torch.as_tensor(np.asarray(y, dtype=np.float64)))
            psi = sweep(start_state(enc.shape[0], enc.shape[1], model.ansatz.dtype, enc.device), enc, K, model.zsign)
        elif isinstance(model, GeoQNO):
            ys, xs = _expand(y, model.E), _expand(x, model.E)
            psi = model.branch.apply_to(model.trunk.state_from_zero(ys), model.enc(xs))
        else:
            raise TypeError(f'{type(model).__name__} is not a circuit model')
        return probabilities(psi).double().cpu().numpy()


def grid_probabilities(model, x, y, chunk_pairs=CHUNK_PAIRS):
    """(E, n_fn, n_q, 32) basis probabilities of every function x (n_fn, m) at every query point y (n_q, d) (model
    inputs), computed in chunks of max(1, chunk_pairs // n_q) functions."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n_fn, n_q = x.shape[0], y.shape[0]
    E = int(model.E)
    out = np.empty((E, n_fn, n_q, DIM))
    step = max(1, int(chunk_pairs) // n_q)
    with torch.no_grad():
        K = model.block_matrices() if isinstance(model, TFQuanONet) else None
        for f0 in range(0, n_fn, step):
            f1 = min(n_fn, f0 + step)
            p = basis_probabilities(model, np.repeat(x[f0:f1], n_q, axis=0), np.tile(y, (f1 - f0, 1)), K)
            out[:, f0:f1] = p.reshape(E, f1 - f0, n_q, DIM)
    return out


def model_inputs(prep, task, u):
    """(branch inputs (n_fn, m), trunk inputs (n_q, d)) of the raw functions u on the task's query grid."""
    y01 = PP.trunk_coords(task, query_grid(task)[0])
    return prep.branch(np.asarray(u, dtype=np.float64)), prep.trunk(y01)


def query_probabilities(model, prep, task, u, chunk_pairs=CHUNK_PAIRS):
    """(E, n_fn, n_q, 32) basis probabilities of the raw input functions u on the task's query grid."""
    x, y = model_inputs(prep, task, u)
    return grid_probabilities(model, x, y, chunk_pairs)


def observable(model, k=0):
    """(diagonal of member k's observable (32,), its output constant c), float64."""
    return model.hdiag[k].detach().double().cpu().numpy().copy(), float(model.bias.detach()[k])


# ------------------------------------------------------------------------------------------------ shots
def shot_moments(p, h):
    """Per query: mean m = p @ h and single-shot variance v = p @ h^2 - m^2 (clipped at 0) of the measured value."""
    p, h = np.asarray(p, dtype=np.float64), np.asarray(h, dtype=np.float64)
    m = p @ h
    return m, np.maximum(p @ (h * h) - m * m, 0.0)


def error_with_shots(e0, sigma, v_sum, s_norm2, S):
    """Expected pooled relative L2 error with S shots per query."""
    return math.sqrt(e0 ** 2 + sigma ** 2 * v_sum / (S * s_norm2))


def shots_needed(sigma, v_sum, s_norm2, e0, c):
    """Smallest S with error_with_shots(S) <= (1 + c) e0."""
    return int(math.ceil(sigma ** 2 * v_sum / (s_norm2 * e0 ** 2 * ((1 + c) ** 2 - 1))))


def sampled_physical(p, h, bias, sigma, mu, S, rng):
    """Predictions in physical units from S multinomial shots per query (numpy Generator rng)."""
    p = np.asarray(p, dtype=np.float64)
    flat = np.clip(p.reshape(-1, p.shape[-1]), 0.0, None)
    flat = flat / flat.sum(-1, keepdims=True)
    counts = rng.multinomial(int(S), flat)
    m_hat = counts @ np.asarray(h, dtype=np.float64) / S
    return ((m_hat + bias) * sigma + mu).reshape(p.shape[:-1])


def shot_statistics(p, h, bias, sigma, mu, s, levels=LEVELS):
    """Noiseless error e0, summed and mean single-shot variance, |s|^2 and the shots needed for every level c."""
    s = np.asarray(s, dtype=np.float64)
    pred = (p @ h + bias) * sigma + mu
    e0 = float(TR.pooled_rel_l2(pred, s))
    _, v = shot_moments(p, h)
    v_sum, s2 = float(v.sum()), float(np.sum(s ** 2))
    return {'e0': e0, 'v_sum': v_sum, 'v_mean': float(v.mean()), 's_norm2': s2,
            'shots': {f'{c:g}': shots_needed(sigma, v_sum, s2, e0, c) for c in levels}}


def member_shots(model, prep, stats, task, u, s, levels=LEVELS):
    """(row, probabilities (n_fn, n_q, 32)) of a one-member float64 model on the functions u with outputs s. The
    probabilities must reproduce the model's float64 predictions within GATE_TOL (RuntimeError otherwise)."""
    p = query_probabilities(model, prep, task, u)[0]
    h, bias = observable(model)
    sigma, mu = float(stats['sigma']), float(stats['mu'])
    pred = (p @ h + bias) * sigma + mu
    ref = TR.predict_physical(model, prep, stats, u, PP.trunk_coords(task, query_grid(task)[0]))[0]
    gate = float(np.abs(pred - ref).max() / np.abs(ref).max())
    if not gate <= GATE_TOL:
        raise RuntimeError(f'probabilities do not reproduce the model predictions ({gate:.2e} > {GATE_TOL})')
    row = {'blocks': model_blocks(model), 'gate_max_rel': gate, 'n_functions': int(p.shape[0]),
           'n_q': int(p.shape[1]), **shot_statistics(p, h, bias, sigma, mu, s, levels)}
    return row, p


def shot_check(out, s, shots, e0, c, rng):
    """Pooled relative L2 error with `shots` sampled shots per query; passes when |e_S / e0 - 1 - c| <= CHECK_TOL c.
    out: {'p', 'h', 'bias', 'sigma', 'mu'}."""
    e = float(TR.pooled_rel_l2(sampled_physical(out['p'], out['h'], out['bias'], out['sigma'], out['mu'], shots, rng),
                               s))
    r = e / e0 - 1
    return {'c': c, 'shots': int(shots), 'e': e, 'e0': e0, 'r': r, 'pass': bool(abs(r - c) <= CHECK_TOL * c)}


# ------------------------------------------------------------------------------------------------ device time
def shot_time(t_circ, t_meas, t_rep):
    return float(t_circ) + float(t_meas) + float(t_rep)


def per_query(S, shot_times):
    """S shots of every circuit a query needs (one duration per circuit)."""
    return float(S) * float(sum(shot_times))


def per_function(S, shot_times, n_q):
    return int(n_q) * per_query(S, shot_times)


def device_time(S, t_circuit, device, n_q):
    """Seconds per query and per function (n_q queries) with S shots per query, for the default and the shortest
    repetition delay of the device record (device_times)."""
    reps = {'default': float(device['default_rep_delay_s']), 'min': float(device['rep_delay_range_s'][0])}
    out = {}
    for name, t_rep in reps.items():
        ts = [shot_time(t_circuit, device['measure_s'], t_rep)]
        out[name] = {'t_repetition_s': t_rep, 'per_query_s': per_query(S, ts),
                     'per_function_s': per_function(S, ts, n_q)}
    return out


# ------------------------------------------------------------------------------------------------ Qiskit
def backend():
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    return FakeKingston()


def device_times(be):
    """Name, calibration date, size, gate set, median CZ / SX / measurement times, repetition delays and dt of the
    backend (seconds)."""
    t = be.target
    meas = sorted(p.duration for p in t['measure'].values() if p is not None and p.duration is not None)
    cz = sorted(p.duration for p in t['cz'].values() if p is not None and p.duration is not None)
    sx = sorted(p.duration for p in t['sx'].values() if p is not None and p.duration is not None)
    return {'name': be.name, 'snapshot': str(be.properties().last_update_date), 'num_qubits': be.num_qubits,
            'operations': sorted(t.operation_names), 'cz_s_median': cz[len(cz) // 2], 'sx_s_median': sx[len(sx) // 2],
            'measure_s': meas[len(meas) // 2], 'default_rep_delay_s': float(be.default_rep_delay),
            'rep_delay_range_s': [float(x) for x in be.rep_delay_range], 'dt_s': float(be.configuration().dt)}


def _circuit(n_blocks, enc, ang):
    from qiskit import QuantumCircuit
    n = N_QUBITS
    qc = QuantumCircuit(n)
    for j in range(int(n_blocks)):
        for i in range(n):
            qc.rx(enc[j * n + i], i)
        for t in range(SUBLAYERS):
            s = j * SUBLAYERS + t
            for i in range(n):
                qc.ry(ang(s, 0, i), i)
                qc.rz(ang(s, 1, i), i)
                qc.ry(ang(s, 2, i), i)
            for i in range(n):
                qc.cx((i + 1) % n, i)
    return qc


def query_circuit(ansatz, enc):
    """The Qiskit circuit of one query from its ansatz angles (30 n_blocks,) and encoding angles (5 n_blocks,)."""
    enc = [float(v) for v in np.asarray(enc, dtype=np.float64)]
    w = np.asarray(ansatz, dtype=np.float64).reshape(-1, 3, N_QUBITS)
    nb = len(enc) // N_QUBITS
    if len(enc) != N_QUBITS * nb or w.shape[0] != SUBLAYERS * nb:
        raise ValueError(f'{len(enc)} encoding and {w.size} ansatz angles do not make whole blocks')
    return _circuit(nb, enc, lambda s, k, i: float(w[s, k, i]))


def symbolic_circuit(n_blocks):
    """The circuit structure of n_blocks blocks with Parameters e[...] (encoding) and a[...] (ansatz) as angles."""
    from qiskit.circuit import ParameterVector
    n = N_QUBITS
    enc = ParameterVector('e', n * int(n_blocks))
    pa = ParameterVector('a', 3 * n * SUBLAYERS * int(n_blocks))
    return _circuit(n_blocks, enc, lambda s, k, i: pa[(s * 3 + k) * n + i])


def active_qubits(tc):
    return sorted({tc.find_bit(q).index for inst in tc.data for q in inst.qubits
                   if inst.operation.name not in ('barrier', 'delay')})


def transpile_seeds(qc, be, seeds=SEEDS):
    """One transpilation per seed (preset pass manager, optimization level 3) -> rows with the circuit, its CZ, SX, X
    and RZ counts, depth, estimated duration (s) and active physical qubits."""
    from qiskit.transpiler import generate_preset_pass_manager
    rows = []
    for s in seeds:
        pm = generate_preset_pass_manager(optimization_level=OPTIMIZATION_LEVEL, backend=be, seed_transpiler=int(s))
        tc = pm.run(qc)
        ops = tc.count_ops()
        rows.append({'seed': int(s), 'circuit': tc, 'cz': int(ops.get('cz', 0)), 'sx': int(ops.get('sx', 0)),
                     'x': int(ops.get('x', 0)), 'rz': int(ops.get('rz', 0)), 'depth': int(tc.depth()),
                     'duration_s': float(tc.estimate_duration(be.target, unit='s')), 'active': active_qubits(tc)})
    return rows


def _order(r):
    return r['cz'], r['depth'], r['seed']


def best(rows):
    """The transpilation with the fewest CZ gates, then the smallest depth, then the lowest seed."""
    return min(rows, key=_order)


def reduce_active(tc, n_logical=N_QUBITS):
    """(the transpiled circuit on its active physical qubits only, renumbered in sorted order; the active qubits; the
    positions of logical qubits 0..n-1 at the end of the circuit in the reduced register)."""
    from qiskit import QuantumCircuit
    active = active_qubits(tc)
    pos = {p: i for i, p in enumerate(active)}
    red = QuantumCircuit(len(active))
    for inst in tc.data:
        if inst.operation.name in ('barrier', 'delay'):
            continue
        red.append(inst.operation, [red.qubits[pos[tc.find_bit(q).index]] for q in inst.qubits])
    final = tc.layout.final_index_layout() if tc.layout is not None else list(range(n_logical))
    return red, active, [pos[final[i]] for i in range(n_logical)]


def reduced_probs(red, data):
    """Noiseless probabilities of the data qubits (logical order) of a reduced circuit."""
    from qiskit.quantum_info import Statevector
    return np.asarray(Statevector(red).probabilities(qargs=list(data)), dtype=np.float64)


def best_exact(rows, n_logical, ref, tol):
    """The first transpilation in best() order whose noiseless probabilities equal ref within tol (the optimization
    stage can leave a seed inexact) -> (row, reduced circuit, data positions, max difference, number of inexact rows
    skipped); RuntimeError when none is exact."""
    skipped, diffs = 0, []
    for r in sorted(rows, key=_order):
        red, active, dpos = reduce_active(r['circuit'], n_logical)
        diff = float(np.abs(reduced_probs(red, dpos) - np.asarray(ref, dtype=np.float64)).max())
        if diff <= tol:
            return r, red, dpos, diff, skipped
        skipped += 1
        diffs.append(diff)
    raise RuntimeError(f'none of {len(rows)} transpilations is exact within {tol} (diffs {diffs})')


def fold_cz(circ, lam):
    """Every CZ repeated lam times (odd lam: the same unitary, lam times the two-qubit noise)."""
    from qiskit import QuantumCircuit
    out = QuantumCircuit(*circ.qregs, *circ.cregs)
    for inst in circ.data:
        for _ in range(int(lam) if inst.operation.name == 'cz' else 1):
            out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def choose_queries(n_fn, n_q, k, init, seed=QUERY_SEED):
    """k distinct (function, point) queries of member init."""
    picks = np.random.default_rng(seed + int(init)).choice(n_fn * n_q, k, replace=False)
    return [divmod(int(i), int(n_q)) for i in picks]


def summarize(values):
    v = [float(x) for x in values]
    return {'median': statistics.median(v), 'min': min(v), 'max': max(v), 'n': len(v)}


def circuit_summary(rows):
    return {k: summarize(r[k] for r in rows) for k in SUMMARY_KEYS}


def transpile_queries(model, x, y, queries, seeds, be):
    """Rows of the queries (function, point) of a one-member model with inputs x (n_fn, m) and y (n_q, d): logical
    gate counts, the noiseless check of the logical circuit (LOGICAL_TOL, RuntimeError beyond it), every seed's counts
    and those of the transpilation kept: the first in best() order whose probabilities on its active qubits equal the
    model's within TRANSPILED_TOL (best_exact; skipped_inexact counts the ones passed over)."""
    from qiskit.quantum_info import Statevector
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n_fn, n_q = x.shape[0], y.shape[0]
    ans, enc = query_angles(model, np.repeat(x, n_q, axis=0), np.tile(y, (n_fn, 1)))
    enc = enc[0].reshape(n_fn, n_q, -1)
    p = grid_probabilities(model, x, y)[0]
    rows = []
    for f, q in queries:
        qc = query_circuit(ans[0], enc[f, q])
        ldiff = float(np.abs(Statevector(qc).probabilities() - p[f, q]).max())
        if not ldiff <= LOGICAL_TOL:
            raise RuntimeError(f'query ({f}, {q}): the logical circuit differs from the model by {ldiff}')
        trs = transpile_seeds(qc, be, seeds)
        bst, red, dpos, tdiff, skipped = best_exact(trs, N_QUBITS, p[f, q], TRANSPILED_TOL)
        rows.append({'function': f, 'point': q, 'logical_counts': dict(qc.count_ops()), 'logical_max_diff': ldiff,
                     'seeds': [{**{k: t[k] for k in KEEP}, 'n_active': len(t['active'])} for t in trs],
                     **{k: bst[k] for k in KEEP}, 'n1q': bst['sx'] + bst['x'], 'active': bst['active'],
                     'n_active': len(bst['active']), 'data_positions': dpos, 'transpiled_max_diff': tdiff,
                     'skipped_inexact': skipped})
    return rows


def symbolic_counts(n_blocks, be, seed=0):
    """Counts of the symbolic circuit (no angle known, so nothing merges numerically) transpiled with one seed."""
    t = transpile_seeds(symbolic_circuit(n_blocks), be, [seed])[0]
    return {**{k: t[k] for k in ('cz', 'sx', 'x', 'rz', 'depth', 'duration_s')}, 'n_active': len(t['active'])}


# ------------------------------------------------------------------------------------------------ command line
def _ints(text):
    """'0-9' (inclusive range) or '0,1,5'."""
    text = str(text)
    if '-' in text and ',' not in text:
        lo, hi = (int(v) for v in text.split('-'))
        return list(range(lo, hi + 1))
    return [int(v) for v in text.split(',') if v.strip()]


def _floats(text):
    return [float(v) for v in str(text).split(',') if v.strip()]


def _member_path(task, model, draw, init, runs):
    return EX.runs_dir(task, model, runs) / f'{EX.member_name(draw, init)}.npz'


def _check_model(model):
    if model not in QUANTUM_MODELS:
        raise ValueError(f'model {model!r}: use one of {QUANTUM_MODELS}')


def _new(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'{path} exists; results are never overwritten')
    return path


def read_circuits(path):
    """(blocks, CZ median, duration median (s), device record) of a circuits result."""
    rec = EX.read_json(path)
    return int(rec['blocks']), float(rec['summary']['cz']['median']), float(rec['summary']['duration_s']['median']), \
        rec['device']


def cmd_counts(a):
    out = _new(a.out or EX.RUNS / 'cost' / 'gate_counts.json')
    ref = read_circuits(a.circuits) if a.circuits else None
    res = {}
    for task in EX.TASKS:
        res[task] = {}
        for model in QUANTUM_MODELS:
            b = n_blocks(M.architecture(task, model, EX.hyperparameters(task, model)))
            row = {**circuit_size(b), 'gate_counts': gate_counts(b), 'cz': None, 'duration_s': None}
            if ref is not None:
                row['cz'], row['duration_s'] = scale_by_blocks(ref[1], b, ref[0]), scale_by_blocks(ref[2], b, ref[0])
            res[task][model] = row
    EX.write_json(out, {'circuits': res, 'reference': None if ref is None else
                        {'file': Path(a.circuits).name, 'blocks': ref[0], 'cz': ref[1], 'duration_s': ref[2]},
                        'configurations': 'published (configs/<task>/<model>.json)'})
    print(f'gate counts -> {out}')
    return 0


def cmd_circuits(a):
    _check_model(a.model)
    out = _new(a.out or EX.RUNS / 'cost' / f'{a.task}_{a.model}_draw{a.draw}_circuits.json')
    be = backend()
    va = read_draw_split(EX.draw_dir(a.task, a.draw, a.data), 'val')
    queries, symbolic, blocks = [], None, None
    for init in a.inits:
        model, prep, _, _ = EX.load_member(_member_path(a.task, a.model, a.draw, init, a.runs))
        x, y = model_inputs(prep, a.task, va['u'])
        blocks = model_blocks(model)
        qs = choose_queries(x.shape[0], y.shape[0], a.per_member, init)
        for r in transpile_queries(model, x, y, qs, a.seeds, be):
            queries.append({'draw': a.draw, 'init': init, **r})
            print(f'{a.task} {a.model} draw {a.draw} init {init} ({r["function"]}, {r["point"]}): cz {r["cz"]}, '
                  f'{r["duration_s"] * 1e6:.1f} us')
        if symbolic is None:
            symbolic = symbolic_counts(blocks, be)
    summary = circuit_summary(queries)
    EX.write_json(out, {'task': a.task, 'model': a.model, 'draw': a.draw, 'inits': a.inits, 'split': 'val',
                        'blocks': blocks, 'gate_counts': gate_counts(blocks), 'size': circuit_size(blocks),
                        'seeds': a.seeds, 'optimization_level': OPTIMIZATION_LEVEL,
                        'selection': 'fewest CZ, then depth, then seed among exact transpilations',
                        'n_queries_with_skipped_inexact': sum(q['skipped_inexact'] > 0 for q in queries),
                        'per_member': a.per_member,
                        'query_seed': QUERY_SEED, 'device': device_times(be), 'queries': queries,
                        'symbolic': symbolic, 'summary': summary,
                        'tolerances': {'logical': LOGICAL_TOL, 'transpiled': TRANSPILED_TOL},
                        'environment': TM.environment('qiskit', 'qiskit_ibm_runtime')})
    print(f'median {summary["cz"]["median"]} CZ, {summary["duration_s"]["median"] * 1e6:.1f} us -> {out}')
    return 0


def cmd_shots(a):
    _check_model(a.model)
    out = _new(a.out or EX.RUNS / 'cost' / f'{a.task}_{a.model}_shots.json')
    levels = tuple(a.levels)
    members, checks = [], []
    for d in a.draws:
        va = read_draw_split(EX.draw_dir(a.task, d, a.data), 'val')
        u, s = (np.asarray(va[k], dtype=np.float64) for k in ('u', 's'))
        for init in a.inits:
            model, prep, stats, _ = EX.load_member(_member_path(a.task, a.model, d, init, a.runs))
            row, p = member_shots(model, prep, stats, a.task, u, s, levels)
            members.append({'draw': d, 'init': init, **row})
            print(f'{a.task} {a.model} draw {d} init {init}: e0 {row["e0"]:.4g}, shots '
                  + ', '.join(f'{c}: {v}' for c, v in row['shots'].items()))
            if d == a.draws[0]:
                h, bias = observable(model)
                o = {'p': p, 'h': h, 'bias': bias, 'sigma': float(stats['sigma']), 'mu': float(stats['mu'])}
                for j, c in enumerate(levels):
                    rng = np.random.default_rng(a.check_seed + 10 * init + j)
                    checks.append({'draw': d, 'init': init, **shot_check(o, s, row['shots'][f'{c:g}'], row['e0'], c,
                                                                         rng)})
    med = {f'{c:g}': statistics.median(m['shots'][f'{c:g}'] for m in members) for c in levels}
    blocks, n_q = members[0]['blocks'], members[0]['n_q']
    res = {'task': a.task, 'model': a.model, 'draws': a.draws, 'inits': a.inits, 'split': 'val', 'levels': list(levels),
           'members': members, 'checks': checks, 'all_checks_pass': all(c['pass'] for c in checks),
           'check_seed': a.check_seed, 'median_shots': med, 'circuit': None, 'device_time': None,
           'tolerances': {'gate': GATE_TOL, 'check': CHECK_TOL}}
    if a.circuits:
        ref_blocks, cz, dur, device = read_circuits(a.circuits)
        tc = scale_by_blocks(dur, blocks, ref_blocks)
        res['circuit'] = {'file': Path(a.circuits).name, 'blocks': blocks, 'reference_blocks': ref_blocks,
                          'cz': scale_by_blocks(cz, blocks, ref_blocks), 'duration_s': tc}
        times = {c: device_time(S, tc, device, n_q) for c, S in med.items()}
        res['device_time'] = {'t_circuit_s': tc, 't_measure_s': float(device['measure_s']), 'n_q': n_q,
                              't_repetition_s': {r: v['t_repetition_s'] for r, v in times[f'{levels[0]:g}'].items()},
                              'per_query_s': {c: {r: v['per_query_s'] for r, v in t.items()} for c, t in times.items()},
                              'per_function_s': {c: {r: v['per_function_s'] for r, v in t.items()}
                                                 for c, t in times.items()}}
    EX.write_json(out, res)
    print(f'median shots {med} -> {out}')
    return 0 if res['all_checks_pass'] else 1


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    co = sub.add_parser('counts', help='closed-form counts of the published circuits, scaled transpiled counts')
    co.add_argument('--circuits', default=None, help='a circuits result to scale by blocks')
    co.add_argument('--out', default=None)
    ci = sub.add_parser('circuits', help='transpile queries of trained members (Qiskit)')
    ci.add_argument('--task', required=True, choices=EX.TASKS)
    ci.add_argument('--model', default='tf_quanonet', choices=QUANTUM_MODELS)
    ci.add_argument('--draw', type=int, required=True)
    ci.add_argument('--inits', type=_ints, default=[0, 1])
    ci.add_argument('--per-member', type=int, default=PER_MEMBER)
    ci.add_argument('--seeds', type=_ints, default=list(SEEDS))
    sh = sub.add_parser('shots', help='shots per query of trained members and the device time')
    sh.add_argument('--task', required=True, choices=EX.TASKS)
    sh.add_argument('--model', required=True, choices=QUANTUM_MODELS)
    sh.add_argument('--draws', type=_ints, required=True)
    sh.add_argument('--inits', type=_ints, default=[0, 1])
    sh.add_argument('--levels', type=_floats, default=list(LEVELS))
    sh.add_argument('--check-seed', type=int, default=0, help='check j of init i samples with default_rng(seed + '
                                                              '10 i + j), j over --levels')
    sh.add_argument('--circuits', default=None, help='a circuits result: circuit duration, CZ count and device')
    for p in (ci, sh):
        p.add_argument('--runs', default=None, help='folder holding <task>/<model>/ (default runs/)')
        p.add_argument('--data', default=None, help='folder holding draw<d>/ (default data/<task>)')
        p.add_argument('--out', default=None)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    return {'counts': cmd_counts, 'circuits': cmd_circuits, 'shots': cmd_shots}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
