"""Parameter budget: every model of the paper is fitted to BUDGET = 2,401 +- 5 % parameters per member.

2,401 is the TF-QuanONet count (60 blocks of 40 parameters and the output constant). A classical or hybrid model fits
when |count - BUDGET| <= TOLERANCE * BUDGET; among the sizes that fit, the count closest to BUDGET wins and ties go to
the smaller size. When the requested hyperparameters admit nothing, one size factor at a time steps down its grid in
a fixed order; every change is recorded in 'substitutions' as (factor, requested, used), and nothing fitting is a
ValueError. Each *_arch(task, hyperparameters) returns the architecture record that models.build uses.

Inputs: 'raw' (the sensor values: 100 for infiltration, 30 for site amplification), 'pca16' and 'pca32' (the leading
principal-component scores; site amplification has no pca32). The query y has d_y = QUERY_DIM = 1 coordinate.

Rules:
- DeepONet: the hidden width by closest_width at the requested depth, else the depths of depth_order (requested,
  lower down to 2, then requested + 1 .. + 3).
- TF-QuanONet: always 2,401. d_b comes from tf_quanonet_db_cell: the 5 d_b branch slots must tile the input width;
  raw site-amplification inputs use the tuning grid 12, 24, 36, 48.
- GeoQNO: d_b in 1..48 (K must divide 5 d_b) closest to the budget; when none fits, d_t steps down its grid first,
  then K, then the encoder width (one-hidden-layer encoders only).
- C-DON: GeoQNO's encoder plus a DeepONet head reading its K features; the head's hidden width by closest_width on the
  total count, depths as DeepONet.
- C-ISO: GeoQNO's one-hidden-layer encoder as the branch of the classical-branch circuit-trunk model with n_gen = K;
  the trunk depth d_t in 1..60 closest to the budget.
- Appendix D sets the trunk depth of GeoQNO and C-ISO instead of fitting it (set_trunk_blocks): the other sizes stay
  those of the fitted model, and the count may leave the budget.
- Classical branch, classical trunk: width and depth as DeepONet; when nothing fits, n_gen steps 12 -> 8 -> 4.
- Classical branch, circuit trunk: d_t down its grid (outer) and n_gen 8 -> 4 (inner), width and depth as DeepONet.
- Circuit branch, classical trunk: d_b from circuit_branch_db_cell (5 d_b slots tile the input width, d_b <= 48);
  when nothing fits, m_f steps 32 -> 16 -> 8.
A depth change is recorded last, as ('depth', requested, used).
"""
from src.circuits import N_QUBITS, tiles
from src.deeponet import deeponet_count
from src.geoqno import ENC_DEPTHS, encoder_count, geoqno_count, uploads
from src.ladder import (circuit_branch_classical_trunk_count, classical_branch_circuit_trunk_count,
                        classical_branch_classical_trunk_count)
from src.layers import ACTIVATIONS
from src.tf_quanonet import N_BLOCKS, tf_quanonet_count

BUDGET = 2401
TOLERANCE = 0.05
QUERY_DIM = 1
RAW_WIDTH = {'infiltration': 100, 'site_amplification': 30}
TASKS = tuple(RAW_WIDTH)
INPUTS = ('raw', 'pca16', 'pca32')
TRUNKS = ('mlp', 'fourier')
W_MAX = 1024
SITE_RAW_D_B = (12, 24, 36, 48)
GEOQNO_ENC_WIDTHS = (8, 16, 32)
GEOQNO_KS = (4, 8, 16)
GEOQNO_D_TS = (8, 12, 16, 20)
GEOQNO_D_B_MAX = 48
C_ISO_D_T_MAX = 60
CLASSICAL_TRUNK_N_GEN = (4, 8, 12)
CIRCUIT_TRUNK_N_GEN = (4, 8)
CIRCUIT_TRUNK_D_T = (4, 8, 12, 16, 20)
CIRCUIT_BRANCH_M_F = (8, 16, 32)
CIRCUIT_BRANCH_D_B_MAX = 48


def within_budget(count):
    return abs(int(count) - BUDGET) <= TOLERANCE * BUDGET


def _better(c, best):
    """True when count c fits the budget and is strictly closer to it than the best (size, count) so far."""
    return abs(c - BUDGET) <= TOLERANCE * BUDGET and (best is None or abs(c - BUDGET) < abs(best[1] - BUDGET))


def closest_width(count_of_width, w_max=W_MAX):
    """Width w in 1..w_max whose count (increasing in w) is closest to the budget inside the band, ties to the
    smaller width; None when no width fits."""
    best = None
    for w in range(1, w_max + 1):
        c = count_of_width(w)
        if _better(c, best):
            best = (w, c)
        if c > BUDGET * (1 + TOLERANCE):
            break
    return None if best is None else best[0]


def depth_order(depth):
    """Depths tried for a requested depth: requested, lower down to 2, then requested + 1 .. requested + 3."""
    return [depth] + list(range(depth - 1, 1, -1)) + list(range(depth + 1, depth + 4))


def fit_depth(count_of, depth):
    """(depth, width) for count_of(depth, width): the first depth of depth_order with a fitting width, else None."""
    for dep in depth_order(depth):
        w = closest_width(lambda width, dep=dep: count_of(dep, width))
        if w is not None:
            return dep, w
    return None


def lower_levels(levels, v):
    """The requested value v, then the grid values below it in decreasing order."""
    return [v] + [x for x in sorted(levels, reverse=True) if x < v]


def check_task(task):
    if task not in TASKS:
        raise ValueError(f'task {task!r}: use one of {TASKS}')
    return task


def input_width(task, inp):
    """Number of branch inputs of an input representation."""
    check_task(task)
    if inp not in INPUTS:
        raise ValueError(f'input {inp!r}: use one of {INPUTS}')
    w = RAW_WIDTH[task] if inp == 'raw' else int(inp[3:])
    if w > RAW_WIDTH[task]:
        raise ValueError(f'{task}: {inp} needs {w} <= {RAW_WIDTH[task]} raw inputs')
    return w


def _get(hp, key):
    try:
        return hp[key]
    except KeyError:
        raise ValueError(f'missing hyperparameter {key!r}') from None


def _activation(hp):
    act = _get(hp, 'activation')
    if act not in ACTIVATIONS:
        raise ValueError(f'activation {act!r}: use one of {tuple(ACTIVATIONS)}')
    return act


def _trunk(hp):
    """(trunk, fourier, d_in): fourier = (m_f, sigma_f) for a Fourier trunk (d_in = 2 m_f), None for an MLP trunk."""
    trunk = _get(hp, 'trunk')
    if trunk not in TRUNKS:
        raise ValueError(f'trunk {trunk!r}: use one of {TRUNKS}')
    if trunk == 'mlp':
        return trunk, None, QUERY_DIM
    fourier = (int(_get(hp, 'm_f')), float(_get(hp, 'sigma_f')))
    return trunk, fourier, 2 * fourier[0]


def _depth_change(requested, used):
    return [('depth', requested, used)] if used != requested else []


# ----------------------------------------------------------------------------------------------------- DeepONet

def deeponet_arch(task, hp):
    inp = _get(hp, 'input')
    m_in = input_width(task, inp)
    trunk, fourier, d_in = _trunk(hp)
    depth, latent = int(_get(hp, 'depth')), int(_get(hp, 'latent'))
    fit = fit_depth(lambda dep, w: deeponet_count(m_in, d_in, dep, w, latent), depth)
    if fit is None:
        raise ValueError(f'no DeepONet with {m_in} inputs, trunk input {d_in}, latent {latent} fits {BUDGET} +- 5 %')
    dep, w = fit
    return {'input': inp, 'm_in': m_in, 'd_y': QUERY_DIM, 'trunk': trunk, 'fourier': fourier, 'd_in': d_in,
            'depth': dep, 'depth_requested': depth, 'width': w, 'latent': latent, 'activation': _activation(hp),
            'count': deeponet_count(m_in, d_in, dep, w, latent), 'substitutions': _depth_change(depth, dep)}


# ----------------------------------------------------------------------------------------------------- TF-QuanONet

def tf_quanonet_db_cell(task, inp):
    """The d_b values a TF-QuanONet with this input may use (1 <= d_b < 60, both slot groups tiled)."""
    m_in = input_width(task, inp)
    cell = [d for d in range(1, N_BLOCKS)
            if tiles(N_QUBITS * d, m_in) and tiles(N_QUBITS * (N_BLOCKS - d), QUERY_DIM)]
    if (task, inp) == ('site_amplification', 'raw'):
        cell = [d for d in cell if d in SITE_RAW_D_B]
    return cell


def tf_quanonet_arch(task, hp):
    inp = _get(hp, 'input')
    m_in = input_width(task, inp)
    d_b = int(_get(hp, 'd_b'))
    cell = tf_quanonet_db_cell(task, inp)
    if d_b not in cell:
        raise ValueError(f'd_b {d_b} not allowed for {inp} inputs on {task}: use one of {cell}')
    return {'input': inp, 'm_in': m_in, 'd_y': QUERY_DIM, 'd_b': d_b, 'd_t': N_BLOCKS - d_b, 'n_blocks': N_BLOCKS,
            'count': tf_quanonet_count(N_BLOCKS), 'substitutions': []}


# ----------------------------------------------------------------------------------------------------- GeoQNO

def geoqno_fit_db(m_in, enc_depth, enc_width, K, d_t):
    """(d_b, count) closest to the budget inside the band with K dividing 5 d_b, ties to the smaller d_b; or None."""
    best = None
    for d_b in range(1, GEOQNO_D_B_MAX + 1):
        slots = N_QUBITS * d_b
        if slots < K or slots % K:
            continue
        c = geoqno_count(m_in, enc_depth, enc_width, K, d_t, d_b)
        if _better(c, best):
            best = (d_b, c)
    return best


def geoqno_arch(task, hp):
    inp = _get(hp, 'input')
    m_in = input_width(task, inp)
    dep = int(_get(hp, 'enc_depth'))
    if dep not in ENC_DEPTHS:
        raise ValueError(f'enc_depth {dep!r}: use one of {ENC_DEPTHS}')
    req = {'enc_width': int(_get(hp, 'enc_width')) if dep == 2 else None, 'K': int(_get(hp, 'K')),
           'd_t': int(_get(hp, 'd_t'))}
    act = _activation(hp) if dep == 2 else None
    widths = lower_levels(GEOQNO_ENC_WIDTHS, req['enc_width']) if dep == 2 else [None]
    d_ts = [d for d in lower_levels(GEOQNO_D_TS, req['d_t']) if tiles(N_QUBITS * d, QUERY_DIM)]
    used = None
    for wd in widths:
        for K in lower_levels(GEOQNO_KS, req['K']):
            for d_t in d_ts:
                fit = geoqno_fit_db(m_in, dep, wd, K, d_t)
                if fit is not None:
                    used = {'enc_width': wd, 'K': K, 'd_t': d_t, 'd_b': fit[0], 'count': fit[1]}
                    break
            if used:
                break
        if used:
            break
    if used is None:
        raise ValueError(f'GeoQNO on {task}: nothing fits {BUDGET} +- 5 % for {hp}')
    subs = [(key, req[key], used[key]) for key in ('d_t', 'K', 'enc_width')
            if req[key] is not None and used[key] != req[key]]
    return {'input': inp, 'm_in': m_in, 'd_y': QUERY_DIM, 'enc_depth': dep, 'enc_width': used['enc_width'],
            'K': used['K'], 'activation': act, 'd_t': used['d_t'], 'd_b': used['d_b'],
            'uploads': uploads(used['d_b'], used['K']),
            'encoder_count': encoder_count(m_in, used['K'], dep, used['enc_width']), 'count': used['count'],
            'substitutions': subs}


# ----------------------------------------------------------------------------------------------------- controls

def _encoder(task, encoder):
    """GeoQNO's architecture record (geoqno_arch) of the task, whose encoder the controls take over."""
    check_task(task)
    keys = ('input', 'm_in', 'enc_depth', 'enc_width', 'K', 'activation', 'encoder_count')
    if not isinstance(encoder, dict) or any(k not in encoder for k in keys):
        raise ValueError(f'the encoder is GeoQNO\'s architecture record (geoqno_arch) with {keys}')
    return encoder


def c_don_arch(task, hp, encoder):
    enc = _encoder(task, encoder)
    trunk, fourier, d_in = _trunk(hp)
    depth, latent = int(_get(hp, 'depth')), int(_get(hp, 'latent'))
    K, n_enc = int(enc['K']), int(enc['encoder_count'])
    fit = fit_depth(lambda dep, w: n_enc + deeponet_count(K, d_in, dep, w, latent), depth)
    if fit is None:
        raise ValueError(f'C-DON: no head with depth near {depth}, latent {latent}, d_in {d_in} fits the budget')
    dep, w = fit
    return {'input': enc['input'], 'm_in': enc['m_in'], 'd_y': QUERY_DIM, 'enc_depth': enc['enc_depth'],
            'enc_width': enc['enc_width'], 'K': K, 'enc_activation': enc['activation'], 'encoder_count': n_enc,
            'trunk': trunk, 'fourier': fourier, 'd_in': d_in, 'depth': dep, 'depth_requested': depth, 'width': w,
            'latent': latent, 'activation': _activation(hp),
            'count': n_enc + deeponet_count(K, d_in, dep, w, latent), 'substitutions': _depth_change(depth, dep)}


def c_iso_arch(task, encoder):
    enc = _encoder(task, encoder)
    if enc['enc_depth'] != 2:
        raise ValueError('C-ISO puts the encoder in a classical branch network, which needs its hidden layer')
    m_in, width, K = int(enc['m_in']), int(enc['enc_width']), int(enc['K'])
    best = None
    for d_t in range(1, C_ISO_D_T_MAX + 1):
        if not tiles(N_QUBITS * d_t, QUERY_DIM):
            continue
        c = classical_branch_circuit_trunk_count(m_in, 2, width, K, d_t)
        if _better(c, best):
            best = (d_t, c)
    if best is None:
        raise ValueError(f'C-ISO on {task}: no trunk depth fits the budget')
    return {'input': enc['input'], 'm_in': m_in, 'd_y': QUERY_DIM, 'enc_depth': 2, 'enc_width': width, 'K': K,
            'activation': enc['activation'], 'depth': 2, 'width': width, 'n_gen': K, 'd_t': best[0],
            'encoder_count': int(enc['encoder_count']), 'count': best[1], 'substitutions': []}


def set_trunk_blocks(arch, n):
    """The architecture record of GeoQNO or C-ISO with n trunk blocks instead of the fitted number, every other size
    unchanged and no budget check (Appendix D: both models at the same trunk depth)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f'trunk_blocks {n!r}: use a positive integer')
    if 'd_b' in arch:                                                                                  # GeoQNO
        count = geoqno_count(arch['m_in'], arch['enc_depth'], arch['enc_width'], arch['K'], n, arch['d_b'])
    else:                                                                                              # C-ISO
        count = classical_branch_circuit_trunk_count(arch['m_in'], arch['depth'], arch['width'], arch['n_gen'], n)
    return dict(arch, d_t=n, count=count, d_t_fitted=arch['d_t'])


# ----------------------------------------------------------------------------------------------------- diagnosis

def classical_branch_classical_trunk_arch(task, hp):
    inp = _get(hp, 'input')
    m_in = input_width(task, inp)
    m_f, sigma_f = int(_get(hp, 'm_f')), float(_get(hp, 'sigma_f'))
    depth, n_req = int(_get(hp, 'depth')), int(_get(hp, 'n_gen'))
    d_in = 2 * m_f
    for k in lower_levels(CLASSICAL_TRUNK_N_GEN, n_req):
        fit = fit_depth(lambda dep, w, k=k: classical_branch_classical_trunk_count(m_in, d_in, dep, w, k, m_f,
                                                                                   QUERY_DIM), depth)
        if fit is not None:
            break
    else:
        raise ValueError(f'classical branch, classical trunk on {task}: nothing fits the budget for {hp}')
    dep, w = fit
    subs = ([('n_gen', n_req, k)] if k != n_req else []) + _depth_change(depth, dep)
    return {'input': inp, 'm_in': m_in, 'd_y': QUERY_DIM, 'm_f': m_f, 'sigma_f': sigma_f, 'd_in': d_in,
            'n_gen': k, 'depth': dep, 'depth_requested': depth, 'width': w, 'activation': _activation(hp),
            'count': classical_branch_classical_trunk_count(m_in, d_in, dep, w, k, m_f, QUERY_DIM),
            'substitutions': subs}


def classical_branch_circuit_trunk_arch(task, hp):
    inp = _get(hp, 'input')
    m_in = input_width(task, inp)
    depth, d_t_req, n_req = int(_get(hp, 'depth')), int(_get(hp, 'd_t')), int(_get(hp, 'n_gen'))
    d_ts = [d for d in lower_levels(CIRCUIT_TRUNK_D_T, d_t_req) if tiles(N_QUBITS * d, QUERY_DIM)]
    fit = None
    for d_t in d_ts:
        for k in lower_levels(CIRCUIT_TRUNK_N_GEN, n_req):
            fit = fit_depth(lambda dep, w, d_t=d_t, k=k: classical_branch_circuit_trunk_count(m_in, dep, w, k, d_t),
                            depth)
            if fit is not None:
                break
        if fit is not None:
            break
    if fit is None:
        raise ValueError(f'classical branch, circuit trunk on {task}: nothing fits the budget for {hp}')
    dep, w = fit
    subs = ([('n_gen', n_req, k)] if k != n_req else []) + ([('d_t', d_t_req, d_t)] if d_t != d_t_req else [])
    return {'input': inp, 'm_in': m_in, 'd_y': QUERY_DIM, 'd_t': d_t, 'n_gen': k, 'depth': dep,
            'depth_requested': depth, 'width': w, 'activation': _activation(hp),
            'count': classical_branch_circuit_trunk_count(m_in, dep, w, k, d_t),
            'substitutions': subs + _depth_change(depth, dep)}


def circuit_branch_db_cell(task, inp):
    """The d_b values (1..48) whose 5 d_b branch slots tile the input width."""
    m_in = input_width(task, inp)
    return [d for d in range(1, CIRCUIT_BRANCH_D_B_MAX + 1) if tiles(N_QUBITS * d, m_in)]


def circuit_branch_classical_trunk_arch(task, hp):
    inp = _get(hp, 'input')
    m_in = input_width(task, inp)
    d_b = int(_get(hp, 'd_b'))
    cell = circuit_branch_db_cell(task, inp)
    if d_b not in cell:
        raise ValueError(f'd_b {d_b} not allowed for {inp} inputs on {task}: use one of {cell}')
    m_req, sigma_f, depth = int(_get(hp, 'm_f')), float(_get(hp, 'sigma_f')), int(_get(hp, 'depth'))
    for m_f in lower_levels(CIRCUIT_BRANCH_M_F, m_req):
        fit = fit_depth(lambda dep, w, m_f=m_f: circuit_branch_classical_trunk_count(2 * m_f, dep, w, m_f, d_b,
                                                                                     QUERY_DIM), depth)
        if fit is not None:
            break
    else:
        raise ValueError(f'circuit branch, classical trunk on {task}: nothing fits the budget for {hp}')
    dep, w = fit
    subs = ([('m_f', m_req, m_f)] if m_f != m_req else []) + _depth_change(depth, dep)
    return {'input': inp, 'm_in': m_in, 'd_y': QUERY_DIM, 'd_b': d_b, 'm_f': m_f, 'sigma_f': sigma_f,
            'd_in': 2 * m_f, 'depth': dep, 'depth_requested': depth, 'width': w, 'activation': _activation(hp),
            'count': circuit_branch_classical_trunk_count(2 * m_f, dep, w, m_f, d_b, QUERY_DIM),
            'substitutions': subs}
