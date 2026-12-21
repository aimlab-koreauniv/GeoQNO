"""Preprocessing shared by every model: training bundle, target statistics, input representations, trunk coordinates.

Bundle (build_bundle, load_bundle): the fit role is the first n training functions of a draw (the paper uses n = 1,000
of the 3,000), the selection role is the whole validation split. u and s are float64; the query indices of the training
split keep their stored integers; the infiltration solver diagnostics aux_* are sliced with the roles (the aux_failed_*
arrays, one row per failed solve, are left out).

Targets (target_stats): one scalar mean mu and standard deviation sigma (ddof 0) over all n x n_q fit outputs; the
models learn s~ = (s - mu) / sigma. The statistics also hold the range of s~ on the fit outputs and the 99.9th
percentile of |s~| (inverted CDF, an element of the data); target_range gives the same numbers for another split
under the fit mu and sigma.

Inputs (InputRep, Preproc): 'raw' standardizes every input column with the mean and standard deviation (ddof 0, a
standard deviation below 1e-12 counts as 1) of the fit inputs. 'pca16' and 'pca32' project the standardized inputs on
their first 16 or 32 principal axes, computed from the fit inputs by an SVD with one BLAS thread, each axis signed so
that its largest loading is positive, and divide every score by one common scale, the standard deviation of the first
score on the fit inputs (so the first score has unit variance and the others keep their relative size).

Trunk coordinates (trunk_coords): the [0, 1] map of the stored query grid, depth in m for infiltration (1 m column)
and log(f / 0.5) / log 40 for site amplification (f in Hz, 0.5 to 20 Hz). The stored grid must equal the task's grid.
"""
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.geotech.draws import read_draw_split
from src.geotech.tasks import CARDS, TASKS, query_grid

REPS = ('raw', 'pca16', 'pca32')
N_IN = {t: CARDS[t]['n_in'] for t in TASKS}
D_Y = {t: query_grid(t)[1].shape[1] for t in TASKS}
N_FIT = 1000                         # training functions of every model in the paper


def _f64(a):
    return np.asarray(a, dtype=np.float64)


# ------------------------------------------------------------------------------------------------ targets
def target_range(s, mu, sigma):
    """Range of s~ = (s - mu) / sigma of a split: {'min', 'max', 'p999_abs': 99.9th percentile of |s~|}."""
    st = (_f64(s) - mu) / sigma
    return {'min': float(st.min()), 'max': float(st.max()),
            'p999_abs': float(np.quantile(np.abs(st), 0.999, method='inverted_cdf'))}


def target_stats(s_fit):
    """{'mu', 'sigma'}: scalar mean and standard deviation (ddof 0) of the fit outputs; 'smin', 'smax': range of s~ on
    them; 'p999': 99.9th percentile of |s~| on them."""
    s = _f64(s_fit)
    mu, sd = float(s.mean()), float(s.std())
    z = (s - mu) / sd
    st = {'mu': mu, 'sigma': sd, 'smin': float(z.min()), 'smax': float(z.max())}
    st['p999'] = target_range(s_fit, st['mu'], st['sigma'])['p999_abs']
    return st


# ------------------------------------------------------------------------------------------------ bundle
def trunk_coords(task, y_phys):
    """[0, 1] trunk coordinates (n_q, 1) of the stored physical query grid y_phys, which must equal the task's grid to
    1e-12 (ValueError otherwise)."""
    y_ref, y01 = query_grid(task)
    y = np.asarray(y_phys, dtype=np.float64)
    if y.shape != y_ref.shape or not np.allclose(y, y_ref, rtol=0, atol=1e-12):
        raise ValueError(f'{task}: y differs from the query grid of the task')
    return np.array(y01, dtype=np.float64)


def _aux(split, sl, where):
    """The per-function aux_* arrays of a split, sliced with the role (aux_failed_* left out)."""
    n_fn, out = split['u'].shape[0], {}
    for k, v in split.items():
        if not k.startswith('aux_') or k.startswith('aux_failed_'):
            continue
        if v.ndim == 0 or v.shape[0] != n_fn:
            raise ValueError(f'{where}: {k} has shape {v.shape}, not one row per function ({n_fn})')
        out[k] = (_f64(v) if v.dtype.kind == 'f' else np.asarray(v))[sl]
    return out


def _grid(task, draw, name, y_stored):
    try:
        return trunk_coords(task, y_stored)
    except ValueError as e:
        raise ValueError(f'{task}/draw{draw}/{name}: {e}') from None


def build_bundle(task, draw, n, train, val):
    """Bundle of the train and val arrays of a draw (dicts of arrays as read_draw_split returns them): fit role u_fit,
    s_fit, qidx, aux_fit (first n training functions), selection role u_sel, s_sel, aux_sel (validation split), the
    trunk coordinates y, the target statistics of s_fit and the range of the selection targets under them."""
    if task not in TASKS:
        raise ValueError(f'{task!r}: use one of {TASKS}')
    y = _grid(task, draw, 'train', train['y'])
    _grid(task, draw, 'val', val['y'])
    n_tr = train['u'].shape[0]
    if not 1 <= n <= n_tr:
        raise ValueError(f'{task}/draw{draw}: n = {n} outside 1..{n_tr} training functions')
    stats = target_stats(train['s'][:n])
    return {'task': task, 'draw': draw, 'n': n, 'y': y,
            'u_fit': _f64(train['u'][:n]), 's_fit': _f64(train['s'][:n]),
            'qidx': np.asarray(train['query_idx_train'][:n]), 'u_sel': _f64(val['u']), 's_sel': _f64(val['s']),
            'aux_fit': _aux(train, slice(0, n), f'{task}/draw{draw}/train'),
            'aux_sel': _aux(val, slice(None), f'{task}/draw{draw}/val'),
            'stats': stats, 'sel_range': target_range(val['s'], stats['mu'], stats['sigma'])}


def load_bundle(draw_dir, n=N_FIT):
    """build_bundle of a generated draw folder (task and draw from its meta.json, every array checked against it)."""
    draw_dir = Path(draw_dir)
    meta = json.loads((draw_dir / 'meta.json').read_text(encoding='utf-8'))
    return build_bundle(meta['task'], meta['draw'], n, read_draw_split(draw_dir, 'train'),
                        read_draw_split(draw_dir, 'val'))


# ------------------------------------------------------------------------------------------------ inputs
def rep_width(task, rep):
    """Branch input width of a representation: n_in of the task for 'raw', k for 'pca<k>'."""
    if task not in N_IN:
        raise ValueError(f'{task!r}: use one of {TASKS}')
    if rep not in REPS:
        raise ValueError(f'input representation {rep!r}: use one of {REPS}')
    w = N_IN[task] if rep == 'raw' else int(rep[3:])
    if w > N_IN[task]:
        raise ValueError(f'{task}: {rep} needs {w} <= {N_IN[task]} inputs')
    return w


class InputRep:
    """Input representation fitted on the fit inputs u_tr (module docstring); calling it transforms inputs."""

    def __init__(self, kind, u_tr):
        u_tr = np.asarray(u_tr, dtype=np.float64)
        if kind not in REPS:
            raise ValueError(f'input representation {kind!r}: use one of {REPS}')
        self.kind = kind
        self.mu = u_tr.mean(axis=0, keepdims=True)
        self.sd = u_tr.std(axis=0, keepdims=True)
        self.sd[self.sd < 1e-12] = 1.0
        z = (u_tr - self.mu) / self.sd
        if kind.startswith('pca'):
            k = int(kind[3:])
            if k > min(u_tr.shape):
                raise ValueError(f'{kind}: {k} components from {u_tr.shape[0]} functions x {u_tr.shape[1]} inputs')
            with threadpool_limits(1):                                  # axes independent of the BLAS thread count
                _, s, vt = np.linalg.svd(z - z.mean(axis=0, keepdims=True), full_matrices=False)
            self.eigenvalues = s ** 2 / u_tr.shape[0]                    # variances along the axes (fit inputs)
            V = vt[:k].copy()
            V *= np.sign(V[np.arange(k), np.argmax(np.abs(V), axis=1)])[:, None]   # largest |loading| positive
            self.V = V
            self.scale = float((z @ V[0]).std())                         # sqrt of the first variance: one scale
            self.width = k
        else:
            self.V, self.scale, self.width, self.eigenvalues = None, None, u_tr.shape[1], None

    def __call__(self, u):
        z = (np.asarray(u, dtype=np.float64) - self.mu) / self.sd
        return z if self.V is None else (z @ self.V.T) / self.scale


class Preproc:
    """Branch and trunk inputs of a model: Preproc(bundle, rep) fits the input representation rep on the bundle's fit
    inputs. branch(u) -> (n, branch_width); trunk(y) -> y as float64 (y: trunk coordinates from the bundle or
    trunk_coords). state() is a dict of arrays and strings for np.savez; Preproc.from_state rebuilds the transform."""

    def __init__(self, bundle, rep):
        self.task, self.rep = bundle['task'], rep
        rep_width(self.task, rep)
        self.input = InputRep(rep, bundle['u_fit'])

    def branch(self, u):
        return self.input(u)

    def trunk(self, y):
        return _f64(y)

    def branch_width(self):
        return rep_width(self.task, self.rep)

    def trunk_width(self):
        return D_Y[self.task]

    def state(self):
        r = self.input
        st = {'task': self.task, 'rep': self.rep, 'input_mu': r.mu, 'input_sd': r.sd}
        if r.V is not None:
            st.update(pca_V=r.V, pca_scale=r.scale, pca_eigenvalues=r.eigenvalues)
        return st

    @classmethod
    def from_state(cls, state):
        def item(k):                                                     # plain values or 0-d arrays from an npz
            return np.asarray(state[k]).item()

        self = cls.__new__(cls)
        self.task, self.rep = item('task'), item('rep')
        rep_width(self.task, self.rep)
        r = InputRep.__new__(InputRep)
        r.kind, r.mu, r.sd = self.rep, _f64(state['input_mu']), _f64(state['input_sd'])
        if 'pca_V' in state:
            r.V, r.scale, r.eigenvalues = _f64(state['pca_V']), float(item('pca_scale')), _f64(state['pca_eigenvalues'])
            r.width = r.V.shape[0]
        else:
            r.V, r.scale, r.eigenvalues, r.width = None, None, None, r.mu.shape[1]
        self.input = r
        return self
