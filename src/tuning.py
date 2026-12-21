"""Tuning designs: the 32 hyperparameter settings tried for each tuned model, and the rule that picks one of them.

Search space (space(task, model)): an ordered tuple of columns, each of one kind:
- ('name', 'cat', levels): with n levels, the coordinate u in [0, 1) gives level min(floor(n u), n - 1);
- ('name', 'logu', a, b): exp(log a + u (log b - log a)), log-uniform on [a, b];
- ('name', 'unit'): u itself, resolved after the mapping. The one unit column, d_b, takes the value at position
  min(floor(n u), n - 1) of the n values of d_b allowed for the point's input: budget.tf_quanonet_db_cell for
  TF-QuanONet and fixed_frequencies, budget.circuit_branch_db_cell for circuit_branch_classical_trunk.
Every space ends with the AdamW settings lr, log-uniform on [1e-4, 3e-2], and wd, log-uniform on [1e-6, 1e-2].

Design (design(task, model)): the first N_POINTS = 32 points u of scipy.stats.qmc.Sobol(d, scramble=True,
rng=SOBOL_SEED).random_base2(5), d = the number of columns, each decoded column by column (decode). A setting is a
flat dict with the column names in column order. A point keeps every column it draws, also one its model does not
read: m_f and sigma_f with an MLP trunk, phase_init for fixed_frequencies (which always starts from zero phases).
The budget rules (budget.py) then fit each setting to the parameter budget; architectures(task, model) lists the
resulting records.

Cells (CELLS): DeepONet, TF-QuanONet, GeoQNO and the same-encoder controls c_don and c_iso on both tasks, and the four
tuned diagnosis models on infiltration only. fixed_frequencies uses the TF-QuanONet space. c_don and c_iso tune only
the part after the encoder of the selected GeoQNO, so their spaces are the same on both tasks.

Selection (choose(errors)): given the validation error of every point in design order, the position of the lowest
error compared in float64. None and non-finite values (a failed run) count as +inf, ties go to the lower position, and
when every run failed the rule gives 0. The published settings ('hyperparameters' of configs/<task>/<model>.json and
configs/diagnosis/<model>.json) are point 'selected_point' of these designs.
"""
import math
import numbers

from scipy.stats import qmc

from src import budget as B
from src import models as M
from src.circuits import PHASE_INITS
from src.geoqno import ENC_DEPTHS

LOG2_POINTS = 5
N_POINTS = 2 ** LOG2_POINTS
SOBOL_SEED = 0
LR = ('lr', 'logu', 1e-4, 3e-2)
WD = ('wd', 'logu', 1e-6, 1e-2)

TASKS = B.TASKS
MODELS = ('deeponet', 'tf_quanonet', 'geoqno', 'c_don', 'c_iso')
DIAGNOSIS_MODELS = ('classical_branch_classical_trunk', 'classical_branch_circuit_trunk',
                    'circuit_branch_classical_trunk', 'fixed_frequencies')
DIAGNOSIS_TASK = 'infiltration'
CELLS = tuple((t, m) for t in TASKS for m in MODELS) + tuple((DIAGNOSIS_TASK, m) for m in DIAGNOSIS_MODELS)

ACTIVATIONS = ('tanh', 'silu')
DEPTHS = (2, 3, 4)
LATENTS = (8, 12, 16, 24, 32)
FOURIER_M_F = (8, 16, 32)
HAM_WIDTHS = (1.0, 1.5, 2.5)

_TRUNK = ('trunk', 'cat', B.TRUNKS)
_M_F = ('m_f', 'cat', FOURIER_M_F)
_SIGMA_F = ('sigma_f', 'logu', 0.5, 8.0)
_DEPTH = ('depth', 'cat', DEPTHS)
_LATENT = ('latent', 'cat', LATENTS)
_ACTIVATION = ('activation', 'cat', ACTIVATIONS)
_LAMBDA0 = ('lambda0', 'logu', 1e-3, 1.0)
_PHASE = ('phase_init', 'cat', PHASE_INITS)
_HAM = ('ham_width', 'cat', HAM_WIDTHS)
_D_B = ('d_b', 'unit')
_D_B_CELLS = {'tf_quanonet': B.tf_quanonet_db_cell, 'fixed_frequencies': B.tf_quanonet_db_cell,
              'circuit_branch_classical_trunk': B.circuit_branch_db_cell}


def inputs(task):
    """The input representations of a task: 'raw' and the pca<k> with k <= the number of raw inputs."""
    B.check_task(task)
    return tuple(i for i in B.INPUTS if i == 'raw' or int(i[3:]) <= B.RAW_WIDTH[task])


def _check_cell(task, model):
    if (task, model) not in CELLS:
        raise ValueError(f'no tuning design for {model!r} on {task!r}: the designs are {CELLS}')


def _columns(task, model):
    inp = ('input', 'cat', inputs(task))
    if model == 'deeponet':
        return (inp, _TRUNK, _M_F, _SIGMA_F, _DEPTH, _LATENT, _ACTIVATION)
    if model in ('tf_quanonet', 'fixed_frequencies'):
        return (inp, _D_B, _LAMBDA0, _HAM, _PHASE)
    if model == 'geoqno':
        return (inp, ('enc_depth', 'cat', ENC_DEPTHS), ('enc_width', 'cat', B.GEOQNO_ENC_WIDTHS),
                ('K', 'cat', B.GEOQNO_KS), ('d_t', 'cat', B.GEOQNO_D_TS), _LAMBDA0, _PHASE, _HAM, _ACTIVATION)
    if model == 'c_don':
        return (_TRUNK, _M_F, _SIGMA_F, _DEPTH, _LATENT, _ACTIVATION)
    if model == 'c_iso':
        return (_LAMBDA0, _PHASE, _HAM)
    if model == 'classical_branch_classical_trunk':
        return (inp, _M_F, _SIGMA_F, _DEPTH, ('n_gen', 'cat', B.CLASSICAL_TRUNK_N_GEN), _HAM, _ACTIVATION)
    if model == 'classical_branch_circuit_trunk':
        return (inp, ('d_t', 'cat', B.CIRCUIT_TRUNK_D_T), _LAMBDA0, _PHASE, _DEPTH,
                ('n_gen', 'cat', B.CIRCUIT_TRUNK_N_GEN), _HAM, _ACTIVATION)
    return (inp, _D_B, _LAMBDA0, _PHASE, _M_F, _SIGMA_F, _DEPTH, _HAM, _ACTIVATION)   # circuit branch, classical trunk


def space(task, model):
    """The columns of the (task, model) search space, in design order (module docstring)."""
    _check_cell(task, model)
    return _columns(task, model) + (LR, WD)


def _level(levels, u):
    """Level min(floor(n u), n - 1) of n levels."""
    return levels[min(int(float(u) * len(levels)), len(levels) - 1)]


def map_point(u, columns):
    """{name: value} of one point u (one coordinate in [0, 1) per column), column by column; a unit column keeps u."""
    out = {}
    for ui, col in zip(u, columns):
        name, kind = col[0], col[1]
        if kind == 'cat':
            out[name] = _level(col[2], ui)
        elif kind == 'logu':
            a, b = col[2], col[3]
            out[name] = math.exp(math.log(a) + float(ui) * (math.log(b) - math.log(a)))
        elif kind == 'unit':
            out[name] = float(ui)
        else:
            raise ValueError(f'unknown column kind {kind!r}')
    return out


def decode(task, model, u):
    """The setting of one point u of the (task, model) space, with d_b resolved (module docstring)."""
    columns = space(task, model)
    if len(u) != len(columns):
        raise ValueError(f'{model} on {task}: a point has {len(columns)} coordinates, got {len(u)}')
    if not all(0.0 <= float(x) < 1.0 for x in u):
        raise ValueError(f'every coordinate must lie in [0, 1), got {list(u)}')
    point = map_point(u, columns)
    if 'd_b' in point:
        cell = _D_B_CELLS[model](task, point['input'])
        if not cell:
            raise ValueError(f'{model} on {task}: no d_b allowed for {point["input"]} inputs')
        point['d_b'] = _level(cell, point['d_b'])
    return point


def design(task, model):
    """{'task', 'model', 'columns', 'configs', 'u'}: the N_POINTS settings of (task, model) in design order and the
    raw Sobol points u (N_POINTS x number of columns) they decode from."""
    columns = space(task, model)
    u = qmc.Sobol(len(columns), scramble=True, rng=SOBOL_SEED).random_base2(LOG2_POINTS)
    return {'task': task, 'model': model, 'columns': [c[0] for c in columns],
            'configs': [decode(task, model, row) for row in u], 'u': u.tolist()}


def _selection_error(e):
    """float64 value of one validation error; None and non-finite values (a failed run) are +inf."""
    if e is None:
        return math.inf
    if isinstance(e, bool) or not isinstance(e, numbers.Real):
        raise TypeError(f'{e!r} is not a validation error (a number, or None for a failed run)')
    x = float(e)
    return x if math.isfinite(x) else math.inf


def choose(errors):
    """Position of the lowest validation error (module docstring): float64 comparison, None and non-finite values
    count as +inf, ties to the lower position, 0 when every run failed. An empty list is a ValueError."""
    key = [_selection_error(e) for e in errors]
    if not key:
        raise ValueError('no validation error to choose from')
    return min(range(len(key)), key=lambda i: (key[i], i))


def architectures(task, model, encoder=None):
    """The architecture record (models.architecture) of every point of design(task, model), in design order.
    encoder= the GeoQNO hyperparameters of the task, for c_don and c_iso."""
    return [M.architecture(task, model, hp, encoder=encoder) for hp in design(task, model)['configs']]
