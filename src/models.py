"""One entry point for every model of the paper: build(task, model, hyperparameters, seeds, ...).

build resolves each member's architecture with the budget rules (budget.py), draws the members and returns
Built(model, archs, param_count, trainable_count): the E-member network, the architecture record of every member, and
the per-member numbers of registered and trainable parameters.

Models (MODELS): 'deeponet', 'tf_quanonet', 'geoqno', the same-encoder controls 'c_don' and 'c_iso', and the diagnosis
models 'classical_branch_classical_trunk', 'classical_branch_circuit_trunk', 'circuit_branch_classical_trunk',
'fixed_frequencies' and 'random_observable'. The hyperparameter keys of each model are REQUIRED[model] and
OPTIONAL[model]; 'lr' and 'wd' (training settings) are accepted everywhere and ignored here. Notes:
- 'phase_init' is 'uniform' (encoding biases U(-pi, pi)) or 'zero'; 'fixed_frequencies' always starts from zero
  biases and keeps them, with tf_w = lambda0, out of training (its tuned 'phase_init' is ignored).
- 'c_don' and 'c_iso' take GeoQNO's encoder: pass encoder= the GeoQNO hyperparameters of the same task.
- 'geoqno' and 'c_iso' accept 'trunk_blocks', the number of trunk blocks in place of the one fitted to the budget
  (Appendix D).
- 'tf_quanonet' accepts per-member initialisation variants (Section IV-A): 'observable_centre' ('range' or 'mean'),
  'ansatz_scale' (a factor) and 'trunk_tf_w_loguniform' ([low, high], drawn with the member's 'trunk_tf_w' seed).

Arguments:
- hyperparameters: one dict shared by all members, or one dict per member. Members of one ensemble must resolve to
  the same architecture, except for TF-QuanONet ensembles, whose members may differ in input and d_b.
- seeds: one dict per member, {stream: int}; E = len(seeds). Streams (STREAMS): 'init' (network parameters), 'head'
  (the DeepONet head of C-DON), 'fourier' (the Fourier matrix B of a Fourier trunk), 'aux' (the random observable)
  and 'trunk_tf_w' (the generator of the log-uniform trunk weights). Each seed is used as given:
  torch.Generator().manual_seed(seed).
- target_ranges: (smin, smax) of the standardized training targets, shared or one pair per member; the circuit models
  centre their observable on it (circuits.observable_range). Not used by DeepONet and C-DON.
- dtype: torch.float64 or torch.float32 (or their names); device: where the members live (they are drawn on the CPU).

decay_mask(model) gives the weight-decay mask by parameter name, param_count / trainable_count the per-member counts,
and architecture(task, model, hyperparameters, encoder=...) the record build resolves, without drawing a member.
"""
import numbers
from collections import namedtuple

import torch

from src import budget as B
from src.circuits import CENTRES, PHASE_INITS, observable_range
from src.controls import EncoderDeepONet, EncoderIsospectral
from src.deeponet import DeepONet
from src.geoqno import GeoQNO, encoder_dims
from src.ladder import (CircuitBranchClassicalTrunk, ClassicalBranchCircuitTrunk, ClassicalBranchClassicalTrunk,
                        fix_encoding, random_diagonal)
from src.tf_quanonet import TFQuanONet, loguniform_trunk_weights, scale_ansatz

MODELS = ('deeponet', 'tf_quanonet', 'geoqno', 'c_don', 'c_iso', 'classical_branch_classical_trunk',
          'classical_branch_circuit_trunk', 'circuit_branch_classical_trunk', 'fixed_frequencies',
          'random_observable')
TRAINING_KEYS = ('lr', 'wd')
_QNO = ('input', 'd_b', 'lambda0', 'ham_width')
REQUIRED = {
    'deeponet': ('input', 'trunk', 'depth', 'latent', 'activation'),
    'tf_quanonet': _QNO + ('phase_init',),
    'geoqno': ('input', 'enc_depth', 'K', 'd_t', 'lambda0', 'phase_init', 'ham_width'),
    'c_don': ('trunk', 'depth', 'latent', 'activation'),
    'c_iso': ('lambda0', 'phase_init', 'ham_width'),
    'classical_branch_classical_trunk': ('input', 'm_f', 'sigma_f', 'depth', 'n_gen', 'ham_width', 'activation'),
    'classical_branch_circuit_trunk': ('input', 'd_t', 'lambda0', 'phase_init', 'depth', 'n_gen', 'ham_width',
                                       'activation'),
    'circuit_branch_classical_trunk': ('input', 'd_b', 'lambda0', 'phase_init', 'm_f', 'sigma_f', 'depth',
                                       'ham_width', 'activation'),
    'fixed_frequencies': _QNO,
    'random_observable': _QNO + ('phase_init',),
}
OPTIONAL = {
    'deeponet': ('m_f', 'sigma_f'),
    'tf_quanonet': ('observable_centre', 'ansatz_scale', 'trunk_tf_w_loguniform'),
    'geoqno': ('enc_width', 'activation', 'trunk_blocks'),
    'c_don': ('m_f', 'sigma_f'),
    'c_iso': ('trunk_blocks',),
    'fixed_frequencies': ('phase_init',),
}
STREAMS = ('init', 'head', 'fourier', 'aux', 'trunk_tf_w')
QNO_MODELS = ('tf_quanonet', 'fixed_frequencies', 'random_observable')
DENSE_MODELS = ('deeponet', 'c_don')
DTYPES = {'float64': torch.float64, 'float32': torch.float32}

Built = namedtuple('Built', ('model', 'archs', 'param_count', 'trainable_count'))


def param_count(model):
    """Registered parameters of one member."""
    return int(sum(p[0].numel() for p in model.parameters()))


def trainable_count(model):
    """Parameters of one member that train (requires_grad)."""
    return int(sum(p[0].numel() for p in model.parameters() if p.requires_grad))


def decay_mask(model):
    """{parameter name: True when AdamW weight decay acts on it} (the model's decays rule; all True without one)."""
    decays = getattr(model, 'decays', None)
    return {name: True if decays is None else bool(decays(name)) for name, _ in model.named_parameters()}


def _dtype(dtype):
    if isinstance(dtype, str):
        if dtype not in DTYPES:
            raise ValueError(f'dtype {dtype!r}: use one of {tuple(DTYPES)}')
        return DTYPES[dtype]
    if dtype not in DTYPES.values():
        raise ValueError(f'dtype {dtype!r}: use torch.float64 or torch.float32')
    return dtype


def _is_int(v):
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _seeds(seeds):
    out = []
    for s in seeds:
        if not isinstance(s, dict) or any(k not in STREAMS or not _is_int(v) for k, v in s.items()):
            raise ValueError(f'a member seed is {{stream: int}} with streams from {STREAMS}, got {s!r}')
        out.append({k: int(v) for k, v in s.items()})
    if not out:
        raise ValueError('at least one member (one seed dict per member)')
    return out


def _stream(seeds, name):
    missing = [e for e, s in enumerate(seeds) if name not in s]
    if missing:
        raise ValueError(f'members {missing} have no {name!r} seed')
    return [s[name] for s in seeds]


def _members(hyperparameters, E):
    if isinstance(hyperparameters, dict):
        return [dict(hyperparameters) for _ in range(E)]
    hps = [dict(h) for h in hyperparameters]
    if len(hps) != E:
        raise ValueError(f'{len(hps)} hyperparameter dicts for {E} members')
    return hps


def _check_keys(model, hp):
    allowed = set(REQUIRED[model]) | set(OPTIONAL.get(model, ())) | set(TRAINING_KEYS)
    unknown = sorted(k for k in hp if k not in allowed)
    missing = [k for k in REQUIRED[model] if k not in hp]
    if unknown or missing:
        raise ValueError(f'{model}: unknown hyperparameters {unknown}, missing {missing}')
    if 'phase_init' in hp and hp['phase_init'] not in PHASE_INITS:
        raise ValueError(f'phase_init {hp["phase_init"]!r}: use one of {PHASE_INITS}')
    if hp.get('observable_centre', 'range') not in CENTRES:
        raise ValueError(f'observable_centre {hp["observable_centre"]!r}: use one of {CENTRES}')


def _ranges(target_ranges, E):
    if target_ranges is None:
        raise ValueError('circuit models need target_ranges: (smin, smax) of the standardized training targets')
    tr = list(target_ranges)
    if len(tr) == 2 and all(isinstance(v, numbers.Real) for v in tr):
        return [(float(tr[0]), float(tr[1]))] * E
    if len(tr) != E:
        raise ValueError(f'{len(tr)} target ranges for {E} members')
    return [(float(a), float(b)) for a, b in tr]


def _encoder_arch(task, model, encoder):
    """GeoQNO's encoder record for c_don and c_iso (encoder= the GeoQNO hyperparameters); None for other models."""
    if model in ('c_don', 'c_iso'):
        if encoder is None:
            raise ValueError(f'{model} takes GeoQNO\'s encoder: pass encoder= the GeoQNO hyperparameters of {task}')
        return B.geoqno_arch(task, encoder)
    if encoder is not None:
        raise ValueError('encoder= is for c_don and c_iso only')
    return None


def _arch(task, model, hp, encoder):
    arch = _fitted_arch(task, model, hp, encoder)
    return B.set_trunk_blocks(arch, hp['trunk_blocks']) if 'trunk_blocks' in hp else arch


def _fitted_arch(task, model, hp, encoder):
    if model == 'deeponet':
        return B.deeponet_arch(task, hp)
    if model in QNO_MODELS:
        return B.tf_quanonet_arch(task, hp)
    if model == 'geoqno':
        return B.geoqno_arch(task, hp)
    if model == 'c_don':
        return B.c_don_arch(task, hp, encoder)
    if model == 'c_iso':
        return B.c_iso_arch(task, encoder)
    return getattr(B, f'{model}_arch')(task, hp)


def _circuit_lists(hps, ranges):
    """Per-member lambda0, phase init and observable range of the circuit models."""
    lam = [float(hp['lambda0']) if 'lambda0' in hp else None for hp in hps]
    phase = [hp.get('phase_init') for hp in hps]
    ham = [observable_range(r[0], r[1], hp['ham_width'], hp.get('observable_centre', 'range'))
           for hp, r in zip(hps, ranges)]
    return lam, phase, ham


def _build_net(model, archs, hps, seeds, ranges, dtype, device):
    a = archs[0]
    init = _stream(seeds, 'init')
    if model == 'deeponet':
        return DeepONet(a['m_in'], a['d_in'], a['depth'], a['width'], a['latent'], a['activation'], init,
                        d_y=a['d_y'], fourier=a['fourier'],
                        fourier_seeds=_stream(seeds, 'fourier') if a['fourier'] else None, dtype=dtype, device=device)
    if model == 'c_don':
        return EncoderDeepONet(encoder_dims(a['m_in'], a['K'], a['enc_depth'], a['enc_width']), a['enc_activation'],
                               a['depth'], a['width'], a['latent'], a['d_in'], a['activation'], init,
                               _stream(seeds, 'head'), d_y=a['d_y'], fourier=a['fourier'],
                               fourier_seeds=_stream(seeds, 'fourier') if a['fourier'] else None, dtype=dtype,
                               device=device)
    lam, phase, ham = _circuit_lists(hps, ranges)
    if model in QNO_MODELS:
        if model == 'fixed_frequencies':
            phase = ['zero'] * len(hps)
        net = TFQuanONet([x['m_in'] for x in archs], [x['d_b'] for x in archs], lam, phase, ham, init,
                         d_y=a['d_y'], n_blocks=a['n_blocks'], dtype=dtype, device=device)
        for e, hp in enumerate(hps):
            if 'ansatz_scale' in hp:
                scale_ansatz(net, e, hp['ansatz_scale'])
            if 'trunk_tf_w_loguniform' in hp:
                if 'trunk_tf_w' not in seeds[e]:
                    raise ValueError(f'member {e}: trunk_tf_w_loguniform draws from a trunk_tf_w seed, none given')
                low, high = hp['trunk_tf_w_loguniform']
                loguniform_trunk_weights(net, e, low, high, seeds[e]['trunk_tf_w'])
        if model == 'fixed_frequencies':
            fix_encoding(net)
        elif model == 'random_observable':
            for e, s in enumerate(_stream(seeds, 'aux')):
                random_diagonal(net, e, s)
        return net
    kw = dict(dtype=dtype, device=device)
    if model == 'geoqno':
        return GeoQNO(a['enc_depth'], a['enc_width'], a['K'], a['m_in'], a['activation'], init, d_t=a['d_t'],
                      d_b=a['d_b'], lambda0s=lam, phase_inits=phase, ham_bounds=ham, d_y=a['d_y'], **kw)
    if model == 'c_iso':
        return EncoderIsospectral(a['m_in'], a['enc_width'], a['K'], a['activation'], init, d_t=a['d_t'],
                                  lambda0s=lam, phase_inits=phase, ham_bounds=ham, d_y=a['d_y'], **kw)
    if model == 'classical_branch_classical_trunk':
        return ClassicalBranchClassicalTrunk(a['depth'], a['width'], a['n_gen'], a['m_in'], a['m_f'], a['sigma_f'],
                                             a['activation'], init, _stream(seeds, 'fourier'), ham_bounds=ham,
                                             d_y=a['d_y'], **kw)
    if model == 'classical_branch_circuit_trunk':
        return ClassicalBranchCircuitTrunk(a['depth'], a['width'], a['n_gen'], a['m_in'], a['activation'], init,
                                           d_t=a['d_t'], lambda0s=lam, phase_inits=phase, ham_bounds=ham,
                                           d_y=a['d_y'], **kw)
    return CircuitBranchClassicalTrunk(a['depth'], a['width'], a['m_f'], a['sigma_f'], a['activation'], init,
                                       _stream(seeds, 'fourier'), d_b=a['d_b'], m_in=a['m_in'], lambda0s=lam,
                                       phase_inits=phase, ham_bounds=ham, d_y=a['d_y'], **kw)


def architecture(task, model, hyperparameters, *, encoder=None):
    """The architecture record build resolves for one member with these hyperparameters, without drawing it
    (budget.py; ValueError when no size fits). encoder= the GeoQNO hyperparameters, for c_don and c_iso."""
    B.check_task(task)
    if model not in MODELS:
        raise ValueError(f'model {model!r}: use one of {MODELS}')
    hp = dict(hyperparameters)
    _check_keys(model, hp)
    return _arch(task, model, hp, _encoder_arch(task, model, encoder))


def build(task, model, hyperparameters, seeds, target_ranges=None, *, encoder=None, dtype=torch.float64,
          device='cpu'):
    """The E-member `model` on `task` (module docstring) -> Built(model, archs, param_count, trainable_count)."""
    B.check_task(task)
    if model not in MODELS:
        raise ValueError(f'model {model!r}: use one of {MODELS}')
    dtype = _dtype(dtype)
    seeds = _seeds(seeds)
    E = len(seeds)
    hps = _members(hyperparameters, E)
    for hp in hps:
        _check_keys(model, hp)
    encoder = _encoder_arch(task, model, encoder)
    archs = [_arch(task, model, hp, encoder) for hp in hps]
    if model not in QNO_MODELS and any(a != archs[0] for a in archs[1:]):
        raise ValueError(f'the members of one {model} ensemble resolve to different architectures')
    ranges = None if model in DENSE_MODELS else _ranges(target_ranges, E)
    net = _build_net(model, archs, hps, seeds, ranges, dtype, device)
    count = param_count(net)
    if count != archs[0]['count']:
        raise RuntimeError(f'{model}: built {count} parameters per member, the architecture says {archs[0]["count"]}')
    return Built(net, archs, count, trainable_count(net))
