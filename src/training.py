"""Training and evaluation of the operator networks of the paper.

Ensembles. A model holds E members of one architecture that train in lock step on their own data. Every parameter
and buffer carries the member on its leading dimension; forward(x, y) maps branch inputs x (B, m) or (E, B, m) and
trunk inputs y (B, d) or (E, B, d) to standardized predictions (E, B). Members never interact: the loss is a sum of
member terms and the optimizer is elementwise. A model may define decays(name) -> bool, the weight-decay mask by
parameter name (default: decay everywhere), and member_state(k), the weights of member k (default: row k of every
state_dict entry). Parameters with requires_grad False get no gradient and are skipped by the optimizer, weight decay
included.

Data. Member e learns from the (function, query point) pairs of its bundle (build_pair_data): the first n training
functions with their stored query points in stored order, function by function, and the targets standardized with
the mean and SD (ddof 0) of all n training fields. Its preprocessing object gives the branch input (branch(u)) and the
trunk input (trunk(y)). Validation uses every grid point of the validation functions. Branch and trunk inputs are
zero-padded to the widest member (PairData).

Training (train_ensemble). A step draws a batch of pairs per member from the member's own sampler (seeded random
permutations of its pairs; a batch may continue into the next permutation). The loss is the sum over members of each
member's mean squared error in standardized units, and EnsembleAdamW updates every member with its own learning rate
and weight decay times the schedule factor: a linear warm-up over round(0.02 S) steps, then a cosine to 0.01 at the
last of the S steps. Every eval_every steps and at the last step the pooled relative L2 error on the validation split
is computed in physical units, in the training dtype; each member keeps the parameters of its lowest finite error
(strict improvement, so a tie keeps the earlier step) and gets them back at the end. A member whose error turns
non-finite after a finite one has diverged and keeps training; a member whose error is never finite has failed and
keeps its last weights.

Evaluation (fit). Reported errors are float64: the restored model is copied to float64 (parameters and buffers keep
their training-dtype rounding) and scored on float64 data, and the float64 error of the last-step weights is taken
just before the restore. predict_physical gives float64 predictions in physical units on any split, whole functions at
a time, and pooled_rel_l2 the pooled relative L2 error of such predictions.

Training changes (Section IV-A). The trainer takes one final schedule factor per member, learning-rate multipliers per
parameter or per group of parameter elements (group_lr_mult) and one Adam eps per member. At their default values the
updates are those of the plain trainer bit for bit.

The arithmetic is written out operation by operation, so a run is deterministic on a CPU with one thread
(torch.set_num_threads(1)) and the library versions of requirements.txt. Batch and chunk sizes are part of the
computation: the same pairs evaluated in a call of another size can differ in the last bit.
"""
import copy
import math
from dataclasses import dataclass

import numpy as np
import torch

CHUNK_PAIRS = 40000      # pairs per validation call (divided among the members) and per prediction call
DTYPES = {'float32': torch.float32, 'float64': torch.float64}


@dataclass
class TrainConfig:
    """The training protocol; the defaults are the paper's (configs/paper.json, section 'training')."""
    steps: int = 90000
    batch: int = 1024                      # training pairs per member and step
    eval_every: int = 1500
    warmup_frac: float = 0.02
    final_factor: float = 0.01
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    train_dtype: str = 'float32'
    eval_chunk_pairs: int = CHUNK_PAIRS

    def __post_init__(self):
        if self.train_dtype not in DTYPES:
            raise ValueError(f'train_dtype {self.train_dtype!r}: use one of {tuple(DTYPES)}')
        if min(self.steps, self.batch, self.eval_every, self.eval_chunk_pairs) < 1:
            raise ValueError('steps, batch, eval_every and eval_chunk_pairs must be positive')

    @classmethod
    def from_json(cls, training):
        """The config of a 'training' section such as that of configs/paper.json (errors are evaluated in float64)."""
        if training.get('eval_dtype', 'float64') != 'float64':
            raise ValueError('errors are evaluated in float64')
        return cls(steps=int(training['steps']), batch=int(training['batch_pairs']),
                   eval_every=int(training['eval_every']), warmup_frac=float(training['warmup_fraction']),
                   final_factor=float(training['final_lr_factor']),
                   betas=tuple(float(b) for b in training['adam_betas']), eps=float(training['adam_eps']),
                   train_dtype=str(training['train_dtype']))


# ----------------------------------------------------------------------------- schedule and optimizer

def lr_factor(t, total, warmup_frac=0.02, final=0.01):
    """Learning-rate factor of update t (0-based) of total: a linear warm-up from 1/W to 1 over the first
    W = max(1, round(warmup_frac * total)) updates (Python round), then a cosine from 1 at t = W to final at
    t = total - 1, in Python floats."""
    if not 0 <= t < total:
        raise ValueError(f'step {t} outside 0..{total - 1}')
    W = max(1, round(warmup_frac * total))
    if t < W:
        return (t + 1) / W
    span = total - 1 - W
    p = 1.0 if span <= 0 else (t - W) / span
    return final + (1.0 - final) * 0.5 * (1.0 + math.cos(math.pi * p))


def member_lr_factors(t, total, finals, warmup_frac=0.02):
    """One factor per member as a float64 tensor: lr_factor with each member's own final factor."""
    return torch.tensor([lr_factor(t, total, warmup_frac, float(f)) for f in finals], dtype=torch.float64)


class EnsembleAdamW:
    """AdamW with one learning rate and one weight decay per member.

    The update of torch.optim.AdamW (single-tensor path), written out so that its arithmetic is fixed: with lr the
    member's rate times the schedule factor (float64, then cast to the parameter dtype),
        param *= 1 - lr * wd                                (decoupled decay; only where decay_mask is True)
        m = lerp(m, g, 1 - beta1);  v = beta2 v + (1 - beta2) g^2
        param -= (lr / (1 - beta1^t)) * m / (sqrt(v) / sqrt(1 - beta2^t) + eps).
    Parameters carry the member on dim 0; lr and weight_decay are (E,) and broadcast over the other dimensions.
    Options: lr_mult, one entry per parameter (None, or a number or tensor that broadcasts to the parameter), multiplies
    the learning rate element by element, in the update and in the decay (a zero leaves the element unchanged); eps may
    be one number or one per member; step(factor) takes one factor or a float64 tensor of one factor per member.
    """

    def __init__(self, params, lr, weight_decay, betas=(0.9, 0.999), eps=1e-8, decay_mask=None, lr_mult=None):
        self.params = [p for p in params]
        lr = torch.as_tensor(lr, dtype=torch.float64).reshape(-1)
        wd = torch.as_tensor(weight_decay, dtype=torch.float64).reshape(-1)
        E = lr.shape[0]
        if wd.shape[0] != E or any(p.shape[0] != E for p in self.params):
            raise ValueError(f'lr {tuple(lr.shape)}, weight_decay {tuple(wd.shape)} and every parameter must have '
                             f'the same leading ensemble dimension')
        self.decay_mask = [True] * len(self.params) if decay_mask is None else [bool(d) for d in decay_mask]
        if len(self.decay_mask) != len(self.params):
            raise ValueError(f'decay_mask has {len(self.decay_mask)} entries for {len(self.params)} parameters')
        mult = [None] * len(self.params) if lr_mult is None else list(lr_mult)
        if len(mult) != len(self.params):
            raise ValueError(f'lr_mult has {len(mult)} entries for {len(self.params)} parameters')
        self.lr_mult = []
        for p, m in zip(self.params, mult):
            if m is not None:
                m = torch.as_tensor(m, dtype=p.dtype, device=p.device)
                try:
                    ok = torch.broadcast_shapes(m.shape, p.shape) == p.shape
                except RuntimeError:
                    ok = False
                if not ok:
                    raise ValueError(f'multiplier of shape {tuple(m.shape)} does not broadcast to its parameter '
                                     f'{tuple(p.shape)}')
            self.lr_mult.append(m)
        if not isinstance(eps, (int, float)):
            eps = torch.as_tensor(eps, dtype=torch.float64).reshape(-1)
            if eps.shape[0] != E:
                raise ValueError(f'eps has {eps.shape[0]} entries for {E} members')
        self.lr, self.wd, self.betas, self.eps, self.t = lr, wd, tuple(betas), eps, 0
        self.state = [(torch.zeros_like(p), torch.zeros_like(p)) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, factor=1.0):
        self.t += 1
        b1, b2 = self.betas
        bc1, bc2_sqrt = 1.0 - b1 ** self.t, math.sqrt(1.0 - b2 ** self.t)
        for p, (m, v), decay, mult in zip(self.params, self.state, self.decay_mask, self.lr_mult):
            g = p.grad
            if g is None:
                continue
            shape = (-1,) + (1,) * (p.dim() - 1)
            lr = (self.lr * factor).to(device=p.device, dtype=p.dtype).view(shape)
            if mult is not None:
                lr = lr * mult
            if decay:
                p.mul_(1 - lr * self.wd.to(device=p.device, dtype=p.dtype).view(shape))
            m.lerp_(g, 1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            eps = self.eps if isinstance(self.eps, (int, float)) else \
                self.eps.to(device=p.device, dtype=p.dtype).view(shape)
            denom = (v.sqrt() / bc2_sqrt).add_(eps)
            p.sub_((lr / bc1) * (m / denom))


def group_lr_mult(model, groups, member_mults):
    """Learning-rate multipliers {parameter name: tensor of the parameter's shape} from per-member group multipliers.

    groups: {group: (parameter name, mask)}, the mask a bool tensor of the parameter's shape selecting the group's
    elements, or None for the whole parameter (groups should not overlap); member_mults: one {group: multiplier} per
    member, a missing group keeping 1. Parameters whose multipliers are all 1 are left out; None when nothing changes.
    """
    params = dict(model.named_parameters())
    member_mults = [dict(d) for d in member_mults]
    bad = sorted({g for d in member_mults for g in d if g not in groups})
    if bad:
        raise ValueError(f'unknown group {bad}: use {list(groups)}')
    for g, (name, _) in groups.items():
        if name not in params:
            raise ValueError(f'group {g!r}: {name!r} is not a parameter of the model')
        if params[name].shape[0] != len(member_mults):
            raise ValueError(f'{len(member_mults)} multiplier sets for {params[name].shape[0]} members')
    if all(float(v) == 1.0 for d in member_mults for v in d.values()):
        return None
    out = {}
    with torch.no_grad():
        for g, (name, mask) in groups.items():
            p = params[name]
            col = torch.tensor([float(d.get(g, 1.0)) for d in member_mults], dtype=p.dtype, device=p.device)
            col = col.view((-1,) + (1,) * (p.dim() - 1))
            if mask is None:
                sel = torch.ones(p.shape, dtype=torch.bool, device=p.device)
            else:
                sel = torch.as_tensor(mask, dtype=torch.bool, device=p.device)
                if sel.shape != p.shape:
                    raise ValueError(f'group {g!r}: mask {tuple(sel.shape)} is not the shape of {name} '
                                     f'{tuple(p.shape)}')
            cur = out.get(name, torch.ones(p.shape, dtype=p.dtype, device=p.device))
            out[name] = torch.where(sel, col, cur)
    return {k: v for k, v in out.items() if bool((v != 1).any())} or None


# ----------------------------------------------------------------------------- pair sampling and data

class PairSampler:
    """Positions 0..N-1 of one member's training pairs in random permutations (numpy default_rng(seed)); a batch that
    runs past the end of a permutation continues in a newly drawn one."""

    def __init__(self, N, seed):
        self.N, self.rng = int(N), np.random.default_rng(int(seed))
        self.perm, self.pos = self.rng.permutation(self.N), 0

    def next(self, B):
        out, need = [], int(B)
        while need > 0:
            take = min(need, self.N - self.pos)
            out.append(self.perm[self.pos:self.pos + take])
            self.pos += take
            need -= take
            if self.pos == self.N:
                self.perm, self.pos = self.rng.permutation(self.N), 0
        return np.concatenate(out)


def _pad(a, width):
    a = np.asarray(a, dtype=np.float64)
    return a if a.shape[1] == width else np.pad(a, ((0, 0), (0, width - a.shape[1])))


class PairData:
    """Training and validation pairs of an ensemble, member e on row e, in one dtype and device.

    Per member (lists of length E): x_train (n_fn, m_e) branch inputs of the training functions, f_train (N,) the
    function of each training pair, y_train (N, d) trunk inputs, s_train (N,) physical targets; x_val, f_val, y_val,
    s_val the same for the validation pairs; mu, sigma the target statistics. Stored: x_train, x_val zero-padded to
    the widest member, the standardized targets t_train = (s - mu) / sigma (computed in float64), s_val, mu and sigma,
    all cast to dtype. Members must have equal numbers of training functions, training pairs and validation pairs.
    """

    def __init__(self, x_train, f_train, y_train, s_train, x_val, f_val, y_val, s_val, mu, sigma,
                 dtype=torch.float64, device='cpu'):
        E = len(x_train)
        if E < 1 or any(len(a) != E for a in (f_train, y_train, s_train, x_val, f_val, y_val, s_val, mu, sigma)):
            raise ValueError('every per-member list needs one entry per member (at least one member)')
        for name, arrs in (('training pairs', f_train), ('validation pairs', f_val), ('training functions', x_train)):
            if len({len(a) for a in arrs}) != 1:
                raise ValueError(f'members must have equal numbers of {name}: {[len(a) for a in arrs]}')
        widths = [np.asarray(x).shape[1] for x in x_train]
        m_max = max(widths)
        kw = dict(dtype=dtype, device=device)
        t_train = [(np.asarray(s_train[e], dtype=np.float64) - float(mu[e])) / float(sigma[e]) for e in range(E)]
        self.E, self.widths, self.m_max = E, widths, m_max
        self.x_train = torch.as_tensor(np.stack([_pad(x, m_max) for x in x_train]), **kw)
        self.f_train = torch.as_tensor(np.stack(f_train), dtype=torch.long, device=device)
        self.y_train = torch.as_tensor(np.stack(y_train), **kw)
        self.t_train = torch.as_tensor(np.stack(t_train), **kw)
        self.x_val = torch.as_tensor(np.stack([_pad(x, m_max) for x in x_val]), **kw)
        self.f_val = torch.as_tensor(np.stack(f_val), dtype=torch.long, device=device)
        self.y_val = torch.as_tensor(np.stack(y_val), **kw)
        self.s_val = torch.as_tensor(np.stack([np.asarray(s, dtype=np.float64) for s in s_val]), **kw)
        self.mu = torch.as_tensor(np.asarray([float(v) for v in mu], dtype=np.float64), **kw)
        self.sigma = torch.as_tensor(np.asarray([float(v) for v in sigma], dtype=np.float64), **kw)
        self.n_train, self.n_val = self.f_train.shape[1], self.f_val.shape[1]


def build_pair_data(bundles, preprocs, dtype=torch.float64, device='cpu'):
    """PairData of members (bundles[e], preprocs[e]).

    A bundle is the training data of one draw, a mapping with 'u_fit' (n, m) and 's_fit' (n, n_q) the inputs and grid
    fields of the first n training functions, 'qidx' (n, p) the grid points observed for each of them (in stored
    order), 'u_sel' and 's_sel' the validation functions on the whole grid, 'y' (n_q, d) the trunk coordinates and
    'stats' with the target statistics 'mu' and 'sigma' (mean and SD, ddof 0, of all of s_fit). A preprocessing object
    has branch(u) -> (n_fn, m) branch inputs and trunk(y) -> (n_q, d) trunk inputs (float64 arrays). Training pairs:
    each training function with each of its observed points, in stored order; validation pairs: every validation
    function with every grid point; trunk inputs zero-padded to the widest member.
    """
    bundles, preprocs = list(bundles), list(preprocs)
    if not bundles or len(bundles) != len(preprocs):
        raise ValueError(f'one bundle and one preprocessing object per member ({len(bundles)}, {len(preprocs)})')
    xs, fs, ys, ss, xv, fv, yv, sv, mus, sds = ([] for _ in range(10))
    for b, pp in zip(bundles, preprocs):
        q = np.asarray(b['qidx'])
        f, j = np.repeat(np.arange(q.shape[0]), q.shape[1]), q.reshape(-1)
        n_val, n_q = np.asarray(b['s_sel']).shape
        f_v, j_v = np.repeat(np.arange(n_val), n_q), np.tile(np.arange(n_q), n_val)
        tr = pp.trunk(b['y'])
        if np.ndim(tr) != 2:
            raise ValueError(f'trunk(y) must give one row per grid point, got shape {np.shape(tr)}')
        xs.append(pp.branch(b['u_fit']))
        xv.append(pp.branch(b['u_sel']))
        fs.append(f)
        fv.append(f_v)
        ys.append(tr[j])
        yv.append(tr[j_v])
        ss.append(np.asarray(b['s_fit'], dtype=np.float64)[f, j])
        sv.append(np.asarray(b['s_sel'], dtype=np.float64).reshape(-1))
        mus.append(float(b['stats']['mu']))
        sds.append(float(b['stats']['sigma']))
    w = max(y.shape[1] for y in ys)

    def pad(a):
        return a if a.shape[1] == w else np.pad(a, ((0, 0), (0, w - a.shape[1])))
    return PairData(xs, fs, [pad(y) for y in ys], ss, xv, fv, [pad(y) for y in yv], sv, mus, sds, dtype, device)


# ----------------------------------------------------------------------------- validation error

@torch.no_grad()
def predict_validation(model, data, chunk_pairs=CHUNK_PAIRS):
    """Standardized predictions (E, n_val) on the validation pairs, in the data's dtype, in calls of
    max(1, chunk_pairs // E) pairs per member."""
    E, n_val = data.E, data.n_val
    rows = torch.arange(E, device=data.f_train.device)[:, None]
    step = max(1, chunk_pairs // E)
    out = torch.empty(E, n_val, dtype=data.s_val.dtype, device=data.s_val.device)
    for c0 in range(0, n_val, step):
        c1 = min(n_val, c0 + step)
        f = data.f_val[:, c0:c1]
        out[:, c0:c1] = model(data.x_val[rows, f], data.y_val[:, c0:c1])
    return out


def validation_errors(pred_std, data):
    """Pooled relative L2 error ||s_hat - s|| / ||s|| per member in physical units (s_hat = pred * sigma + mu), in the
    data's dtype; numpy (E,)."""
    pred_std = torch.as_tensor(pred_std)
    out = []
    for e in range(pred_std.shape[0]):
        p = pred_std[e].to(data.s_val.dtype) * data.sigma[e] + data.mu[e]
        s = data.s_val[e]
        out.append(float(torch.linalg.vector_norm(p - s) / torch.linalg.vector_norm(s)))
    return np.array(out)


def as_float64(model):
    """A float64 copy of the model: parameters and buffers cast with their training-dtype rounding (nothing is
    recomputed); the model itself is not changed."""
    return copy.deepcopy(model).double()


def _array(v):
    v = v.detach().cpu()
    v = v.double() if v.is_floating_point() else v
    return v.numpy().copy()


def member_state(model, k):
    """The weights of member k as numpy arrays (floating values in float64): model.member_state(k) if the model
    defines it, otherwise row k (kept as a leading dimension of 1) of every state_dict entry."""
    if callable(getattr(model, 'member_state', None)):
        return model.member_state(k)
    return {name: _array(v[k:k + 1]) for name, v in model.state_dict().items()}


# ----------------------------------------------------------------------------- training

def train_ensemble(model, data, lr, weight_decay, batch_seeds, config=None, *, final_factors=None,
                   lr_mult=None, adam_eps=None, final_eval=None, log=None):
    """Train all members for config.steps steps and restore each member's best checkpoint (module docstring).

    lr, weight_decay: one value per member; batch_seeds: one sampler seed per member. Options of the training changes:
    final_factors, one final schedule factor per member (default config.final_factor for all); lr_mult, {parameter
    name: number or tensor broadcasting to the parameter} learning-rate multipliers (see group_lr_mult); adam_eps, one
    Adam eps per member (default config.eps). final_eval(model), if given, is called once after the last step, before
    the restore, and its value is returned as 'final_eval'. log(message), if given, receives one line per evaluation.

    Returns {'history_step', 'history_err' (one list of E training-dtype validation errors per evaluation),
    'best_err', 'best_step' (0 if never finite), 'final_err', 'failed', 'diverged_at_step' (first evaluation with a
    non-finite error after a finite one, or None), 'final_eval', 'steps'}. config defaults to TrainConfig().
    """
    config = TrainConfig() if config is None else config
    E = data.E
    if len(batch_seeds) != E or getattr(model, 'E', E) != E:
        raise ValueError(f'model, data and batch_seeds must have the same ensemble size ({E})')
    params = dict(model.named_parameters())
    lr_mult = dict(lr_mult or {})
    bad = [k for k in lr_mult if k not in params]
    if bad:
        raise ValueError(f'lr_mult: {bad} is not a parameter of the model ({list(params)})')
    finals = None if final_factors is None else [float(f) for f in final_factors]
    if finals is not None and len(finals) != E:
        raise ValueError(f'{len(finals)} final factors for {E} members')
    decays = getattr(model, 'decays', None)
    opt = EnsembleAdamW(list(params.values()), lr=lr, weight_decay=weight_decay, betas=config.betas,
                        eps=config.eps if adam_eps is None else adam_eps,
                        decay_mask=None if decays is None else [decays(k) for k in params],
                        lr_mult=[lr_mult.get(k) for k in params] if lr_mult else None)
    samplers = [PairSampler(data.n_train, s) for s in batch_seeds]
    best_state = {k: v.detach().clone() for k, v in params.items()}
    best_err = np.full(E, np.nan)
    best_step = np.zeros(E, dtype=int)
    diverged_at = [None] * E
    rows = torch.arange(E, device=data.f_train.device)[:, None]
    hist_err, hist_step = [], []
    for t in range(config.steps):
        idx = torch.as_tensor(np.stack([s.next(config.batch) for s in samplers]), device=data.f_train.device)
        f = torch.gather(data.f_train, 1, idx)
        pred = model(data.x_train[rows, f], data.y_train[rows, idx])
        loss = ((pred - data.t_train[rows, idx]) ** 2).mean(1).sum()
        opt.zero_grad()
        loss.backward()
        if finals is None:
            factor = lr_factor(t, config.steps, config.warmup_frac, config.final_factor)
        else:
            factor = member_lr_factors(t, config.steps, finals, config.warmup_frac)
        opt.step(factor=factor)
        if (t + 1) % config.eval_every == 0 or t + 1 == config.steps:
            err = validation_errors(predict_validation(model, data, config.eval_chunk_pairs), data)
            for e in np.nonzero(~np.isfinite(err) & np.isfinite(best_err))[0]:
                if diverged_at[e] is None:
                    diverged_at[e] = t + 1
            better = np.isfinite(err) & (np.isnan(best_err) | (err < best_err))
            if better.any():
                sel = torch.as_tensor(better, device=data.f_train.device)
                with torch.no_grad():
                    for k, v in params.items():
                        best_state[k][sel] = v.detach()[sel]
                best_err[better] = err[better]
                best_step[better] = t + 1
            hist_err.append(err.tolist())
            hist_step.append(t + 1)
            if log is not None:
                fin = err[np.isfinite(err)]
                log(f'step {t + 1}: validation error min {fin.min() if fin.size else math.nan:.4g} '
                    f'median {np.median(fin) if fin.size else math.nan:.4g}')
    final_extra = final_eval(model) if final_eval is not None else None
    failed = np.isnan(best_err)
    keep = torch.as_tensor(~failed, device=data.f_train.device)
    with torch.no_grad():
        for k, v in params.items():
            v[keep] = best_state[k][keep]
    return {'history_step': hist_step, 'history_err': hist_err, 'best_err': best_err, 'best_step': best_step,
            'final_err': np.array(hist_err[-1]) if hist_err else np.full(E, np.nan), 'failed': failed.tolist(),
            'diverged_at_step': [None if d is None else int(d) for d in diverged_at], 'final_eval': final_extra,
            'steps': config.steps}


def fit(model, bundles, preprocs, lr, weight_decay, batch_seeds, config=None, *, device='cpu',
        final_factors=None, lr_mult=None, adam_eps=None, log=None):
    """Train an ensemble and evaluate it in float64. Member e uses bundles[e], preprocs[e], lr[e], weight_decay[e]
    and batch_seeds[e]; config (default TrainConfig()) and the options are those of train_ensemble.

    Returns one dict per member: 'val_err' (float64 validation error of the restored checkpoint, NaN for a failed
    member), 'select_err' (the training-dtype error that selected it), 'final_val_err' (float64 error of the last-step
    weights), 'best_step', 'best_step_last10pct', 'history_step', 'history_val_err' (training dtype),
    'diverged_at_step', 'failed', 'steps', 'val_pred' (float64 predictions of the restored model on the validation
    split in physical units, (n_val, n_q), None for a failed member), 'restored' and 'final' (member_state of the
    restored and last-step weights).
    """
    config = TrainConfig() if config is None else config
    bundles, preprocs = list(bundles), list(preprocs)
    if not (len(bundles) == len(preprocs) == len(lr) == len(weight_decay) == len(batch_seeds) >= 1):
        raise ValueError('one bundle, preprocessing object, lr, weight_decay and batch seed per member')
    dt = DTYPES[config.train_dtype]
    data = build_pair_data(bundles, preprocs, dt, device)
    data64 = data if dt == torch.float64 else build_pair_data(bundles, preprocs, torch.float64, device)

    def evaluate(mdl):
        m64 = mdl if dt == torch.float64 else as_float64(mdl)
        pred = predict_validation(m64, data64, config.eval_chunk_pairs)
        return validation_errors(pred, data64), pred

    def final_eval(mdl):
        return evaluate(mdl)[0], [member_state(mdl, k) for k in range(len(bundles))]
    lr = torch.tensor([float(v) for v in lr], dtype=torch.float64)
    wd = torch.tensor([float(v) for v in weight_decay], dtype=torch.float64)
    res = train_ensemble(model, data, lr, wd, [int(s) for s in batch_seeds], config, final_factors=final_factors,
                         lr_mult=lr_mult, adam_eps=adam_eps, final_eval=final_eval, log=log)
    sel, pred = evaluate(model)
    final_err, finals = res['final_eval']
    out = []
    for k, b in enumerate(bundles):
        failed = bool(res['failed'][k])
        best = int(res['best_step'][k])
        phys = pred[k].detach().cpu().double().numpy() * float(data64.sigma[k]) + float(data64.mu[k])
        out.append({'val_err': float('nan') if failed else float(sel[k]), 'select_err': float(res['best_err'][k]),
                    'final_val_err': float(final_err[k]), 'best_step': best,
                    'best_step_last10pct': (not failed) and best >= 0.9 * res['steps'],
                    'history_step': [int(t) for t in res['history_step']],
                    'history_val_err': [float(h[k]) for h in res['history_err']],
                    'diverged_at_step': res['diverged_at_step'][k], 'failed': failed, 'steps': int(res['steps']),
                    'val_pred': None if failed else phys.reshape(np.asarray(b['s_sel']).shape),
                    'restored': member_state(model, k), 'final': finals[k]})
    return out


# ----------------------------------------------------------------------------- prediction in physical units

def _per_member(value, E, what):
    values = list(value) if isinstance(value, (list, tuple)) else [value] * E
    if len(values) != E:
        raise ValueError(f'{len(values)} {what} for {E} members')
    return values


@torch.no_grad()
def predict_physical(model, preprocs, stats, u, y, chunk_pairs=CHUNK_PAIRS):
    """Float64 predictions in physical units, (E, n_fn, n_q), of every member on whole functions.

    preprocs: member e's preprocessing (or one object for all members); stats: member e's target statistics, a
    mapping with 'mu' and 'sigma' (or one for all); u: (n_fn, m) raw inputs, or a list with one such array per member
    (equal n_fn); y: (n_q, d) trunk coordinates of the grid. A model that is not float64 is scored on a float64 copy
    (as_float64). Functions go through the model in calls of max(1, chunk_pairs // n_q) functions, each with all n_q
    grid points; member inputs are zero-padded to the widest member.
    """
    E = int(getattr(model, 'E', 0)) or next(model.parameters()).shape[0]
    pps, sts = _per_member(preprocs, E, 'preprocessing objects'), _per_member(stats, E, 'target statistics')
    us = _per_member(u, E, 'input arrays')
    y = np.asarray(y, dtype=np.float64)
    n_q = y.shape[0]
    xs = [np.asarray(pp.branch(np.asarray(ue, dtype=np.float64)), dtype=np.float64) for pp, ue in zip(pps, us)]
    trs = [np.asarray(pp.trunk(y), dtype=np.float64) for pp in pps]
    n_fn = xs[0].shape[0]
    if any(x.shape[0] != n_fn for x in xs) or any(t.ndim != 2 or t.shape[0] != n_q for t in trs):
        raise ValueError('members need the same number of functions and one trunk row per grid point')
    X = np.stack([_pad(x, max(x.shape[1] for x in xs)) for x in xs])
    T = np.stack([_pad(t, max(t.shape[1] for t in trs)) for t in trs])
    first = next(model.parameters())
    m64 = model if first.dtype == torch.float64 else as_float64(model)
    out = np.empty((E, n_fn, n_q))
    step = max(1, int(chunk_pairs) // n_q)
    for f0 in range(0, n_fn, step):
        f1 = min(n_fn, f0 + step)
        xb = np.repeat(X[:, f0:f1], n_q, axis=1)
        yb = np.tile(T, (1, f1 - f0, 1))
        p = m64(torch.as_tensor(xb, device=first.device), torch.as_tensor(yb, device=first.device))
        out[:, f0:f1] = p.cpu().double().numpy().reshape(E, f1 - f0, n_q)
    sigma = np.array([float(s['sigma']) for s in sts])[:, None, None]
    mu = np.array([float(s['mu']) for s in sts])[:, None, None]
    return out * sigma + mu


def pooled_rel_l2(pred, true):
    """Pooled relative L2 error ||pred - true|| / ||true|| over all functions and grid points (float64 numpy)."""
    pred, true = np.asarray(pred, dtype=np.float64), np.asarray(true, dtype=np.float64)
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))
