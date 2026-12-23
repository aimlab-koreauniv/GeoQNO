"""Shared steps of the task scripts: tune a model, train it on draws, score trained members, compare two models.

Layout. Draws are read from data/<task>/draw<d>/ (made by data/<task>_generation.py); every step writes under
runs/<task>/<model>/ and never overwrites a file:
- tuning/point<k>.{npz,json} (one member per design point) and tuning/selected.json (the format of
  configs/<task>/<model>.json);
- draw<d>_init<i>.npz (weights of the restored and the last-step member, its preprocessing and target statistics) and
  draw<d>_init<i>.json (the run record: seeds, hyperparameters, architecture, parameter counts, validation errors,
  best step, wall time);
- draw<d>_init<i>.<split>.json (the error of the member on a held-out split) and runs/<task>/mean_predictor/
  draw<d>.<split>.json (the error of the mean of the training fields, the fallback of a failed run).

Protocol (configs/paper.json). Every member trains on the first 1,000 training functions of its draw for 90,000 steps
of 1,024 (function, query) pairs, in float32, with the validation error evaluated every 1,500 steps in the training
precision and the best checkpoint restored; the reported validation error of a member is that of the restored
checkpoint in float64. Members that share an architecture train together as one ensemble (TF-QuanONet ensembles may
mix architectures); the members never interact. The seeds of a member follow from (task, model, draw, init)
(src/seeds.py), so a member trained again gets the paper's initial parameters and pair order. The paper trained on a
GPU; bit-identical reruns need the same device, library versions, grouping of members and batch sizes.
"""
import argparse
import dataclasses
import json
import operator
import time
from pathlib import Path

import numpy as np
import torch

from src import models as M
from src import preprocessing as PP
from src import seeds as SD
from src import statistics as ST
from src import training as TR
from src import tuning as TU
from src.circuits import N_QUBITS
from src.geotech import draws as DR

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / 'configs'
DATA = REPO / 'data'
RUNS = REPO / 'runs'
PAPER = json.loads((CONFIGS / 'paper.json').read_text(encoding='ascii'))
TASKS = tuple(PAPER['tasks'])
MODELS = ('deeponet', 'tf_quanonet', 'geoqno', 'c_don', 'c_iso')
DIAGNOSIS = ('classical_branch_classical_trunk', 'classical_branch_circuit_trunk', 'circuit_branch_classical_trunk',
             'fixed_frequencies', 'random_observable')
CONTROLS = ('c_don', 'c_iso')
SET_DEPTH_MODELS = ('geoqno', 'c_iso')                      # models that Appendix D trains at another trunk depth
RELOAD_TOLERANCE = 1e-6          # relative difference allowed between a reloaded validation error and its record
N_FIT = PAPER['training_functions']
QNO_GROUPS = ('ansatz', 'tf_w_trunk', 'tf_w_branch', 'tf_b_trunk', 'tf_b_branch', 'bias')


# ------------------------------------------------------------------------------------------------ settings
def train_config(steps=None, batch=None, eval_every=None):
    """The paper's training protocol (configs/paper.json); steps, batch and eval_every may be lowered for quick
    checks of the scripts."""
    cfg = TR.TrainConfig.from_json(PAPER['training'])
    changes = {k: int(v) for k, v in (('steps', steps), ('batch', batch), ('eval_every', eval_every)) if v is not None}
    return dataclasses.replace(cfg, **changes)


def config_file(task, model):
    """The published configuration of a model: configs/<task>/<model>.json, the diagnosis models under
    configs/diagnosis/ (the random observable reuses the TF-QuanONet configuration)."""
    if task not in TASKS:
        raise ValueError(f'task {task!r}: use one of {TASKS}')
    if model == 'random_observable':
        return CONFIGS / 'infiltration' / 'tf_quanonet.json'
    if model in DIAGNOSIS:
        if task != 'infiltration':
            raise ValueError('the diagnosis models belong to the infiltration task')
        return CONFIGS / 'diagnosis' / f'{model}.json'
    if model not in MODELS:
        raise ValueError(f'model {model!r}: use one of {MODELS + DIAGNOSIS}')
    return CONFIGS / task / f'{model}.json'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    """Write obj as JSON; refuses to overwrite an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(obj, indent=1, default=_plain) + '\n')


def _plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(f'{type(v).__name__} is not JSON serializable')


def hyperparameters(task, model, path=None):
    """Hyperparameters of a model: those of `path` (a configuration file, e.g. runs/.../tuning/selected.json) or of
    the published configuration."""
    return dict(read_json(path or config_file(task, model))['hyperparameters'])


def encoder_hyperparameters(task, model, geoqno_path=None):
    """GeoQNO's hyperparameters for the same-encoder controls (their encoder is GeoQNO's), None for other models."""
    return hyperparameters(task, 'geoqno', geoqno_path) if model in CONTROLS else None


def input_rep(model, hp, encoder):
    return encoder['input'] if model in CONTROLS else hp['input']


def architecture(task, model, hp, encoder=None):
    """Architecture record of one member (budget.py), as models.build resolves it."""
    return M.architecture(task, model, hp, encoder=encoder)


def ensemble_groups(task, model, hps, encoder=None):
    """Member indices that can train as one ensemble: all members for the TF-QuanONet-based models, else the
    members of one architecture."""
    if model in M.QNO_MODELS:
        return [list(range(len(hps)))]
    groups = {}
    for e, hp in enumerate(hps):
        key = json.dumps(architecture(task, model, hp, encoder), sort_keys=True, default=str)
        groups.setdefault(key, []).append(e)
    return list(groups.values())


def qno_groups(model):
    """Parameter groups of a TF-QuanONet ensemble for per-group learning rates: the ansatz angles, the encoding
    weights and biases of the trunk and of the branch slots, and the output bias."""
    E, n_slots = model.tf_w.shape
    trunk = torch.arange(n_slots, device=model.tf_w.device)[None, :] < \
        torch.tensor([N_QUBITS * d for d in model.d_ts], device=model.tf_w.device)[:, None]
    return {'ansatz': ('ansatz', None), 'tf_w_trunk': ('tf_w', trunk), 'tf_w_branch': ('tf_w', ~trunk),
            'tf_b_trunk': ('tf_b', trunk), 'tf_b_branch': ('tf_b', ~trunk), 'bias': ('bias', None)}


# ------------------------------------------------------------------------------------------------ data
def draw_dir(task, draw, data_root=None):
    return Path(data_root or DATA / task) / f'draw{int(draw)}'


def load_bundles(task, draws, data_root=None, n=N_FIT):
    """{draw: training bundle} of the draws (first n training functions, the validation split)."""
    out = {}
    for d in sorted(set(int(d) for d in draws)):
        b = PP.load_bundle(draw_dir(task, d, data_root), n)
        if b['task'] != task:
            raise ValueError(f'{draw_dir(task, d, data_root)} holds a {b["task"]} draw, not {task}')
        out[d] = b
    return out


def member_name(draw, init):
    return f'draw{int(draw)}_init{init}'


def model_seeds(seeds):
    """The streams a model draws from (every stream but the pair sampler's 'batch')."""
    return {k: v for k, v in seeds.items() if k != 'batch'}


# ------------------------------------------------------------------------------------------------ training
def train_members(task, model, members, hps, bundles, out_dir, *, encoder=None, seeds=None, config=None,
                  device='cpu', final_factors=None, group_mults=None, names=None, extra=None, log=print):
    """Train members [(draw, init), ...] of `model` with hyperparameters hps (one dict, or one per member) on
    bundles {draw: bundle}, one ensemble per architecture group, and write the weights and run record of every
    member to out_dir. seeds: one {stream: seed} per member (default: the paper's seeds of (task, model, draw,
    init)); final_factors / group_mults: per-member final schedule factors and TF-QuanONet group learning-rate
    multipliers; names: file names of the members (default draw<d>_init<i>); extra: one dict per member stored in
    its record. Returns the records."""
    out_dir = Path(out_dir)
    E = len(members)
    hps = [dict(hps) for _ in range(E)] if isinstance(hps, dict) else [dict(h) for h in hps]
    if len(hps) != E:
        raise ValueError('one hyperparameter dict per member')
    seeds = [SD.member_seeds(task, model, d, i) for d, i in members] if seeds is None else [dict(s) for s in seeds]
    extra = [{} for _ in range(E)] if extra is None else list(extra)
    names = [member_name(d, i) for d, i in members] if names is None else [str(n) for n in names]
    if len(names) != E or len(set(names)) != E:
        raise ValueError('one unique name per member')
    for nm in names:
        for suffix in ('.npz', '.json'):
            if (out_dir / (nm + suffix)).exists():
                raise FileExistsError(f'{out_dir / (nm + suffix)} exists; runs are never overwritten')
    config = config or train_config()
    records = [None] * E
    for group in ensemble_groups(task, model, hps, encoder):
        gm = [members[e] for e in group]
        gb = [bundles[d] for d, _ in gm]
        ghp = [hps[e] for e in group]
        pps = [PP.Preproc(b, input_rep(model, hp, encoder)) for b, hp in zip(gb, ghp)]
        ranges = [(b['stats']['smin'], b['stats']['smax']) for b in gb]
        built = M.build(task, model, ghp, [model_seeds(seeds[e]) for e in group], ranges, encoder=encoder,
                        dtype=config.train_dtype, device=device)
        lr_mult = None
        if group_mults is not None:
            lr_mult = TR.group_lr_mult(built.model, qno_groups(built.model), [group_mults[e] for e in group])
        finals = None if final_factors is None else [final_factors[e] for e in group]
        t0 = time.perf_counter()
        res = TR.fit(built.model, gb, pps, [hp['lr'] for hp in ghp], [hp['wd'] for hp in ghp],
                     [seeds[e]['batch'] for e in group], config, device=device, final_factors=finals, lr_mult=lr_mult,
                     log=log)
        wall = (time.perf_counter() - t0) / len(group)
        for k, e in enumerate(group):
            d, i = members[e]
            r = res[k]
            meta = {'task': task, 'model': model, 'draw': int(d), 'init': i, 'n': int(gb[k]['n']),
                    'seeds': seeds[e], 'hyperparameters': hps[e], 'encoder': encoder, 'architecture': built.archs[k],
                    'param_count': int(built.param_count), 'trainable_count': int(built.trainable_count),
                    'train_dtype': config.train_dtype, 'device': str(device), 'ensemble_size': len(group),
                    'steps': int(r['steps']), 'batch_pairs': config.batch, 'eval_every': config.eval_every}
            meta.update(extra[e])
            record = dict(meta, val_err=r['val_err'], select_err=r['select_err'], final_val_err=r['final_val_err'],
                          best_step=r['best_step'], best_step_last10pct=r['best_step_last10pct'],
                          diverged_at_step=r['diverged_at_step'], failed=bool(r['failed']),
                          history_step=r['history_step'], history_val_err=r['history_val_err'],
                          wall_seconds_per_member=wall)
            save_member(out_dir / (names[e] + '.npz'), meta, pps[k].state(), gb[k]['stats'], r['restored'],
                        r['final'])
            write_json(out_dir / (names[e] + '.json'), record)
            records[e] = record
            if log:
                log(f'{task} {model} {names[e]}: validation error {r["val_err"]:.6g} (best step {r["best_step"]})')
    return records


def save_member(path, meta, prep_state, stats, restored, final):
    """Weights file of one member: meta (JSON), preprocessing state, target statistics, restored and last-step
    weights (float64). Refuses to overwrite."""
    arrays = {'meta': np.array(json.dumps(meta, default=_plain))}
    arrays.update({f'prep.{k}': np.asarray(v) for k, v in prep_state.items()})
    arrays.update({f'target.{k}': np.asarray(v) for k, v in stats.items()})
    arrays.update({f'restored.{k}': np.asarray(v) for k, v in restored.items()})
    if final is not None:
        arrays.update({f'final.{k}': np.asarray(v) for k, v in final.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'xb') as f:
        np.savez(f, **arrays)


def load_member(path, which='restored', device='cpu'):
    """(model, preproc, stats, meta) of a saved member, rebuilt in float64 with its saved weights."""
    with np.load(path) as z:
        files = list(z.files)
        meta = json.loads(str(z['meta']))
        prep = PP.Preproc.from_state({k[5:]: z[k] for k in files if k.startswith('prep.')})
        stats = {k[7:]: float(z[k]) for k in files if k.startswith('target.')}
        state = {k[len(which) + 1:]: z[k] for k in files if k.startswith(which + '.')}
    if not state:
        raise ValueError(f'{path}: no {which!r} weights')
    built = M.build(meta['task'], meta['model'], meta['hyperparameters'], [model_seeds(meta['seeds'])],
                    [(stats['smin'], stats['smax'])], encoder=meta.get('encoder'), dtype=torch.float64, device=device)
    model = built.model
    target = model.state_dict()
    missing = sorted(n for n, _ in model.named_parameters() if n not in state)
    unknown = sorted(k for k in state if k not in target)
    if missing or unknown:
        raise ValueError(f'{path}: weights do not match the model (missing {missing}, unknown {unknown})')
    with torch.no_grad():
        for k, v in state.items():
            t = target[k]
            t.copy_(torch.as_tensor(np.asarray(v)).reshape(t.shape).to(dtype=t.dtype, device=t.device))
    model.eval()
    return model, prep, stats, meta


# ------------------------------------------------------------------------------------------------ scoring
def predict_split(model, prep, stats, task, split_arrays):
    """Float64 predictions in physical units (n_fn, n_q) of a one-member model on a split."""
    y01 = PP.trunk_coords(task, split_arrays['y'])
    return TR.predict_physical(model, prep, stats, split_arrays['u'], y01)[0]


def score_members(task, model, members, split, runs_dir, data_root=None, log=print):
    """Error (pooled relative L2, physical units) of every trained member on `split` of its draw, written to
    <runs_dir>/draw<d>_init<i>.<split>.json. For the validation split the recomputed error must equal the
    recorded one (RELOAD_TOLERANCE), which checks the reload path before any other split is scored."""
    runs_dir = Path(runs_dir)
    out = {}
    cache = {}
    for d, i in members:
        name = member_name(d, i)
        dst = runs_dir / f'{name}.{split}.json'
        if dst.exists():
            raise FileExistsError(f'{dst} exists')
        record = read_json(runs_dir / f'{name}.json')
        if d not in cache:
            cache[d] = DR.read_draw_split(draw_dir(task, d, data_root), split)
        arrays = cache[d]
        if record['failed']:
            err = float('nan')
        else:
            mdl, prep, stats, meta = load_member(runs_dir / f'{name}.npz')
            err = float(TR.pooled_rel_l2(predict_split(mdl, prep, stats, task, arrays), arrays['s']))
            if split == 'val':
                rel = abs(err - record['val_err']) / record['val_err']
                if not rel <= RELOAD_TOLERANCE:
                    raise RuntimeError(f'{name}: reloaded validation error {err!r} differs from the record '
                                       f'{record["val_err"]!r} (relative {rel:.3g})')
        write_json(dst, {'task': task, 'model': model, 'draw': int(d), 'init': i, 'split': split, 'error': err})
        out[(d, i)] = err
        if log:
            log(f'{task} {model} {name} {split}: {err:.6g}')
    return out


def mean_predictor_errors(task, draws, split, out_root=None, data_root=None, n=N_FIT):
    """Error of the mean of the first n training fields of each draw on its split (the error a failed run would
    receive), written to runs/<task>/mean_predictor/draw<d>.<split>.json."""
    out_root = Path(out_root or RUNS) / task / 'mean_predictor'
    out = {}
    for d in draws:
        dst = out_root / f'draw{int(d)}.{split}.json'
        if dst.exists():
            out[int(d)] = read_json(dst)['error']
            continue
        s_fit = DR.read_draw_split(draw_dir(task, d, data_root), 'train')['s'][:n].astype(np.float64)
        arrays = DR.read_draw_split(draw_dir(task, d, data_root), split)
        pred = np.broadcast_to(s_fit.mean(axis=0), arrays['s'].shape)
        err = float(TR.pooled_rel_l2(pred, arrays['s']))
        write_json(dst, {'task': task, 'draw': int(d), 'split': split, 'error': err})
        out[int(d)] = err
    return out


def member_errors(task, model, draws, split, runs_root=None, inits=(0, 1)):
    """(n_draws, n_inits) errors of a model's members: the recorded float64 validation error for 'val', the scored
    error for any other split. Missing members raise."""
    runs = Path(runs_root or RUNS) / task / model
    out = np.full((len(draws), len(inits)), np.nan)
    for a, d in enumerate(draws):
        for b, i in enumerate(inits):
            name = member_name(d, i)
            if split == 'val':
                out[a, b] = read_json(runs / f'{name}.json')['val_err']
            else:
                out[a, b] = read_json(runs / f'{name}.{split}.json')['error']
    return out


def comparison(task, model_a, model_b, draws, split, runs_root=None, data_root=None):
    """Ratio model_a / model_b over draws on a split (src/statistics.py compare) and the mean errors in percent."""
    ea = member_errors(task, model_a, draws, split, runs_root)
    eb = member_errors(task, model_b, draws, split, runs_root)
    mp = None
    if not (np.isfinite(ea).all() and np.isfinite(eb).all()):
        mp = np.array([mean_predictor_errors(task, [d], split, runs_root, data_root)[int(d)] for d in draws])
    res = ST.compare(ea, eb, mp)
    res['mean_error_percent'] = (100 * res['mean_err_a'], 100 * res['mean_err_b'])
    res.update(task=task, split=split, draws=[int(d) for d in draws], a=model_a, b=model_b)
    return res


# ------------------------------------------------------------------------------------------------ command line
def models_of(task):
    """Models that train on a task: the five of the paper, plus the diagnosis models on infiltration."""
    return MODELS + DIAGNOSIS if task == 'infiltration' else MODELS


def scored_splits(task):
    """Splits a trained member can be scored on (every split of a draw but the training split)."""
    return tuple(s for s in DR.split_names(task) if s != 'train')


def run_name(model, trunk_blocks=None):
    """Folder of a model's runs: its name, followed by the trunk depth when --trunk-blocks sets it."""
    return model if trunk_blocks is None else f'{model}_trunk{trunk_blocks}'


def runs_dir(task, model, runs_root=None, trunk_blocks=None):
    return Path(runs_root or RUNS) / task / run_name(model, trunk_blocks)


def add_depth_option(ap):
    ap.add_argument('--trunk-blocks', type=int,
                    help='number of trunk blocks of geoqno or c_iso instead of the selected one (Appendix D); the runs '
                         'go to <model>_trunk<N>')


def check_depth_option(ap, a):
    if a.trunk_blocks is not None and (a.model not in SET_DEPTH_MODELS or a.trunk_blocks < 1):
        ap.error(f'--trunk-blocks takes a positive number and applies to {" and ".join(SET_DEPTH_MODELS)} only')


def default_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def set_threads(n):
    if n:
        torch.set_num_threads(int(n))


def add_run_options(ap):
    """Options shared by the training scripts."""
    ap.add_argument('--device', default=default_device(), help='torch device (default: %(default)s)')
    ap.add_argument('--data', type=Path, help='folder of the draws (default: data/<task>)')
    ap.add_argument('--runs', type=Path, help='output root (default: runs/)')
    ap.add_argument('--config', type=Path, help='configuration file (default: the published one in configs/)')
    ap.add_argument('--threads', type=int, help='CPU threads of torch')
    ap.add_argument('--steps', type=int, help='training steps (default: the paper\'s 90,000; lower only for checks)')
    ap.add_argument('--batch', type=int, help='pairs per member and step (default 1,024)')
    ap.add_argument('--eval-every', type=int, help='steps between validation evaluations (default 1,500)')


def training_main(task, argv=None):
    """python -m src.<task>.training: train members of one model on draws (two initializations each)."""
    ap = argparse.ArgumentParser(prog=f'python -m src.{task}.training',
                                 description=f'Train members of one model on {task} draws (configs/paper.json).')
    ap.add_argument('--model', required=True, choices=models_of(task))
    ap.add_argument('--draws', required=True, help='draw numbers and ranges, e.g. 1-14 or 35-54')
    ap.add_argument('--inits', default='0,1', help='initializations (default %(default)s)')
    ap.add_argument('--encoder-config', type=Path,
                    help='GeoQNO configuration whose encoder c_don / c_iso use (default: configs/<task>/geoqno.json)')
    add_depth_option(ap)
    add_run_options(ap)
    a = ap.parse_args(argv)
    check_depth_option(ap, a)
    set_threads(a.threads)
    draws = DR.parse_draws(a.draws)
    inits = [int(i) for i in a.inits.split(',')]
    hp = hyperparameters(task, a.model, a.config)
    if a.trunk_blocks is not None:
        hp['trunk_blocks'] = a.trunk_blocks
    train_members(task, a.model, [(d, i) for d in draws for i in inits], hp, load_bundles(task, draws, a.data),
                  runs_dir(task, a.model, a.runs, a.trunk_blocks),
                  encoder=encoder_hyperparameters(task, a.model, a.encoder_config),
                  config=train_config(a.steps, a.batch, a.eval_every), device=a.device)


def tune(task, model, out_dir, *, points=TU.N_POINTS, draw=None, encoder=None, config=None, device='cpu',
         data_root=None, bundles=None, log=print):
    """Train the first `points` settings of the tuning design of a model on a draw (default: the task's tuning draw;
    one member each, seeds of 'tune<k>'), pick the setting with the lowest validation error (tuning.choose) and write
    <out_dir>/selected.json in the format of configs/<task>/<model>.json. Returns that dict."""
    out_dir = Path(out_dir)
    if (out_dir / 'selected.json').exists():
        raise FileExistsError(f'{out_dir / "selected.json"} exists')
    draw = PAPER['tasks'][task]['tuning_draw'] if draw is None else operator.index(draw)
    settings = TU.design(task, model)['configs'][:points]
    bundles = bundles if bundles is not None else load_bundles(task, [draw], data_root)
    members = [(draw, f'tune{k}') for k in range(len(settings))]
    records = train_members(task, model, members, settings, bundles, out_dir, encoder=encoder, config=config,
                            device=device, names=[f'point{k:02d}' for k in range(len(settings))],
                            extra=[{'design_point': k} for k in range(len(settings))], log=log)
    errors = [None if r['failed'] else r['val_err'] for r in records]
    k = TU.choose(errors)
    selected = {'task': task, 'model': model,
                'tuning': {'draw': draw, 'design_points': len(settings), 'selected_point': k,
                           'validation_error': errors[k]},
                'hyperparameters': dict(settings[k])}
    write_json(out_dir / 'selected.json', selected)
    if log:
        log(f'{task} {model}: design point {k} selected (validation error {errors[k]!r})')
    return selected


def tuning_main(task, argv=None):
    """python -m src.<task>.tuning: the tuning design of one model on the task's tuning draw."""
    tuned = tuple(m for t, m in TU.CELLS if t == task)
    ap = argparse.ArgumentParser(prog=f'python -m src.{task}.tuning',
                                 description=f'Tune one model on the {task} tuning draw (32-point Sobol design).')
    ap.add_argument('--model', required=True, choices=tuned)
    ap.add_argument('--points', type=int, default=TU.N_POINTS, help='design points to train (default %(default)s)')
    ap.add_argument('--draw', type=int, default=PAPER['tasks'][task]['tuning_draw'],
                    help='draw to tune on (default %(default)s, the tuning draw of the paper)')
    ap.add_argument('--encoder-config', type=Path,
                    help='GeoQNO configuration whose encoder c_don / c_iso use (default: configs/<task>/geoqno.json)')
    add_run_options(ap)
    a = ap.parse_args(argv)
    if a.config:
        ap.error('--config does not apply to tuning')
    set_threads(a.threads)
    tune(task, a.model, runs_dir(task, a.model, a.runs) / 'tuning', points=a.points, draw=a.draw,
         encoder=encoder_hyperparameters(task, a.model, a.encoder_config),
         config=train_config(a.steps, a.batch, a.eval_every), device=a.device, data_root=a.data)


def check_reload(task, model, members, runs, data_root=None):
    """Recompute the validation error of every member that has no .val.json yet and compare it with its record
    (score_members), before another split is opened."""
    todo = [m for m in members if not (Path(runs) / f'{member_name(*m)}.val.json').exists()]
    if todo:
        score_members(task, model, todo, 'val', runs, data_root, log=None)


def evaluation_main(task, argv=None):
    """python -m src.<task>.evaluation: score trained members on a split of their draws."""
    ap = argparse.ArgumentParser(prog=f'python -m src.{task}.evaluation',
                                 description=f'Score trained members of one model on a split of {task} draws.')
    ap.add_argument('--model', required=True, choices=models_of(task))
    ap.add_argument('--draws', required=True, help='draw numbers and ranges, e.g. 35-54')
    ap.add_argument('--split', required=True, choices=scored_splits(task))
    ap.add_argument('--inits', default='0,1', help='initializations (default %(default)s)')
    add_depth_option(ap)
    ap.add_argument('--data', type=Path, help='folder of the draws (default: data/<task>)')
    ap.add_argument('--runs', type=Path, help='root of the runs (default: runs/)')
    ap.add_argument('--threads', type=int, help='CPU threads of torch')
    a = ap.parse_args(argv)
    check_depth_option(ap, a)
    set_threads(a.threads)
    members = [(d, int(i)) for d in DR.parse_draws(a.draws) for i in a.inits.split(',')]
    runs = runs_dir(task, a.model, a.runs, a.trunk_blocks)
    if a.split != 'val':                # check the reload on the validation split before scoring another split
        check_reload(task, a.model, members, runs, a.data)
    score_members(task, a.model, members, a.split, runs, a.data)
