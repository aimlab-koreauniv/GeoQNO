"""Datasets of the paper: draws, their files and their checks.

A draw is one independently generated dataset of a task, identified by its number d. Its splits are generated in the
order train, val, test and then the shifted (OOD) sets of the task, each with its own random generator seeded with
split_seed(task, d, split) (src/seeds.py), so a draw is fully determined by its number. Sizes: 3,000 training, 500
validation and 1,000 test functions and 500 functions in each shifted set. Generation runs with one BLAS thread.

Files: <out>/draw<d>/<split>.npz (uncompressed numpy archives) and <out>/draw<d>/meta.json. A split holds u (n, n_in)
float32 inputs, s (n, n_q) float32 outputs, y (n_q, 1) float64 query coordinates in physical units, for the training
split query_idx_train (n, n_q) int32 (every training function uses every query point) and, for the infiltration task,
the solver diagnostics aux_* of every column. meta.json records the sizes, seeds and input distributions of the splits,
the SHA-256 of every array (sha256_array: dtype, shape and bytes) and, for infiltration, per-split solver diagnostics
(attempted and failed solves, the largest relative water-balance error and others). Nothing is ever overwritten, and
read_draw_split checks every array against meta.json.

With the library versions of requirements.txt the arrays, and so their SHA-256, are reproduced exactly; other numpy,
scipy or BLAS builds and other CPUs can change the last bits of stored values.
"""
import argparse
import hashlib
import json
import operator
import os
import re
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.geotech.tasks import CARDS, generate, query_grid
from src.seeds import split_seed

SIZES = {'train': 3000, 'val': 500, 'test': 1000, 'ood': 500}
# draws of the paper: infiltration 0-14 exploratory (draw 0 for tuning) and 35-54 confirmation; site amplification
# 15-29 exploratory (draw 15 for tuning) and 30-49 confirmation
PAPER_DRAWS = {'infiltration': '0-14,35-54', 'site_amplification': '15-49'}
DIAGNOSTIC_KEYS = ('aux_ponded_from', 'aux_front_depth', 'aux_bottom_wet', 'aux_saturated', 'aux_cum_infiltration',
                   'aux_cum_drainage', 'aux_mass_balance_error', 'aux_max_post_ponding_flux_ratio')


def split_names(task):
    """Splits of a draw in the order of generation."""
    return ['train', 'val', 'test'] + list(CARDS[task]['ood'])


def split_dist(split):
    return split if split.startswith('ood_') else 'main'


def split_size(split, sizes=SIZES):
    return sizes['ood'] if split.startswith('ood_') else sizes[split]


# ------------------------------------------------------------------------------------------------ files
def sha256_array(a):
    """SHA-256 of dtype.str + str(shape) + the C-contiguous bytes (equal bytes with another dtype/shape differ)."""
    a = np.ascontiguousarray(a)
    return hashlib.sha256((a.dtype.str + str(a.shape)).encode('utf-8') + a.tobytes()).hexdigest()


def write_split(path, **arrays):
    """np.savez of the arrays, written under a temporary name and moved into place; refuses to overwrite. Returns
    {name: sha256}."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'{path} exists; files are never overwritten')
    arrays = {k: np.ascontiguousarray(v) for k, v in arrays.items() if v is not None}
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    try:
        with open(tmp, 'wb') as f:
            np.savez(f, **arrays)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return {k: sha256_array(v) for k, v in arrays.items()}


def read_split(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _write_json(path, obj):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'{path} exists; files are never overwritten')
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=1) + '\n', encoding='utf-8', newline='\n')
    os.replace(tmp, path)


def read_draw_split(draw_dir, split):
    """Arrays of one split of a draw, each checked against the SHA-256 in meta.json (ValueError otherwise)."""
    draw_dir = Path(draw_dir)
    want = json.loads((draw_dir / 'meta.json').read_text(encoding='utf-8'))['hashes'][split]
    path = draw_dir / f'{split}.npz'
    arrays = read_split(path)
    if set(arrays) != set(want):
        raise ValueError(f'{path}: arrays {sorted(arrays)} differ from meta.json {sorted(want)}')
    bad = [k for k, a in arrays.items() if sha256_array(a) != want[k]]
    if bad:
        raise ValueError(f'{path}: SHA-256 mismatch for {bad}')
    return arrays


# ------------------------------------------------------------------------------------------------ draws
def infiltration_diagnostics(gen):
    """Solver diagnostics of one infiltration split (written to meta.json): attempted and failed solves, the failure
    rate, quantiles of the wetting-front depth (m; 0 without a front), the fractions of columns wet at the bottom,
    ponded or saturated, the median ratio of drainage to infiltration, the largest relative water-balance error and the
    largest surface flux after ponding over the rain (None when no column ponds)."""
    fd = np.where(np.isnan(gen['aux_front_depth']), 0.0, gen['aux_front_depth'])
    pr = gen['aux_max_post_ponding_flux_ratio']
    return {'n_attempted': gen['n_attempted'], 'n_failed': gen['n_failed'],
            'n_failed_all_attempted': gen['n_failed_all_attempted'],
            'failure_rate': gen['n_failed'] / (gen['n_failed'] + gen['u'].shape[0]),
            'front_depth_m_quantiles': [float(np.quantile(fd, q)) for q in (0.0, 0.1, 0.5, 0.9, 1.0)],
            'bottom_wet_fraction': float(gen['aux_bottom_wet'].mean()),
            'ponded_fraction': float(np.isfinite(gen['aux_ponded_from']).mean()),
            'saturated_fraction': float(gen['aux_saturated'].mean()),
            'drainage_over_infiltration_median': float(np.median(gen['aux_cum_drainage']
                                                                 / gen['aux_cum_infiltration'])),
            'mass_balance_error_max': float(np.nanmax(gen['aux_mass_balance_error'])),
            'max_post_ponding_flux_ratio_max': float(np.nanmax(pr)) if np.isfinite(pr).any() else None,
            'failed_reasons': gen.get('failed_reasons', []), 'keys': list(DIAGNOSTIC_KEYS)}


def make_draw(out_root, task, draw, workers=1, sizes=SIZES, log=None):
    """Generate every split of one draw into <out_root>/draw<draw>/ (refused if that folder exists) and write its
    meta.json last; returns the folder. workers > 1 solves the infiltration columns in that many processes (the data
    do not depend on it). Sizes other than SIZES are for tests. log(line), if given, receives one line per split."""
    draw = operator.index(draw)
    d_dir = Path(out_root) / f'draw{draw}'
    d_dir.mkdir(parents=True, exist_ok=False)
    y, _ = query_grid(task)
    meta = {'task': task, 'draw': draw, 'sizes': {}, 'seeds': {}, 'dists': {}, 'hashes': {}}
    if task == 'infiltration':
        meta['diagnostics'] = {}
    with threadpool_limits(1):
        for split in split_names(task):
            n, dist, seed = split_size(split, sizes), split_dist(split), split_seed(task, draw, split)
            t0 = time.time()
            gen = generate(task, n, np.random.default_rng(seed), dist=dist, n_workers=workers)
            arrays = {k: v for k, v in gen.items() if isinstance(v, np.ndarray)}
            arrays['y'] = y
            if split == 'train':
                arrays['query_idx_train'] = np.tile(np.arange(CARDS[task]['n_q'], dtype=np.int32), (n, 1))
            meta['hashes'][split] = write_split(d_dir / f'{split}.npz', **arrays)
            meta['sizes'][split], meta['seeds'][split], meta['dists'][split] = n, seed, dist
            if task == 'infiltration':
                meta['diagnostics'][split] = infiltration_diagnostics(gen)
            if log is not None:
                log(f'{task} draw{draw} {split}: {n} functions in {time.time() - t0:.1f} s')
    _write_json(d_dir / 'meta.json', meta)
    return d_dir


# ------------------------------------------------------------------------------------------------ command line
def parse_draws(text):
    """'0-14,35-54' -> [0, ..., 14, 35, ..., 54]: comma-separated draw numbers and inclusive ranges, no repeats."""
    draws = []
    for part in str(text).split(','):
        m = re.fullmatch(r'(\d+)(?:-(\d+))?', part.strip())
        if m is None or (m.group(2) is not None and int(m.group(2)) < int(m.group(1))):
            raise ValueError(f'draws {text!r}: use numbers and increasing ranges, e.g. 0-14,35-54')
        draws += range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1)
    if len(set(draws)) != len(draws):
        raise ValueError(f'draws {text!r}: a draw is listed twice')
    return draws


def _parse_sizes(text):
    parts = str(text).split(',')
    if len(parts) != 4 or not all(p.strip().isdigit() and int(p) > 0 for p in parts):
        raise ValueError(f'sizes {text!r}: give four positive numbers TRAIN,VAL,TEST,OOD')
    return dict(zip(('train', 'val', 'test', 'ood'), (int(p) for p in parts)))


def generation_cli(task, argv, description, default_out, workers_option=True):
    """Command line of the data scripts: generate the requested draws of `task` (default: the paper's), refusing
    before anything is made if one of them exists already."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--draws', default=PAPER_DRAWS[task], help='draw numbers and ranges (default %(default)s)')
    ap.add_argument('--out', type=Path, default=default_out, help='output folder (default: %(default)s)')
    if workers_option:
        ap.add_argument('--workers', type=int, default=1, help='processes that solve the columns (default 1)')
    ap.add_argument('--sizes', default=None, metavar='TRAIN,VAL,TEST,OOD',
                    help='split sizes for a quick test (default 3000,500,1000,500, the paper)')
    a = ap.parse_args(argv)
    try:
        draws = parse_draws(a.draws)
        sizes = SIZES if a.sizes is None else _parse_sizes(a.sizes)
    except ValueError as e:
        ap.error(str(e))
    taken = [d for d in draws if (a.out / f'draw{d}').exists()]
    if taken:
        raise SystemExit(f'{a.out}: draws {taken} exist; nothing was generated (files are never overwritten)')
    for d in draws:
        t0 = time.time()
        make_draw(a.out, task, d, workers=getattr(a, 'workers', 1), sizes=sizes,
                  log=lambda line: print(line, flush=True))
        print(f'{task} draw{d} written to {a.out / f"draw{d}"} in {time.time() - t0:.1f} s', flush=True)
