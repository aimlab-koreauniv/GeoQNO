"""Solver verification of the paper (appendix 'Solver Verification' and its table).

Usage, from the repository root:

    python data/solver_verification.py [--data data/infiltration] [--draws 0-14,35-54] [--quick]

Infiltration, finite volumes (src/geotech/richards.py, with the setting of the task in src/geotech/tasks.py):
- grid refinement: 20 columns of the task's input distribution are solved on 100, 200 and 400 cells, and the water
  content theta and the pressure head h at the 100 output depths (the mean of the solver cells of each output cell) are
  compared between successive grids: the pooled relative L2 difference against the finer grid and the largest absolute
  difference. The ratio of successive differences gives the observed order of convergence.
- method of lines: on the columns whose head stays below -1 cm (in a run with 240 output times and in the reference
  itself), where the head form of the equation is regular, the 200-cell solution is compared with a method-of-lines
  solution on the same cells (variable-order BDF, relative tolerance 1e-6). Columns whose run ponds or saturates a cell
  are left out.
- ponding: the columns of a second sample are screened on 200 cells, in batches of 20, until five pond; these five and
  a column with a 10 cm layer of conductivity 0.5 q around 0.4 m depth (q: the rain) are solved on the three grids
  (200 vs. 400 cells in the table). Over every run that ponds, the surface flux after ponding divided by the rain must
  not exceed 1.
- water balance and failed solves: read from meta.json of the generated draws (--data, --draws), training, validation,
  test and ood_ks splits: the largest relative water-balance error (change in storage minus net inflow, over the
  infiltrated volume) and the failed solves among all attempted columns.

Site amplification, wave-amplitude recursion (src/geotech/site_response.py): a uniform layer on the damped half-space
against its closed form at 2,001 frequencies from 0.1 to 20 Hz, the undamped resonance peak of a uniform layer against
the inverse impedance ratio rho_r v_r / (rho v_s), and propagator matrices on 20 random profiles of the task's input
distribution (the 64 task frequencies and the 2,001 above).

The random columns and profiles have their own seeds (src/seeds.py: draw 0, splits 'verify' and 'verify_ponding') and
every solve runs with one BLAS thread, so the numbers are the same in every run. The full run solves about 260 columns
one after the other (about a minute on a desktop CPU). --quick checks two columns and screens six (none of them ponds,
so the ponding row has the layered column only) and takes a few seconds.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.geotech.draws import PAPER_DRAWS, parse_draws  # noqa: E402
from src.geotech.grf import X_FINE, GRFSampler, sensor_values  # noqa: E402
from src.geotech.richards import LOAM, richards_mol_reference, solve_richards_1d  # noqa: E402
from src.geotech.site_response import propagator_matrix_amplification, site_amplification  # noqa: E402
from src.geotech.tasks import (COLUMN_CM, F64, INFILTRATION, OUTPUT_CELLS, SITE_LAYERS,  # noqa: E402
                               SITE_THICKNESS, SITE_VS)
from src.seeds import split_seed  # noqa: E402

GRIDS = (100, 200, 400)              # solver cells of the refinement (the data use 200)
N_DENSE = 240                        # output times of the monitor runs that give max h (every T / 240)
SCREEN_BATCH = 20                    # columns per screening batch
FULL = dict(n_columns=20, screen_cap=600, need_ponded=5)
QUICK = dict(n_columns=2, screen_cap=6, need_ponded=1)
WATER_BALANCE_SPLITS = ('train', 'val', 'test', 'ood_ks')


# ------------------------------------------------------------------------------------------------ helpers
def rel_l2(a, ref):
    """Pooled relative L2 difference of a from ref (all columns and depths together)."""
    return float(np.linalg.norm(np.asarray(a) - np.asarray(ref)) / np.linalg.norm(ref))


def to_output_cells(a, n_out=OUTPUT_CELLS):
    """Mean of the solver cells that tile each output cell, (..., ncell) -> (..., n_out)."""
    a = np.asarray(a, dtype=float)
    if a.shape[-1] % n_out:
        raise ValueError(f'{a.shape[-1]} cells do not tile {n_out} output cells')
    return a.reshape(*a.shape[:-1], n_out, -1).mean(axis=-1)


def ks_cells(g, ncell, ks_ref=LOAM.Ks):
    """K_s (cm/h) of the fine fields g (rows) at the centres of ncell cells, read as the data generator reads them."""
    zc = (np.arange(ncell) + 0.5) / ncell
    return np.exp(np.log(ks_ref) + sensor_values(np.atleast_2d(g), X_FINE, zc))


def two_layer_ks(ncell):
    """Loam with a 10 cm layer of K_s = 0.5 q (half the rain) from 35 to 45 cm depth."""
    zc_cm = (np.arange(ncell) + 0.5) * COLUMN_CM / ncell
    return np.where(np.abs(zc_cm - 40.0) < 5.0, 0.5 * INFILTRATION.q, LOAM.Ks)


def solver_kwargs(out_times=None):
    """Solver arguments of the infiltration task; output at T unless other output times are given."""
    s = INFILTRATION
    return dict(L=COLUMN_CM, t_end=s.T, h_init=s.h_init, q_top=s.q, bottom='free',
                out_times=[s.T] if out_times is None else list(out_times))


def mol_exclusion(main, mol, production=None, h_limit=-1.0):
    """Why a column is left out of the method-of-lines comparison (None: it is compared). The head form is regular
    only while h < -1 cm everywhere and the surface stays a flux boundary, so the column is left out when the monitor
    run `main` (dense output times, which also cap its steps) or the compared run `production` (output at T) failed or
    ponded, the compared run saturated a cell, or the monitor or the reference reached max h >= -1 cm. A failure of
    the reference alone does not leave the column out (it is reported as a failure)."""
    if not main['converged']:
        return f"main solver failed: {main.get('reason')}"
    if production is not None and not production['converged']:
        return f"main solver production run (output at T) failed: {production.get('reason')}"
    if main['ponded_from'] is not None:
        return f"boundary switch (ponding) in the main solver at t = {main['ponded_from']:.6g}"
    if production is not None and production['ponded_from'] is not None:
        return f"boundary switch (ponding) in the main solver production run at t = {production['ponded_from']:.6g}"
    if production is not None and production.get('saturated_any'):
        return 'main solver production run saturated a cell (h >= 0)'
    hm = float(np.nanmax(main['h']))
    if not hm < h_limit:
        return f'main solver max h = {hm:.4g} cm >= {h_limit:g} cm'
    if mol['ponded_from'] is not None:
        return f"boundary switch (ponding) in the reference at t = {mol['ponded_from']:.6g}"
    h = np.asarray(mol['h'], dtype=float)
    hr = float(np.nanmax(h)) if np.isfinite(h).any() else float('nan')
    if not hr < h_limit:
        return f'reference max h = {hr:.4g} cm >= {h_limit:g} cm (or no output reached)'
    return None


def screen_ponded(n_cap, batch, need, solve):
    """Screen positions 0, 1, ... of a sample in batches until >= need columns have ponded (converged runs) or n_cap
    positions are screened; solve(positions) -> result dicts. The first `need` ponding positions do not depend on the
    batch size."""
    results, ponded, pos = [], [], 0
    while pos < n_cap and len(ponded) < need:
        idx = list(range(pos, min(pos + batch, n_cap)))
        for i, r in zip(idx, solve(idx)):
            results.append(r)
            if r['converged'] and r['ponded_from'] is not None:
                ponded.append(i)
        pos = idx[-1] + 1
    return {'ponded_positions': ponded[:need], 'n_screened': pos, 'found': len(ponded) >= need,
            'n_ponded_screened': len(ponded), 'n_failed_screened': int(sum(not r['converged'] for r in results)),
            'results': results}


def uniform_layer_closed_form(f, vs=SITE_VS, thickness=SITE_THICKNESS, rho=1.9, xi=0.05, vr=800.0, rho_r=2.2,
                              xi_r=0.01):
    """|H| = 1 / |cos(k* H) + i alpha* sin(k* H)|, k* = omega / vs*, alpha* = rho vs* / (rho_r vr*),
    v* = v sqrt(1 + 2 i xi)."""
    vs_c, vr_c = vs * np.sqrt(1.0 + 2.0j * xi), vr * np.sqrt(1.0 + 2.0j * xi_r)
    kh = 2.0 * np.pi * np.asarray(f, dtype=float) / vs_c * thickness
    return 1.0 / np.abs(np.cos(kh) + 1j * (rho * vs_c / (rho_r * vr_c)) * np.sin(kh))


# ------------------------------------------------------------------------------------------------ checks
def infiltration_checks(n_columns=20, screen_cap=600, need_ponded=5, log=print):
    """Grid refinement, method-of-lines comparison and ponding columns of the infiltration solver (module docstring).
    Returns {'theta_100_vs_200', 'theta_200_vs_400', 'h_200_vs_400', 'mol': {'cases', 'rel_l2', 'max', ...},
    'ponding': {'cases', 'max', 'per_case', ...}, 'post_ponding': {'runs', 'max'}, 'n_failed'}; n_failed counts the
    finite-volume solves that did not converge."""
    s, n, nan = INFILTRATION, n_columns, float('nan')
    kw, kw_dense = solver_kwargs(), solver_kwargs(s.T * np.arange(1, N_DENSE + 1) / N_DENSE)
    sampler = GRFSampler(X_FINE, 0.2, s.sigma)
    out = {}
    with threadpool_limits(1):
        g = sampler.sample(n, np.random.default_rng(split_seed('infiltration', 0, 'verify')))
        ks = {nc: ks_cells(g, nc) for nc in GRIDS}
        log(f'infiltration: {n} columns on 100, 200 and 400 cells, monitor runs and method-of-lines references')
        grid = {nc: [solve_richards_1d(ks[nc][i], LOAM, **kw) for i in range(n)] for nc in GRIDS}
        monitor = [solve_richards_1d(ks[200][i], LOAM, **kw_dense) for i in range(n)]
        mol = [richards_mol_reference(ks[200][i], LOAM, **kw_dense) for i in range(n)]

        def cells(runs, key):                              # a failed run gives a NaN row, so NaN results
            return np.stack([to_output_cells(r[key][0]) if r['converged'] else np.full(OUTPUT_CELLS, nan)
                             for r in runs])

        th = {nc: cells(grid[nc], 'theta') for nc in GRIDS}
        hh = {nc: cells(grid[nc], 'h') for nc in GRIDS}
        with np.errstate(invalid='ignore'):
            for key, coarse, fine in (('theta_100_vs_200', th[100], th[200]), ('theta_200_vs_400', th[200], th[400]),
                                      ('h_200_vs_400', hh[200], hh[400])):
                out[key] = {'cases': n, 'rel_l2': rel_l2(coarse, fine), 'max': float(np.abs(fine - coarse).max())}
        excl = [mol_exclusion(monitor[i], mol[i], production=grid[200][i]) for i in range(n)]
        elig = [i for i in range(n) if excl[i] is None]
        ok = [i for i in elig if mol[i]['success']]
        if ok:
            a = np.stack([th[200][i] for i in ok])
            b = np.stack([to_output_cells(mol[i]['theta'][-1]) for i in ok])
            dmol, rmol = float(np.abs(a - b).max()), rel_l2(a, b)
        else:
            dmol = rmol = nan                              # nothing to compare
        out['mol'] = {'cases': len(ok), 'rel_l2': rmol, 'max': dmol, 'n_eligible': len(elig)}

        log(f'infiltration: screening up to {screen_cap} columns for {need_ponded} that pond')
        gp = sampler.sample(screen_cap, np.random.default_rng(split_seed('infiltration', 0, 'verify_ponding')))
        scr = screen_ponded(screen_cap, SCREEN_BATCH, need_ponded,
                            lambda pos: [solve_richards_1d(ks_cells(gp[i], 200)[0], LOAM, **kw) for i in pos])
        cases = [(f'ponded_draw_pos{i}', {nc: ks_cells(gp[i], nc)[0] for nc in GRIDS})
                 for i in scr['ponded_positions']]
        cases.append(('two_layer_ks', {nc: two_layer_ks(nc) for nc in GRIDS}))
        log(f'infiltration: {len(cases)} ponding cases on 100, 200 and 400 cells')
        pres = [solve_richards_1d(c[nc], LOAM, **kw) for _, c in cases for nc in GRIDS]
    dmax = {}
    for k, (name, _) in enumerate(cases):
        _, r200, r400 = pres[3 * k:3 * k + 3]
        if r200['converged'] and r400['converged']:
            dmax[name] = float(np.abs(to_output_cells(r400['theta'][0]) - to_output_cells(r200['theta'][0])).max())
    out['ponding'] = {'cases': len(cases), 'max': max(dmax.values()) if dmax else nan, 'per_case': dmax,
                      'n_screened': scr['n_screened'], 'n_ponded_screened': scr['n_ponded_screened']}
    runs = [r for nc in GRIDS for r in grid[nc]] + monitor + pres + scr['results']
    ratios = [r['max_post_ponding_flux_ratio'] for r in runs if r['converged'] and r['ponded_from'] is not None
              and r['max_post_ponding_flux_ratio'] is not None]
    out['post_ponding'] = {'runs': len(ratios), 'max': max(ratios) if ratios else nan}
    out['n_failed'] = int(sum(not r['converged'] for r in runs))
    return out


def site_checks(n_profiles=20):
    """The three checks of the site-amplification recursion (module docstring): {'uniform_closed_form',
    'undamped_peak', 'propagator': {'cases', 'max'}}, max = the largest relative error or difference."""
    f2001 = np.linspace(0.1, 20.0, 2001)
    vs_u = np.full((1, SITE_LAYERS), SITE_VS)
    with threadpool_limits(1):
        rec = site_amplification(vs_u, f2001, thickness=SITE_THICKNESS)[0]
        err = np.abs(rec / uniform_layer_closed_form(f2001) - 1.0)
        out = {'uniform_closed_form': {'cases': 1, 'max': float(err.max())}}
        f_res = SITE_VS / (4 * SITE_THICKNESS)                 # resonance of the uniform layer, vs / (4 H)
        peak = site_amplification(vs_u, [f_res], thickness=SITE_THICKNESS, xi=0.0, xi_r=0.0)[0, 0]
        target = 2.2 * 800.0 / (1.9 * SITE_VS)                 # inverse impedance ratio rho_r v_r / (rho v_s)
        out['undamped_peak'] = {'cases': 1, 'max': float(abs(peak / target - 1.0)), 'peak': float(peak)}
        g = GRFSampler(X_FINE, 0.2, 0.3).sample(n_profiles,
                                                np.random.default_rng(split_seed('site_amplification', 0, 'verify')))
        vs = SITE_VS * np.exp(sensor_values(g, X_FINE, (np.arange(SITE_LAYERS) + 0.5) / SITE_LAYERS))
        ff = np.union1d(F64, f2001)
        a = site_amplification(vs, ff, thickness=SITE_THICKNESS)
        b = propagator_matrix_amplification(vs, ff, thickness=SITE_THICKNESS)
    out['propagator'] = {'cases': int(vs.shape[0]), 'max': float(np.abs(b / a - 1.0).max())}
    return out


def _max(a, b):
    return a if b is None else b if a is None else max(a, b)


def water_balance(data_dir, draws, splits=WATER_BALANCE_SPLITS):
    """Columns stored and attempted, failed solves, the largest relative water-balance error and the largest surface
    flux after ponding over the rain, over the given splits of the infiltration draws found in data_dir (meta.json);
    draws without meta.json are listed in 'missing'."""
    out = {'draws': [], 'missing': [], 'stored': 0, 'attempted': 0, 'failed': 0, 'balance_max': None,
           'post_ponding_max': None}
    for d in draws:
        path = Path(data_dir) / f'draw{d}' / 'meta.json'
        if not path.exists():
            out['missing'].append(d)
            continue
        meta = json.loads(path.read_text(encoding='utf-8'))
        if meta['task'] != 'infiltration':
            raise ValueError(f"{path}: task {meta['task']!r}, not infiltration")
        out['draws'].append(d)
        for split in splits:
            diag = meta['diagnostics'][split]
            out['stored'] += meta['sizes'][split]
            out['attempted'] += diag['n_attempted']
            out['failed'] += diag['n_failed_all_attempted']
            out['balance_max'] = _max(out['balance_max'], diag['mass_balance_error_max'])
            out['post_ponding_max'] = _max(out['post_ponding_max'], diag['max_post_ponding_flux_ratio_max'])
    return out


def observed_orders(inf):
    """Ratios of the 100-vs-200 to the 200-vs-400 differences of theta (pooled relative L2, max.) and the observed
    orders log2(ratio): the cells halve from one grid to the next."""
    factors = [inf['theta_100_vs_200'][k] / inf['theta_200_vs_400'][k] for k in ('rel_l2', 'max')]
    return factors, [math.log2(f) for f in factors]


# ------------------------------------------------------------------------------------------------ table
ROW = '{:<40}{:>10}{:>11}{:>11}'


def _e(v):
    return '--' if v is None or v != v else f'{v:.1e}'


def table(res, data_dir):
    """Lines of the verification table (rows of the paper's table) and notes."""
    inf, site, wb = res['infiltration'], res['site_amplification'], res['water_balance']
    rows = [ROW.format('Check', 'Cases', 'Rel. L2', 'Max.'), 'Infiltration, finite volumes']
    for key, label in (('theta_100_vs_200', 'theta, 100 vs. 200 cells'),
                       ('theta_200_vs_400', 'theta, 200 vs. 400 cells'),
                       ('h_200_vs_400', 'h, 200 vs. 400 cells (max. in cm)'), ('mol', 'theta, method of lines')):
        rows.append(ROW.format('  ' + label, inf[key]['cases'], _e(inf[key]['rel_l2']), _e(inf[key]['max'])))
    rows += [ROW.format('  theta, ponding, 200 vs. 400 cells', inf['ponding']['cases'], '--',
                        _e(inf['ponding']['max'])),
             ROW.format('  Water balance', f"{wb['stored']:,}", '--', _e(wb['balance_max'])),
             ROW.format('  Failed solves', f"{wb['attempted']:,}", '', wb['failed']),
             'Site amplification, wave-amplitude recursion']
    for key, label in (('uniform_closed_form', 'Uniform layer, closed form'), ('undamped_peak', 'Undamped peak'),
                       ('propagator', 'Propagator matrices')):
        rows.append(ROW.format('  ' + label, site[key]['cases'], '--', _e(site[key]['max'])))
    factors, orders = observed_orders(inf)
    post = inf['post_ponding']
    rows += ['',
             f'Observed order of theta (rel. L2, max.): {orders[0]:.2f}, {orders[1]:.2f} (the differences fall by '
             f'{factors[0]:.2f}, {factors[1]:.2f} when the cells are halved)',
             f"Method of lines: {inf['mol']['n_eligible']} of {inf['theta_100_vs_200']['cases']} columns eligible, "
             f"{inf['mol']['cases']} compared",
             f"Surface flux after ponding over the rain, largest: {post['max']:.10g} in {post['runs']} runs that pond"
             if post['runs'] else 'Surface flux after ponding: no run ponds',
             f"Finite-volume solves of the verification that failed: {inf['n_failed']}",
             f"Water balance and failed solves: {len(wb['draws'])} draws in {data_dir}"
             + (f"; missing draws {wb['missing']} (data/infiltration_generation.py makes them)"
                if wb['missing'] else '')]
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=Path(__file__).resolve().parent / 'infiltration',
                    help='folder of the generated infiltration draws (default: %(default)s)')
    ap.add_argument('--draws', default=PAPER_DRAWS['infiltration'],
                    help='draws of the water balance (default %(default)s)')
    ap.add_argument('--quick', action='store_true', help='two columns and a screen of six columns: a few seconds')
    a = ap.parse_args(argv)
    try:
        draws = parse_draws(a.draws)
    except ValueError as e:
        ap.error(str(e))
    t0 = time.time()
    res = {'infiltration': infiltration_checks(**(QUICK if a.quick else FULL), log=lambda m: print(m, flush=True)),
           'site_amplification': site_checks(), 'water_balance': water_balance(a.data, draws)}
    print('\n'.join(table(res, a.data)))
    print(f'{time.time() - t0:.0f} s', flush=True)
    return res


if __name__ == '__main__':
    main()
