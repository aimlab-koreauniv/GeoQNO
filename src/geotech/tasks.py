"""The two tasks of the paper: input distributions, generators and query grids.

infiltration (rainfall infiltration, Richards equation, richards.py): a soil column of height 1 m (100 cm) of loam
(LOAM). The saturated conductivity is ln K_s(z) = ln K_s,ref + g(z) with K_s,ref = 1.04 cm/h and g a Gaussian random
field (grf.py) with standard deviation 0.75 and correlation length 0.2 (in units of the column height). From the initial
head -100 cm the column receives the rain q = 0.3 K_s,ref = 0.312 cm/h, ponds when the surface saturates and drains
freely at the bottom; 200 solver cells of 0.5 cm. Input u: ln K_s at the 100 sensors z = j / 99 m (j = 0..99). Output
s: the pressure head (cm) after 24 h at the 100 depths (j + 1/2) / 100 m, the mean of the two solver cells of each 1 cm
output cell. Shifted input distributions: 'ood_ks' triples K_s,ref (3.12 cm/h; the rain stays 0.312 cm/h), 'ood_ell'
halves the correlation length (0.1) and 'ood_sigma' multiplies the standard deviation by 1.5.

site_amplification (seismic site response, site_response.py): 30 layers of 1 m on a damped elastic half-space with
ln V_s = ln 250 + g (V_s in m/s) at the layer midpoints, g with standard deviation 0.3 and correlation length 0.2 (in
units of the 30 m column). Input u: ln V_s of the 30 layers. Output s: |F(f)| at 64 frequencies spaced logarithmically
from 0.5 to 20 Hz. Shifted input distributions: 'ood_sigma' (standard deviation 0.45) and 'ood_ell' (correlation length
0.1).

Every field is sampled on the fine grid X_FINE and read at sensors, solver cells or layer midpoints by linear
interpolation. generate returns 'u' (n, n_in) and 's' (n, n_q) as float32, the stored precision of the data, and, for
infiltration, the solver diagnostics 'aux_*' of every kept column. Query coordinates are stored in physical units
(depth in m, frequency in Hz); query_grid also gives their [0, 1] map, the trunk input of the models.
"""
import math
from dataclasses import dataclass

import numpy as np

from src.geotech.grf import X_FINE, sample_grf, sensor_values
from src.geotech.richards import LOAM, run_many
from src.geotech.site_response import site_amplification

TASKS = ('infiltration', 'site_amplification')
Z_SENS = np.arange(100) / 99                                # infiltration sensors (m)
F64 = np.exp(np.linspace(np.log(0.5), np.log(20.0), 64))    # site amplification frequencies (Hz), log-uniform
COLUMN_CM, SOLVER_CELLS, OUTPUT_CELLS = 100.0, 200, 100
SITE_LAYERS, SITE_THICKNESS, SITE_VS = 30, 30.0, 250.0

CARDS = {
    'infiltration': {'n_in': 100, 'n_q': OUTPUT_CELLS, 'ood': ('ood_ell', 'ood_sigma', 'ood_ks')},
    'site_amplification': {'n_in': SITE_LAYERS, 'n_q': 64, 'ood': ('ood_sigma', 'ood_ell'),
                           'dist': {'main': (0.3, 0.2), 'ood_sigma': (0.45, 0.2), 'ood_ell': (0.3, 0.1)}},
}


@dataclass(frozen=True)
class InfiltrationSetting:
    """sigma: standard deviation of g in ln K_s; T: output time (h); h_init: initial head (cm); q_over_ks: rain over
    the reference conductivity of the loam (the rain q = q_over_ks * 1.04 cm/h is the same for every split);
    ood_sigma_factor: factor on sigma of the 'ood_sigma' split. The output is the pressure head."""
    sigma: float = 0.75
    T: float = 24.0
    h_init: float = -100.0
    q_over_ks: float = 0.3
    ood_sigma_factor: float = 1.5

    @property
    def q(self):
        return self.q_over_ks * LOAM.Ks


INFILTRATION = InfiltrationSetting()


def query_grid(task):
    """(y, y01): the stored physical query coordinates (n_q, 1) float64 and the [0, 1] map given to the models."""
    if task == 'infiltration':
        y = ((np.arange(OUTPUT_CELLS) + 0.5) / OUTPUT_CELLS)[:, None]             # m (1 m column)
        return y, y.copy()
    if task == 'site_amplification':
        y = F64[:, None].copy()                                                    # Hz
        return y, np.log(y / 0.5) / np.log(40.0)
    raise KeyError(task)


def _f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


# ------------------------------------------------------------------------------------------------ infiltration
def infiltration_dist(dist):
    """(sigma, ell, K_s,ref in cm/h) of an infiltration input distribution."""
    sigma, ell, ks_ref = INFILTRATION.sigma, 0.2, LOAM.Ks
    if dist == 'ood_ell':
        ell = 0.1
    elif dist == 'ood_sigma':
        sigma = INFILTRATION.sigma * INFILTRATION.ood_sigma_factor
    elif dist == 'ood_ks':
        ks_ref = 3.0 * LOAM.Ks
    elif dist != 'main':
        raise KeyError(dist)
    return sigma, ell, ks_ref


def _solve_columns(ks_batch, n_workers):
    s = INFILTRATION
    results, _ = run_many(ks_batch, LOAM, n_workers=n_workers, L=COLUMN_CM, t_end=s.T, h_init=s.h_init, q_top=s.q,
                          bottom='free', out_times=[s.T])
    return results


def _pair_mean(a):
    return a.reshape(*a.shape[:-1], OUTPUT_CELLS, -1).mean(axis=-1)


def infiltration_attempt(n_att, rng, dist, n_workers=1):
    """Draw n_att ln K_s fields of the distribution `dist` in a fixed order and solve them all: (ln K_s at the 200
    solver cells, ln K_s at the 100 sensors, solver results)."""
    sigma, ell, ks_ref = infiltration_dist(dist)
    g = sample_grf(n_att, sigma, ell, rng)
    zc = (np.arange(SOLVER_CELLS) + 0.5) / SOLVER_CELLS
    lnks_cells = np.log(ks_ref) + sensor_values(g, X_FINE, zc)
    lnks_sens = np.log(ks_ref) + sensor_values(g, X_FINE, Z_SENS)
    return lnks_cells, lnks_sens, _solve_columns(np.exp(lnks_cells), n_workers)


def _gen_infiltration(n, rng, dist, n_workers=1, margin=0.1):
    """ceil((1 + margin) n) columns are drawn in one batch and solved; the first n that converge are kept, in draw
    order. Failures (none in the paper's data) are recorded in n_failed, the aux_failed_* arrays and failed_reasons."""
    n_att = int(math.ceil(n * (1.0 + margin) - 1e-9))
    lnks_cells, lnks_sens, res = infiltration_attempt(n_att, rng, dist, n_workers)
    ok = np.array([bool(r['converged']) for r in res])
    if ok.sum() < n:
        raise RuntimeError(f'infiltration {dist}: only {ok.sum()} of {n_att} columns converged, {n} needed')
    last = int(np.nonzero(ok)[0][n - 1])                        # position of the n-th success
    keep = np.nonzero(ok[:last + 1])[0]
    failed = np.nonzero(~ok[:last + 1])[0]

    def pick(key):
        return np.array([np.nan if res[i][key] is None else res[i][key] for i in keep], dtype=float)

    theta = _pair_mean(np.stack([res[i]['theta'][0] for i in keep]))
    head = _pair_mean(np.stack([res[i]['h'][0] for i in keep]))
    out = {'u': _f32(lnks_sens[keep]), 's': _f32(head),
           'aux_ks_cells': np.exp(lnks_cells[keep]), 'aux_h': _f32(head), 'aux_theta': theta,
           'aux_converged': ok[keep], 'aux_ponded_from': pick('ponded_from'),
           'aux_front_depth': pick('front_depth') / 100.0,              # m
           'aux_bottom_wet': np.array([res[i]['bottom_wet'] for i in keep]),
           'aux_saturated': np.array([res[i]['saturated_any'] for i in keep]),
           'aux_cum_infiltration': pick('cum_infiltration'), 'aux_cum_drainage': pick('cum_drainage'),
           'aux_cum_runoff': pick('cum_runoff'), 'aux_mass_balance_error': pick('mass_balance_error'),
           'aux_switch_flux_ratio': pick('switch_flux_ratio'),
           'aux_max_post_ponding_flux_ratio': pick('max_post_ponding_flux_ratio'),
           'n_attempted': n_att, 'n_failed': int(failed.size), 'n_failed_all_attempted': int((~ok).sum())}
    if failed.size:
        out['aux_failed_position'] = failed.astype(np.int64)
        out['aux_failed_lnks_sensors'] = lnks_sens[failed]
        out['aux_failed_min_ks'] = np.exp(lnks_cells[failed]).min(axis=1)
        out['failed_reasons'] = [res[i]['reason'] for i in failed]
    return out


# ------------------------------------------------------------------------------------------------ site amplification
def _gen_site(n, rng, dist):
    sigma, ell = CARDS['site_amplification']['dist'][dist]
    g = sample_grf(n, sigma, ell, rng)
    lnvs = np.log(SITE_VS) + sensor_values(g, X_FINE, (np.arange(SITE_LAYERS) + 0.5) / SITE_LAYERS)
    return {'u': _f32(lnvs), 's': _f32(site_amplification(np.exp(lnvs), F64, thickness=SITE_THICKNESS))}


# ------------------------------------------------------------------------------------------------ both tasks
def generate(task, n, rng, dist='main', n_workers=1, margin=0.1):
    """n functions of `task` from the input distribution `dist` ('main' or one of CARDS[task]['ood']), drawn with the
    numpy Generator rng. n_workers processes solve the infiltration columns; the data do not depend on it."""
    if task == 'infiltration':
        return _gen_infiltration(n, rng, dist, n_workers=n_workers, margin=margin)
    if task == 'site_amplification':
        return _gen_site(n, rng, dist)
    raise KeyError(task)
