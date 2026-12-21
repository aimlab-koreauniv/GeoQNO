"""Mass-conservative 1-D Richards equation with van Genuchten-Mualem soil functions (infiltration task).

Equation, with the depth z measured downward from the surface (z = 0 at the top, z = L at the bottom) and the pressure
head h:

    d theta / dt = d/dz [K(h) (dh/dz - 1)],        q = -K (dh/dz - 1)    (Darcy flux, positive downward),

i.e. the hydraulic head is H = h - z, so gravity drives water downward (uniform h gives q = K, hydrostatic dh/dz = 1
gives q = 0). Lengths are in cm; the time unit is that of K_s (cm/h for LOAM). The solver is unit-agnostic as long as
K_s, t, q_top and the dt_* arguments share one time unit.

Main solver (solve_richards_1d): cell-centred finite volumes on ncell equal cells (faces at z = i dz, centres at
(i + 1/2) dz), backward Euler in the mixed form with the storage term linearised as in Celia, Bouloutas and Zarba
(1990, Water Resour. Res. 26, 1483): theta^{n+1,m+1} ~ theta^{n+1,m} + C^{n+1,m} dh, which makes the converged step
conservative. With the conductivities lagged at iterate m this is their modified Picard scheme
(linearisation='picard'); the default 'newton' also carries the dK/dh terms of the face fluxes (Newton on the mixed
form, Paniconi and Putti 1994) with a backtracking line search on the residual. The default is needed because for
n < 2 the lagged-K Picard map is unstable in nearly saturated cells: C -> 0 and dK/dh ~ |h|^(n-2) -> infinity as
h -> 0-, so no reduction of dt stabilises it (ponded infiltration into loam stalls at t ~ 2.3 h with pure Picard). The
same singularity makes the heads of a saturated transmission zone ill-conditioned, so the solver's k_r(h) is replaced
by a monotone C1 cubic on the band -H_CAP < h < 0 (1e-3 cm; |dK|/Ks <= 6.4e-3 there, exact elsewhere, theta
untouched; see _soil), and Newton updates that would jump across h = 0 are cut at the band (see _be_step). Both
linearisations give a tridiagonal system solved with LAPACK gtsv. The conductivity of an inner face is the arithmetic
mean of its two cells. K_s may vary per cell (heterogeneous column); the retention curve is shared.

Adaptive time step: x1.5 when the iteration converges in few iterations, x0.7 when it needs many, halve and retry on
non-convergence, never above dt_max, every output time hit exactly; in addition the backward-Euler local error in theta
is estimated from the linear-extrapolation predictor and kept at tol_lte (5e-5 by default).

Top boundary: prescribed flux q_top (positive = infiltration) while the surface head stays below h_pond. The surface
head is the top-face head extrapolated from the surface cell under the flux condition,
h_face = h_0 - dz/2 (1 - q_top / K_face). The switch to a Dirichlet head h_pond at the top face (recorded in
'ponded_from') is bisected in time until the Dirichlet face flux of the switch state exceeds q_top by at most
switch_tol = 1e-6, so the infiltration flux is continuous; while ponded, the top returns to the flux condition whenever
the ponded infiltration would exceed the rain. Alternatively h_top is a Dirichlet head from the start. Bottom: 'free' =
unit-gradient free drainage (q = K of the bottom cell) or 'dirichlet' with h_bottom at the bottom face. Dirichlet faces
use the arithmetic mean of K(face head) and K(cell head) over the half-cell distance.

Water balance: the top and bottom face fluxes of every accepted step, evaluated with the converged state, are summed
(I_top, O_bot) and compared with the storage change dS = dz sum(theta_final - theta_init):
mass_balance_error = |dS - (I_top - O_bot)| / max(I_top, 1e-30). A converged step is conservative up to the iteration
tolerance, so the error stays at the level of rounding. Failure is deterministic: dt < dt_min or more than max_steps
attempted steps. run_many solves a batch of columns, optionally in worker processes.

Independent check (richards_mol_reference): method of lines in the h-form C(h) dh/dt = -dq/dz on the same cell grid,
integrated by scipy's variable-order BDF (error-controlled steps, finite-difference tridiagonal Jacobian): a different
equation form, time integrator and linearisation; the ponding switch is an integration event.
"""
import multiprocessing
import time
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import get_lapack_funcs
from scipy.sparse import diags

_gtsv = get_lapack_funcs('gtsv', dtype=np.float64)                 # dgtsv: tridiagonal solve, returns (..., x, info)


@dataclass(frozen=True)
class VGParams:
    theta_r: float
    theta_s: float
    alpha: float            # 1/cm
    n: float
    Ks: float               # cm per time unit

    @property
    def m(self):
        return 1.0 - 1.0 / self.n


LOAM = VGParams(0.078, 0.43, 0.036, 1.56, 1.04)                    # Carsel and Parrish (1988) loam, Ks in cm/h


# ------------------------------------------------------------------------------------------------ soil functions
def _se(h, p):
    h = np.asarray(h, dtype=float)
    u = np.where(h < 0, -p.alpha * h, 0.0)
    return (1.0 + u ** p.n) ** (-p.m)


def vg_theta(h, p):
    """Water content theta(h) = theta_r + (theta_s - theta_r) Se, Se = [1 + (alpha |h|)^n]^(-m) for h < 0 and theta_s
    for h >= 0."""
    return p.theta_r + (p.theta_s - p.theta_r) * _se(h, p)


def vg_kr(h, p):
    """Mualem relative conductivity Se^(1/2) [1 - (1 - Se^(1/m))^m]^2 (1 for h >= 0)."""
    se = _se(h, p)
    return np.sqrt(se) * (1.0 - np.clip(1.0 - se ** (1.0 / p.m), 0.0, None) ** p.m) ** 2


H_CAP = 1e-3            # cm: the solver's k_r(h) is a monotone C1 cubic on (-H_CAP, 0), see _soil


def _vg_kr_slope(h, p):
    """Se, dSe/dh, k_r and dk_r/dh of the unmodified van Genuchten-Mualem functions (h < 0 branch; derivatives 0 for
    h >= 0). 1 - Se^(1/m) is formed as u^n / (1 + u^n) to avoid cancellation near saturation."""
    u = np.where(h < 0, -p.alpha * h, 0.0)
    un = u ** p.n
    base = 1.0 + un
    se = base ** (-p.m)
    dse = p.alpha * p.m * p.n * u ** (p.n - 1.0) * se / base             # dSe/dh (0 where u = 0 since n > 1)
    A = un / base                                                      # 1 - Se^(1/m)
    Am = A ** p.m
    B = 1.0 - Am
    sq = np.sqrt(se)
    pos = A > 0
    # dB/dSe = A^(m-1) Se^(1/m-1), with Se^(1/m) = 1/base
    dB = np.where(pos, Am / np.where(pos, A, 1.0) / (base * se), 0.0)
    return se, dse, sq * B * B, (0.5 / sq * B * B + 2.0 * sq * B * dB) * dse


def _soil(h, p, ks):
    """theta, K (per-cell ks), dK/dh and C of one state in a single pass; theta and C are the exact van Genuchten
    functions. For n < 2 the Mualem k_r has an infinite slope at h = 0- (1 - k_r ~ 2 (alpha |h|)^(n-1)), which makes the
    heads of a saturated transmission zone ill-conditioned (a 1e-7 cm change moves K by 4e-5 for LOAM), so on
    -H_CAP < h < 0 the solver replaces k_r by the monotone cubic Hermite interpolant between (k_r, k_r')(-H_CAP) and
    (1, 0): K is then C1 with a finite slope, |dK|/Ks <= 2 (alpha H_CAP)^(n-1) (6.4e-3 for LOAM) inside that 1e-3 cm
    (10 micrometre) head band and exact elsewhere; theta there differs from theta_s by < 1e-6."""
    se, dse, kr, dkr = _vg_kr_slope(h, p)
    theta = p.theta_r + (p.theta_s - p.theta_r) * se
    cap = (h > -H_CAP) & (h < 0)
    if cap.any():
        _, _, k0, d0 = _vg_kr_slope(np.array(-H_CAP), p)
        s = (h[cap] + H_CAP) / H_CAP
        kr[cap] = k0 + (1.0 - k0) * s * s * (3.0 - 2.0 * s) + d0 * H_CAP * s * (1.0 - s) ** 2
        dkr[cap] = ((1.0 - k0) * 6.0 * s * (1.0 - s) + d0 * H_CAP * (1.0 - s) * (1.0 - 3.0 * s)) / H_CAP
    return theta, ks * kr, ks * dkr, (p.theta_s - p.theta_r) * dse


# ------------------------------------------------------------------------------------------------ discretisation
def _setup(Ks_cells, p, L, t_end, h_init, q_top, h_top, bottom, h_bottom, out_times):
    """Shared argument handling: per-cell Ks, grid, initial head, boundary descriptors and output times."""
    ks = np.asarray(Ks_cells, dtype=float).ravel()
    n = ks.size
    if n < 2 or not np.all(ks > 0):
        raise ValueError('Ks_cells must hold >= 2 positive values')
    dz = float(L) / n
    h0 = np.array(np.broadcast_to(h_init, n), dtype=float)
    if (q_top is None) == (h_top is None):
        raise ValueError('give exactly one of q_top (flux, positive = infiltration) or h_top (Dirichlet head)')
    top = ('flux', float(q_top)) if q_top is not None else ('dirichlet', float(h_top), float(vg_kr(h_top, p)))
    if bottom == 'free':
        bot = ('free',)
    elif bottom == 'dirichlet':
        if h_bottom is None:
            raise ValueError("bottom='dirichlet' needs h_bottom")
        bot = ('dirichlet', float(h_bottom), float(vg_kr(h_bottom, p)))
    else:
        raise ValueError("bottom must be 'free' or 'dirichlet'")
    times = np.atleast_1d(np.asarray(t_end if out_times is None else out_times, dtype=float))
    if times.size == 0 or times[0] <= 0 or np.any(np.diff(times) <= 0) or times[-1] > t_end * (1 + 1e-12):
        raise ValueError('out_times must be strictly increasing, positive and <= t_end')
    return ks, n, dz, h0, top, bot, times


def _fluxes(h, K, dz, ks, top, bot):
    """Downward Darcy flux q = K_f g through the n + 1 faces (g = 1 - dh/dz, over the half cell at Dirichlet faces)
    and the conductances a = K_f / distance (0 where the flux does not depend on a cell head: prescribed flux, free
    drainage). The linearisation is dq_f/dh_above = a_f + w g_f, dq_f/dh_below = -a_f + w g_f with w = dK_f/dh."""
    n1 = h.size + 1
    q, a, g = np.empty(n1), np.empty(n1), np.empty(n1)
    Kf = 0.5 * (K[:-1] + K[1:])
    g[1:-1] = 1.0 - (h[1:] - h[:-1]) / dz
    q[1:-1] = Kf * g[1:-1]
    a[1:-1] = Kf / dz
    if top[0] == 'flux':
        q[0], a[0], g[0] = top[1], 0.0, 0.0
    else:
        Kt = 0.5 * (ks[0] * top[2] + K[0])
        g[0] = 1.0 - 2.0 * (h[0] - top[1]) / dz
        q[0], a[0] = Kt * g[0], 2.0 * Kt / dz
    if bot[0] == 'free':
        q[-1], a[-1], g[-1] = K[-1], 0.0, 1.0
    else:
        Kb = 0.5 * (ks[-1] * bot[2] + K[-1])
        g[-1] = 1.0 - 2.0 * (bot[1] - h[-1]) / dz
        q[-1], a[-1] = Kb * g[-1], 2.0 * Kb / dz
    return q, a, g


def _surface_head(h0, K0, ks0, kr_pond, q_top, dz):
    """Top-face head extrapolated from the surface cell under the flux condition dh/dz = 1 - q_top / K_face."""
    return h0 - 0.5 * dz * (1.0 - q_top / (0.5 * (ks0 * kr_pond + K0)))


def _dirichlet_flux_ratio(h0, K0, ks0, kr_pond, h_pond, q_top, dz):
    """Top-face flux of the state under the ponded Dirichlet condition h_face = h_pond, divided by the rain q_top
    (= 1 exactly when the extrapolated surface head equals h_pond, > 1 before ponding)."""
    return 0.5 * (ks0 * kr_pond + K0) * (1.0 - 2.0 * (h0 - h_pond) / dz) / q_top


def _be_step(h_old, th_old, dt, dz, p, ks, top, bot, max_iter, tol_h, tol_r, newton, n_backtrack=12):
    """One backward-Euler step: residual F_i = dz/dt (theta_i - theta_i^n) - (q_{i-1/2} - q_{i+1/2}), tridiagonal
    J delta = -F with the storage linearisation of Celia et al. and (newton) the dK/dh flux terms, backtracking line
    search on max|F|.

    Because K(h) is convex and very steep just below saturation, a Newton update that would carry a cell from below
    the cap band straight to h > 0 is cut to land inside the band (-H_CAP/2), and one from h > 0 to h < 0 lands on
    h = 0 (the saturated-side Jacobian knows nothing of the K drop); from inside the smooth band the next update is
    reliable. Converged when max|delta| <= tol_h and max|F| <= tol_r max(Ks) (+ a rounding floor). Returns
    (h_new, iterations, converged)."""
    n = h_old.size
    h = h_old.copy()
    tol_f = tol_r * ks.max() + 1e-13 * dz / dt

    def evaluate(hh):
        th, K, Kp, C = _soil(hh, p, ks)
        q, a, g = _fluxes(hh, K, dz, ks, top, bot)
        F = (dz / dt) * (th - th_old) - (q[:-1] - q[1:])
        wl, wr = np.zeros(n + 1), np.zeros(n + 1)
        if newton:
            wl[1:-1], wr[1:-1] = 0.5 * Kp[:-1], 0.5 * Kp[1:]
            if top[0] != 'flux':
                wr[0] = 0.5 * Kp[0]
            wl[-1] = Kp[-1] if bot[0] == 'free' else 0.5 * Kp[-1]
        return C, a, g, wl, wr, F, np.abs(F).max()

    C, a, g, wl, wr, F, fn = evaluate(h)
    for it in range(1, max_iter + 1):
        diag = (dz / dt) * C + a[:-1] + a[1:] - wr[:-1] * g[:-1] + wl[1:] * g[1:]
        upper = -a[1:-1] + wr[1:-1] * g[1:-1]                  # J[i, i+1]
        lower = -a[1:-1] - wl[1:-1] * g[1:-1]                  # J[i+1, i]
        *_, delta, info = _gtsv(lower, diag, upper, -F)         # LAPACK tridiagonal solve (no scipy wrapper overhead)
        if info != 0:
            return h, it, False
        dmax = np.abs(delta).max()
        if not np.isfinite(dmax) or dmax > 1e6:
            return h, it, False
        if dmax <= tol_h and fn <= tol_f:
            return h + delta, it, True
        lam = 1.0
        for _ in range(n_backtrack):
            h_new = h + lam * delta
            h_new[(h > 0) & (h_new < 0)] = 0.0
            h_new[(h < -H_CAP) & (h_new > 0)] = -0.5 * H_CAP
            C, a, g, wl, wr, F_new, fn_new = evaluate(h_new)
            if fn_new <= (1.0 - 1e-4 * lam) * fn or fn <= tol_f:
                break
            lam *= 0.5
        else:
            return h, it, False
        h, F, fn = h_new, F_new, fn_new
    return h, max_iter, False


def solve_richards_1d(Ks_cells, p, L, t_end, h_init, q_top=None, h_top=None, h_pond=0.0, bottom='free',
                      h_bottom=None, out_times=None, dt_init=1e-3, dt_max=0.5, dt_min=1e-9, max_steps=200_000,
                      max_picard=30, tol_h=1e-6, tol_r=1e-9, tol_lte=5e-5, linearisation='newton', grow_iters=6,
                      shrink_iters=12, switch_tol=1e-6, max_unpond=100):
    """Mixed-form Richards solver (see the module docstring).

    Ks_cells (ncell,) per-cell saturated conductivity; p VGParams (p.Ks is overridden by Ks_cells); L column length;
    h_init scalar or (ncell,); exactly one of q_top / h_top; h_pond ponding head of the flux-to-Dirichlet switch;
    bottom 'free' | 'dirichlet' (+ h_bottom); out_times increasing, <= t_end (default (t_end,)). The nonlinear
    iteration ('newton' default or 'picard', at most max_picard iterations) converges when max|dh| <= tol_h and every
    cell's residual (flux imbalance) is <= tol_r max(Ks). Time step: x1.5 after <= grow_iters iterations, x0.7 after
    >= shrink_iters, halve and retry on non-convergence; in addition the backward-Euler local error in theta is
    estimated from the linear-extrapolation predictor, lte ~ (dt/dt_prev) max|theta^{n+1} - theta_pred|, and dt is
    scaled by 0.9 (tol_lte/lte)^(1/2) (within [0.3, 1.5]; the step is redone when lte > 2 tol_lte); tol_lte=None
    disables that estimate (dt_max then sets the accuracy). Failure is deterministic: dt < dt_min or more than
    max_steps attempted steps (accepted + rejected) give converged False, a 'reason' string and NaN for the output
    times not reached.

    Ponding: a flux step whose end state would carry the extrapolated surface head above h_pond is rejected and the
    step halved (bisection of the switch time) until the current state's Dirichlet face flux exceeds q_top by at most
    switch_tol (relative); then the top face switches to h_pond, so the infiltration is continuous at the switch. While
    ponded, a step whose Dirichlet face flux would exceed q_top (1 + switch_tol) is redone with the flux top (switch
    back; at most max_unpond times, then the ponded top is kept), so the infiltration never exceeds the rain, also
    when a column ponds from below. If dt reaches dt_min first, the switch happens anyway and switch_flux_ratio (max
    over the switches) records the jump.

    Returns a dict: theta (n_out, ncell), h (n_out, ncell), times, z (cell centres), converged, reason (None or str),
    cum_infiltration I_top (discrete top-face flux integrated over the accepted steps: q_top under the flux condition,
    the Dirichlet face flux otherwise), cum_drainage O_bot (bottom-face flux), cum_runoff (q_top t - I_top; None for a
    Dirichlet top), storage_change dS = dz sum(theta_final - theta_init), mass_balance_error =
    |dS - (I_top - O_bot)| / max(I_top, 1e-30), max_post_ponding_flux_ratio (max top-face flux after the switch /
    q_top; None if never ponded), saturated_any (any cell with h >= 0 at any accepted state), front_depth (deepest cell
    centre with theta_final - theta_init > 0.02; None if none), bottom_wet (theta_final - theta_init > 0.01 in the
    bottom cell), ponded_from (first switch time or None), switch_flux_ratio (max over the switches of the Dirichlet
    face flux / q_top of the switch state; None if never ponded), n_switch_events (flux-to-ponded switches), n_unpond
    (ponded-to-flux switch backs), ponded_at_end, n_steps = n_steps_accepted, n_steps_rejected (non-converged,
    error-rejected and ponding-bisection attempts), n_picard_total (all nonlinear iterations including rejected
    attempts), t_reached."""
    ks, n, dz, h, top, bot, times = _setup(Ks_cells, p, L, t_end, h_init, q_top, h_top, bottom, h_bottom, out_times)
    if linearisation not in ('newton', 'picard'):
        raise ValueError("linearisation must be 'newton' or 'picard'")
    newton = linearisation == 'newton'
    kr_pond = float(vg_kr(h_pond, p))
    targets = np.union1d(times, [float(t_end)])
    theta_out = np.full((times.size, n), np.nan)
    h_out = np.full((times.size, n), np.nan)
    th, K, _, _ = _soil(h, p, ks)
    th_init = th.copy()
    cum_in = cum_out = 0.0
    ponded_from, q_post_max, sat_any, reason = None, -np.inf, bool(np.any(h >= 0)), None
    switch_ratio, rain, n_switch, n_unpond = None, (top[1] if top[0] == 'flux' else None), 0, 0
    flux_top, pond_top = top, ('dirichlet', float(h_pond), kr_pond)
    if top[0] == 'flux' and _surface_head(h[0], K[0], ks[0], kr_pond, top[1], dz) >= h_pond:
        switch_ratio = _dirichlet_flux_ratio(h[0], K[0], ks[0], kr_pond, h_pond, top[1], dz)
        top, ponded_from, n_switch = pond_top, 0.0, 1
    t, dt, k, n_acc, n_rej, n_it = 0.0, min(dt_init, dt_max), 0, 0, 0, 0
    th_prev, dt_prev = None, None                             # previous accepted step for the error predictor
    while k < targets.size:
        if n_acc + n_rej > max_steps:
            reason = 'step budget exceeded: %d accepted + %d rejected steps at t = %.6g' % (n_acc, n_rej, t)
            break
        t_next = targets[k]
        dt_try = min(dt, t_next - t)
        h_new, it, ok = _be_step(h, th, dt_try, dz, p, ks, top, bot, max_picard, tol_h, tol_r, newton)
        n_it += it
        if not ok:
            n_rej += 1
            dt = 0.5 * dt_try
            if dt < dt_min:
                reason = 'nonlinear iteration failed for dt < dt_min = %g at t = %.6g' % (dt_min, t)
                break
            continue
        th_new, K_new, _, _ = _soil(h_new, p, ks)
        if top[0] == 'flux' and _surface_head(h_new[0], K_new[0], ks[0], kr_pond, top[1], dz) > h_pond:
            n_rej += 1
            ratio = _dirichlet_flux_ratio(h[0], K[0], ks[0], kr_pond, h_pond, top[1], dz)
            if ratio - 1.0 > switch_tol and 0.5 * dt_try >= dt_min:   # bisect the switch time (flux continuity)
                dt = 0.5 * dt_try
                continue
            top, n_switch = pond_top, n_switch + 1
            ponded_from = t if ponded_from is None else ponded_from
            switch_ratio = ratio if switch_ratio is None else max(switch_ratio, ratio)
            th_prev = None
            continue                                          # redo the step with the ponded Dirichlet top
        dt_next = dt * (1.5 if it <= grow_iters else (0.7 if it >= shrink_iters else 1.0))
        if tol_lte is not None and th_prev is not None:
            r = dt_try / dt_prev
            lte = r * np.abs(th_new - (th + r * (th - th_prev))).max()
            if lte > 2.0 * tol_lte and dt_try > dt_min:
                n_rej += 1
                dt = max(dt_min, dt_try * max(0.3, 0.9 * np.sqrt(tol_lte / lte)))
                continue
            dt_next = min(dt_next, dt_try * max(0.3, 0.9 * np.sqrt(tol_lte / max(lte, 1e-300))))
        q = _fluxes(h_new, K_new, dz, ks, top, bot)[0]
        if top is pond_top and rain is not None and q[0] > rain * (1.0 + switch_tol) and n_unpond < max_unpond:
            n_rej += 1                                        # infiltrability exceeds the rain: back to the flux top
            top, n_unpond, th_prev = flux_top, n_unpond + 1, None
            continue
        cum_in += q[0] * dt_try
        cum_out += q[-1] * dt_try
        if ponded_from is not None:
            q_post_max = max(q_post_max, q[0])
        sat_any = sat_any or bool(np.any(h_new >= 0))
        t += dt_try
        th_prev, dt_prev = th, dt_try
        h, th, K = h_new, th_new, K_new                       # K of the current state (used by the ponding bisection)
        n_acc += 1
        if t_next - t <= 1e-9 * t_next:
            t = t_next
            idx = np.searchsorted(times, t_next)
            if idx < times.size and times[idx] == t_next:
                theta_out[idx], h_out[idx] = th, h
            k += 1
        dt = min(max(dt_next, dt_min), dt_max)
    storage_change = (th - th_init).sum() * dz
    wet = np.nonzero(th - th_init > 0.02)[0]
    z = (np.arange(n) + 0.5) * dz
    has_rain = q_top is not None
    return dict(theta=theta_out, h=h_out, times=times, z=z, converged=reason is None, reason=reason,
                cum_infiltration=cum_in, cum_drainage=cum_out,
                cum_runoff=float(q_top) * t - cum_in if has_rain else None, storage_change=storage_change,
                mass_balance_error=abs(storage_change - (cum_in - cum_out)) / max(cum_in, 1e-30),
                max_post_ponding_flux_ratio=(q_post_max / float(q_top) if ponded_from is not None and has_rain
                                             and np.isfinite(q_post_max) else None),
                saturated_any=sat_any, front_depth=float(z[wet[-1]]) if wet.size else None,
                bottom_wet=bool(th[-1] - th_init[-1] > 0.01), ponded_from=ponded_from,
                switch_flux_ratio=None if switch_ratio is None else float(switch_ratio), n_switch_events=n_switch,
                n_unpond=n_unpond, ponded_at_end=top is pond_top, n_steps=n_acc,
                n_steps_accepted=n_acc, n_steps_rejected=n_rej, n_picard_total=n_it, t_reached=t)


# ------------------------------------------------------------------------------------------------ independent reference
def richards_mol_reference(Ks_cells, p, L, t_end, h_init, q_top=None, h_top=None, h_pond=0.0, bottom='free',
                           h_bottom=None, out_times=None, rtol=1e-6, atol=1e-8, c_floor=1e-12):
    """Method-of-lines h-form reference: dh_i/dt = (q_{i-1/2} - q_{i+1/2}) / (dz max(C(h_i), c_floor)) on the same
    cell grid and face fluxes as the main solver, integrated by solve_ivp(method='BDF', rtol, atol) with a tridiagonal
    Jacobian sparsity pattern. The flux-to-ponding switch is a terminal event (surface head reaching h_pond) followed
    by a restart with the Dirichlet top; c_floor only matters for saturated cells (C -> 0 as h -> 0), so the h-form is
    meant for unsaturated runs. Returns dict(theta, h, times, ponded_from, success, reason) with reason None or the
    integrator's message on failure (outputs not reached are NaN)."""
    ks, n, dz, h, top, bot, times = _setup(Ks_cells, p, L, t_end, h_init, q_top, h_top, bottom, h_bottom, out_times)
    kr_pond = float(vg_kr(h_pond, p))
    pattern = diags([np.ones(n - 1), np.ones(n), np.ones(n - 1)], [-1, 0, 1])

    def rhs(t, hh, top_bc):
        th, K, _, C = _soil(hh, p, ks)
        q = _fluxes(hh, K, dz, ks, top_bc, bot)[0]
        return (q[:-1] - q[1:]) / (dz * np.maximum(C, c_floor))

    def ponding(t, hh, top_bc):
        K0 = _soil(hh[:1], p, ks[:1])[1]
        return _surface_head(hh[0], K0[0], ks[0], kr_pond, top_bc[1], dz) - h_pond

    ponding.terminal, ponding.direction = True, 1
    h_out = np.full((times.size, n), np.nan)
    t0, ponded_from, reason = 0.0, None, None
    if top[0] == 'flux' and ponding(0.0, h, top) >= 0.0:
        top, ponded_from = ('dirichlet', float(h_pond), kr_pond), 0.0
    while True:
        t_eval = times[times > t0]
        if t_eval.size == 0:
            break
        sol = solve_ivp(rhs, (t0, float(t_end)), h, method='BDF', t_eval=t_eval, rtol=rtol, atol=atol,
                        jac_sparsity=pattern, events=[ponding] if top[0] == 'flux' else None, args=(top,))
        if len(sol.t):                   # sol.y is an empty list (no .T) when a terminal event precedes every t_eval
            for ti, hi in zip(sol.t, np.asarray(sol.y).T):
                h_out[np.searchsorted(times, ti)] = hi
        if sol.status == 1:                                   # ponding event: restart with the Dirichlet top
            if not (sol.t_events and len(sol.t_events[0])):
                reason = 'solve_ivp reported a terminal event without event data'
                break
            t0, h = float(sol.t_events[0][0]), np.array(sol.y_events[0][0], dtype=float)
            top, ponded_from = ('dirichlet', float(h_pond), kr_pond), t0
            continue
        if not sol.success:
            reason = 'solve_ivp failed at t = %.6g: %s' % (sol.t[-1] if len(sol.t) else t0, sol.message)
        break
    return dict(theta=vg_theta(h_out, p), h=h_out, times=times, ponded_from=ponded_from, success=reason is None,
                reason=reason)


# ------------------------------------------------------------------------------------------------ batches
def _limit_blas_threads():
    """Pool initializer: one BLAS/OpenMP thread per worker (threadpoolctl if available, else nothing)."""
    try:
        from threadpoolctl import threadpool_limits
        global _THREAD_LIMITS
        _THREAD_LIMITS = threadpool_limits(limits=1)
    except ImportError:
        pass


def _run_one(task):
    ks, p, kwargs = task
    t0 = time.perf_counter()
    res = solve_richards_1d(ks, p, **kwargs)
    return res, time.perf_counter() - t0


def run_many(ks_cells_batch, p, n_workers=1, **solver_kwargs):
    """solve_richards_1d over a batch of Ks fields. n_workers > 1 uses a multiprocessing pool ('spawn' context, one
    BLAS thread per worker via threadpoolctl when installed) and falls back to serial execution if the pool cannot be
    started; the results are the same either way. Returns (list of result dicts, array of per-run wall seconds)."""
    tasks = [(np.asarray(ks, dtype=float), p, solver_kwargs) for ks in ks_cells_batch]
    out = None
    if n_workers > 1 and len(tasks) > 1:
        try:
            ctx = multiprocessing.get_context('spawn')
            with ctx.Pool(processes=min(int(n_workers), len(tasks)), initializer=_limit_blas_threads) as pool:
                out = pool.map(_run_one, tasks, chunksize=1)
        except (OSError, RuntimeError, ValueError) as err:                # e.g. no fork/spawn support, limits
            warnings.warn('run_many: multiprocessing unavailable (%s); running serially' % err)
            out = None
    if out is None:
        out = [_run_one(task) for task in tasks]
    return [r for r, _ in out], np.array([s for _, s in out])
