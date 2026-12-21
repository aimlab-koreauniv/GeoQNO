"""Statistics used in the paper.

A comparison of model A with model B uses one error per draw and model: the pooled relative L2 error of each of the
two initializations, averaged on the error scale. The effect on draw j is r_j = log e_A(j) - log e_B(j), and the error
ratio exp(mean r_j) summarizes the comparison with a t-interval over draws.

- Exploratory comparisons are labeled 'lower' or 'higher' when the 95% interval lies below or above one, and
  otherwise 'no difference shown' (compare).
- Confirmation comparisons are labeled by their Holm-adjusted p-value over the family of the stage: 'lower' or
  'higher' when it is below 0.05, in the direction of the ratio (confirm, holm_label).
- A Bonferroni interval at level 1 - 0.05 / K is reported for a family of K comparisons (ci_corrected).

A run that fails (a non-finite error) receives the error of the mean predictor of its draw; no run fails in the paper.
"""
import math

import numpy as np
from scipy import stats

ALPHA = 0.05
SD_ZERO_TOL = 1e-12  # a draw-level SD at or below 1e-12 * max(1, |mean|) is a constant ratio: no interval
LABELS = ('lower', 'higher', 'no difference shown')


def draw_log_ratios(err_a, err_b, mean_pred_err=None):
    """Per-draw log ratios of two models from (n_draws, n_inits) errors (rows paired by draw).

    Each model is averaged over its own initializations on the error scale before the log ratio. Non-finite errors
    (failed runs) are replaced by mean_pred_err[draw] and counted; without mean_pred_err they raise ValueError.
    """
    ea, eb = np.array(err_a, dtype=float), np.array(err_b, dtype=float)
    if ea.ndim != 2 or eb.ndim != 2 or ea.shape[0] != eb.shape[0] or min(ea.shape + eb.shape) < 1:
        raise ValueError('err_a and err_b must be 2-D (n_draws, n_inits) with the same n_draws and >= 1 init')
    if mean_pred_err is not None:
        mp = np.asarray(mean_pred_err, dtype=float)
        if mp.shape != (ea.shape[0],) or not np.all(np.isfinite(mp)) or np.any(mp <= 0):
            raise ValueError(f'mean_pred_err must be a finite, positive array of shape ({ea.shape[0]},)')
    fail_a, fail_b = ~np.isfinite(ea), ~np.isfinite(eb)
    if fail_a.any() or fail_b.any():
        if mean_pred_err is None:
            raise ValueError('failed (non-finite) runs need mean_pred_err (n_draws,) to fill them')
        ea[fail_a] = np.broadcast_to(mp[:, None], ea.shape)[fail_a]
        eb[fail_b] = np.broadcast_to(mp[:, None], eb.shape)[fail_b]
    if np.any(ea <= 0) or np.any(eb <= 0):
        raise ValueError('errors must be positive')
    m_a, m_b = ea.mean(axis=1), eb.mean(axis=1)
    return {'log_ratio': np.log(m_a) - np.log(m_b), 'mean_err_a': m_a, 'mean_err_b': m_b,
            'n_failed_a': int(fail_a.sum()), 'n_failed_b': int(fail_b.sum())}


def summarize(log_ratios, n_tests=1, alpha=ALPHA):
    """Ratio exp(mean), its 95% and 90% t-intervals, the Bonferroni interval at level 1 - alpha / n_tests, the
    two-sided one-sample t p-value for ratio = 1 and the number of draws with r_j < 0.

    A constant ratio (SD zero to rounding) is 'degenerate': its intervals and p-value are NaN.
    """
    d = np.asarray(log_ratios, dtype=float)
    if d.ndim != 1 or d.size < 2 or not np.all(np.isfinite(d)):
        raise ValueError('need >= 2 finite per-draw log ratios (fill failed runs first)')
    n = d.size
    m, sd = float(d.mean()), float(d.std(ddof=1))
    degenerate = not (math.isfinite(sd) and sd > SD_ZERO_TOL * max(1.0, abs(m)))
    se = math.nan if degenerate else sd / math.sqrt(n)

    def ci(level):
        if degenerate:
            return [math.nan, math.nan]
        t = stats.t.ppf(1 - (1 - level) / 2, n - 1)
        return [math.exp(m - t * se), math.exp(m + t * se)]

    p = math.nan if degenerate else float(2 * stats.t.sf(abs(m / se), n - 1))
    return {'n_draws': int(n), 'mean_log_ratio': m, 'sd': sd, 'se': se, 'ratio': math.exp(m), 'ci95': ci(0.95),
            'ci90': ci(0.90), 'corrected_level': 1 - alpha / n_tests, 'ci_corrected': ci(1 - alpha / n_tests),
            'p': p, 'lower_draws': int((d < 0).sum()), 'degenerate': degenerate, 'log_ratio_by_draw': d.tolist()}


def holm(p_values):
    """Holm step-down adjusted p-values, in the input order, capped at 1."""
    p = np.asarray(p_values, dtype=float)
    k = p.size
    order = np.argsort(p, kind='stable')
    adj = np.empty(k)
    adj[order] = np.minimum(1.0, np.maximum.accumulate((k - np.arange(k)) * p[order]))
    return adj


def interval_label(ci):
    """'lower' / 'higher' when the ratio interval lies below / above one, else 'no difference shown'."""
    lo, hi = ci
    return LABELS[0] if hi < 1 else LABELS[1] if lo > 1 else LABELS[2]


def holm_label(ratio, p_holm, alpha=ALPHA):
    """Confirmation label: 'lower' / 'higher' when the Holm-adjusted p-value is below alpha, by the ratio's side."""
    if p_holm < alpha and ratio < 1:
        return LABELS[0]
    if p_holm < alpha and ratio > 1:
        return LABELS[1]
    return LABELS[2]


def compare(err_a, err_b, mean_pred_err=None, alpha=ALPHA):
    """Exploratory comparison of model A with model B: summarize(...) of the per-draw log ratios plus the label of the
    95% interval (decided on the log scale), the mean errors and the failure counts."""
    lr = draw_log_ratios(err_a, err_b, mean_pred_err)
    out = summarize(lr['log_ratio'], alpha=alpha)
    if out['degenerate']:
        out['label'] = 'degenerate'
    else:
        t95 = stats.t.ppf(1 - alpha / 2, out['n_draws'] - 1)
        lo, hi = out['mean_log_ratio'] - t95 * out['se'], out['mean_log_ratio'] + t95 * out['se']
        out['label'] = LABELS[0] if hi < 0 else LABELS[1] if lo > 0 else LABELS[2]
    out.update(mean_err_a=float(lr['mean_err_a'].mean()), mean_err_b=float(lr['mean_err_b'].mean()),
               n_failed_a=lr['n_failed_a'], n_failed_b=lr['n_failed_b'])
    return out


def confirm(log_ratios_by_comparison, alpha=ALPHA):
    """Confirmation family {name: per-draw log ratios}: summarize(...) with the Bonferroni level of the family, Holm
    p-values over the whole family (input order) and the Holm labels."""
    names = list(log_ratios_by_comparison)
    k = len(names)
    res = {name: summarize(log_ratios_by_comparison[name], n_tests=k, alpha=alpha) for name in names}
    adj = holm([1.0 if res[n]['degenerate'] else res[n]['p'] for n in names])
    for name, p_adj in zip(names, adj):
        res[name]['p_holm'] = float(p_adj)
        res[name]['label'] = holm_label(res[name]['ratio'], p_adj, alpha)
    return res


def answer(labels):
    """Answer of one setting of the same-encoder controls: an independent gain of the quantum architecture is shown
    only if GeoQNO is 'lower' than every control, and none if it is 'higher' than any."""
    labels = list(labels)
    if labels and all(x == 'lower' for x in labels):
        return 'independent gain shown'
    if any(x == 'higher' for x in labels):
        return 'no independent gain'
    return 'no conclusion'
