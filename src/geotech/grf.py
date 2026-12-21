"""Gaussian random fields of the input functions.

Both tasks draw a zero-mean Gaussian random field g on the normalized depth [0, 1] with the squared-exponential
covariance sigma^2 exp(-(x - x')^2 / (2 ell^2)). The fields are sampled on the fine grid X_FINE (1,024 points) from
the eigendecomposition K = V diag(w) V^T of the covariance matrix of that grid: g = z diag(sqrt(max(w, 0))) V^T, with
one row z of independent standard normal numbers per field, drawn in one call rng.standard_normal((n, 1024)) for all
fields of a split. Negative round-off eigenvalues are set to zero. Values at sensors, solver cells or layer midpoints
are read from the fine field by linear interpolation (sensor_values).

Reproducibility: the data are defined with one BLAS thread, so the eigendecomposition and the product run inside
threadpool_limits(1) whatever the caller's setting. With several threads the eigenvectors of the numerically zero
eigenvalues and the summation order change; the fields then move by about 1e-7, which changes stored float32 values in
their last bit. For the same reason the construction itself is part of the data: another eigensolver, a truncated
expansion, a Cholesky factor, another order of the product or drawing the fields one at a time gives other values.
"""
import numpy as np
from threadpoolctl import threadpool_limits

X_FINE = np.linspace(0.0, 1.0, 1024)                       # fine grid of every field (normalized depth)


class GRFSampler:
    """Samples with covariance sigma^2 exp(-(xi - xj)^2 / (2 ell^2)) on the grid x; the eigendecomposition is computed
    once, with one BLAS thread, and negative eigenvalues are clipped to 0."""

    def __init__(self, x, ell, sigma):
        x = np.asarray(x, dtype=float).ravel()
        d = x[:, None] - x[None, :]
        k = sigma ** 2 * np.exp(-0.5 * (d / ell) ** 2)
        with threadpool_limits(1):
            w, self.v = np.linalg.eigh(k)
        self.sw = np.sqrt(np.clip(w, 0.0, None))
        self.n = x.size

    def sample(self, n, rng):
        z = rng.standard_normal((n, self.n))
        with threadpool_limits(1):
            return (z * self.sw) @ self.v.T


_SAMPLERS = {}


def sample_grf(n, sigma, ell, rng):
    """(n, 1024) fields on X_FINE; the sampler of each (sigma, ell) is kept for the process."""
    key = (float(sigma), float(ell))
    if key not in _SAMPLERS:
        _SAMPLERS[key] = GRFSampler(X_FINE, ell, sigma)
    return _SAMPLERS[key].sample(n, rng)


def sensor_values(fields, x_fine, z):
    """(n, z.size) linear interpolation of each row of fields (n, x_fine.size) onto the positions z.

    np.interp row by row, written out: x_fine must be strictly increasing; z outside the grid takes the end values."""
    fields = np.asarray(fields, dtype=float)
    x_fine = np.asarray(x_fine, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    if fields.ndim != 2 or fields.shape[1] != x_fine.size:
        raise ValueError(f'fields {fields.shape} must be (n, {x_fine.size})')
    if x_fine.size < 2 or np.any(np.diff(x_fine) <= 0.0):
        raise ValueError('x_fine must be strictly increasing with at least two points')
    lo = np.clip(np.searchsorted(x_fine, z, side='right') - 1, 0, x_fine.size - 2)
    t = np.clip((z - x_fine[lo]) / (x_fine[lo + 1] - x_fine[lo]), 0.0, 1.0)
    return fields[:, lo] * (1.0 - t) + fields[:, lo + 1] * t
