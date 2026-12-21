"""One-dimensional SH-wave site amplification of a damped layered soil column on an elastic half-space.

Transfer function |u_surface / u_rock-outcrop|(f) for vertically propagating SH waves through nlay layers of equal
thickness h = thickness / nlay (m) with uniform soil density rho (Mg/m^3) and hysteretic damping ratio xi, resting on a
half-space (shear-wave velocity vr in m/s, rho_r, xi_r). The complex shear modulus G* = rho vs^2 (1 + 2 i xi) gives the
complex velocity vs* = vs sqrt(1 + 2 i xi), the wavenumber k* = omega / vs* and the impedance Z* = rho vs* (time factor
e^{i omega t}, z positive downward, so the e^{+i k* z} wave travels upward and is the incident one).

Two independent implementations, which agree to about 1e-14 (Appendix A of the paper):

- site_amplification: the up- and down-going wave amplitude recursion of Kramer (1996, eq. 7.34-7.35); it gives the
  outputs of the site amplification task.
- propagator_matrix_amplification: 2x2 layer propagator (Thomson-Haskell transfer) matrices acting on the state
  [u, tau / omega] with displacement and stress continuity at the interfaces; the rock-outcrop motion is twice the
  incident amplitude in the half-space.

Both return an (N, nf) float array for vs (N, nlay) (a 1-D vs is one profile) and f (nf,) in Hz; f = 0 gives 1.
"""
import numpy as np


def site_amplification(vs, f, thickness=30.0, rho=1.9, xi=0.05, vr=800.0, rho_r=2.2, xi_r=0.01):
    """|surface / rock-outcrop| transfer function (Kramer 1996, eq. 7.34-7.35 recursion), vectorised over rows of vs.

    Layer j: u = A_j e^{i k_j z} + B_j e^{-i k_j z}; the free surface gives A_0 = B_0 = 1 (surface motion 2).
    Continuity of u and tau at the bottom of layer j with the impedance ratio alpha_j = Z_j / Z_{j+1} (last layer:
    Z_j / Z_rock):
        A_{j+1} = (A_j (1 + alpha_j) e^{i k_j h} + B_j (1 - alpha_j) e^{-i k_j h}) / 2
        B_{j+1} = (A_j (1 - alpha_j) e^{i k_j h} + B_j (1 + alpha_j) e^{-i k_j h}) / 2
    The outcrop motion is 2 A_rock, so |F| = |2 / (2 A_rock)| = |1 / A_rock|.
    """
    vs = np.atleast_2d(np.asarray(vs, dtype=float))
    f = np.atleast_1d(np.asarray(f, dtype=float))
    nlay = vs.shape[1]
    h = thickness / nlay
    omega = 2.0 * np.pi * f
    vs_c = vs * np.sqrt(1.0 + 2.0j * xi)
    vr_c = vr * np.sqrt(1.0 + 2.0j * xi_r)
    amp_a = np.ones((vs.shape[0], f.size), dtype=complex)
    amp_b = np.ones_like(amp_a)
    for j in range(nlay):
        kj = omega[None, :] / vs_c[:, j:j + 1]
        if j < nlay - 1:
            alpha = (rho * vs_c[:, j:j + 1]) / (rho * vs_c[:, j + 1:j + 2])
        else:
            alpha = (rho * vs_c[:, j:j + 1]) / (rho_r * vr_c)
        e1 = np.exp(1j * kj * h)
        e2 = np.exp(-1j * kj * h)
        amp_a, amp_b = (0.5 * amp_a * (1 + alpha) * e1 + 0.5 * amp_b * (1 - alpha) * e2,
                        0.5 * amp_a * (1 - alpha) * e1 + 0.5 * amp_b * (1 + alpha) * e2)
    return np.abs(1.0 / amp_a)


def propagator_matrix_amplification(vs, f, thickness=30.0, rho=1.9, xi=0.05, vr=800.0, rho_r=2.2, xi_r=0.01):
    """Independent |surface / rock-outcrop| transfer function from 2x2 SH-wave propagator matrices.

    State s = [u, tau / omega] with tau = G* du/dz. In a layer G* u'' = -rho omega^2 u, i.e. u'' + k*^2 u = 0, whose
    solution with initial data s(0) is s(h) = P s(0),
        P = [[cos(k* h), sin(k* h) / Z*], [-Z* sin(k* h), cos(k* h)]],   Z* = rho vs* = k* G* / omega,   det P = 1.
    u and tau are continuous across interfaces, so s_rock = P_{nlay-1} ... P_1 P_0 s_surface with s_surface = [1, 0]
    (unit surface motion, stress-free surface). In the half-space u = A e^{i k_r z} + B e^{-i k_r z} (A incident from
    below, B radiated downward) with tau / omega = i Z_r (A e^{i k_r z} - B e^{-i k_r z}), hence at the rock top
    A = (u_rock - i (tau_rock / omega) / Z_r) / 2 and the outcrop (free rock surface) motion is 2 A.
    """
    vs = np.atleast_2d(np.asarray(vs, dtype=float))
    f = np.atleast_1d(np.asarray(f, dtype=float))
    nlay = vs.shape[1]
    h = thickness / nlay
    omega = 2.0 * np.pi * f
    vs_c = vs * np.sqrt(1.0 + 2.0j * xi)                                   # complex velocity (N, nlay)
    z_c = rho * vs_c                                                       # complex impedance Z* = rho vs*
    z_r = rho_r * vr * np.sqrt(1.0 + 2.0j * xi_r)

    def layer(j):
        kh = omega[None, :] * h / vs_c[:, j, None]                          # k* h (N, nf)
        c, s = np.cos(kh), np.sin(kh)
        z = z_c[:, j, None]
        return np.stack([np.stack([c, s / z], -1), np.stack([-z * s, c], -1)], -2)   # (N, nf, 2, 2)

    m = layer(0)
    for j in range(1, nlay):
        m = layer(j) @ m                                                   # surface -> rock top
    u_rock, t_rock = m[..., 0, 0], m[..., 1, 0]                            # m @ [1, 0]
    return np.abs(1.0 / (u_rock - 1j * t_rock / z_r))
