"""Diagnosis models of Section IV-B: which part of TF-QuanONet carries its error.

Notation: D = 32, FNN = layers.EnsembleFNN, gamma_B(y) = layers.trunk_input (Fourier features, B trainable here).
A classical trunk state is t_hat(y) = t / ||t|| in C^D with t = act(FNN(gamma_B(y))) of 2D outputs read as
t_re + i t_im (circuits.unit_state). A classical branch gives K angles a(x) = FNN(x) for the isospectral rotations
R_k(a_k) = exp(a_k G_k) of circuits.rotate_all. Every model reads out f = sum_i h_i |w_i|^2 + c with the member's
observable diagonal h (circuits.observable_range), so each one keeps the spectrum of the TF-QuanONet observable.

- ClassicalBranchClassicalTrunk: w = R(a(x)) t_hat(y). Member draws: branch FNN, trunk FNN, generators; B from the
  member's Fourier seed.
- ClassicalBranchCircuitTrunk: w = R(a(x)) psi_t(y) with psi_t the TF-QuanONet trunk circuit of d_t blocks. Member
  draws: branch FNN, generators, circuit. C-ISO is this model with the GeoQNO encoder shape (controls.py).
- CircuitBranchClassicalTrunk: w = U_b(x) t_hat(y) with a TF-QuanONet branch circuit of d_b blocks run on the classical
  trunk state. Member draws: trunk FNN, circuit; B from the member's Fourier seed.
- Fixed frequencies (fix_encoding): a TF-QuanONet built with zero encoding biases whose encoding weights stay at
  lambda0 and whose encoding biases stay at 0 (not trained, no weight decay); 1,801 of its 2,401 parameters train.
- Random observable (random_diagonal): a TF-QuanONet whose observable diagonal is replaced by D independent U(lb, ub)
  values of the member's own range, drawn in float64 from a CPU generator seeded with the member's auxiliary seed.

Weight decay (all three classes): dense weight matrices, B and the encoding weights tf_w.
"""
import torch
import torch.nn as nn

from src.circuits import (BLOCK_PARAMS, DIM, CircuitBlocks, decays_hybrid, draw_generators, observable_diags,
                          probabilities, rotate_all, unit_state)
from src.layers import EnsembleFNN, activation_fn, dense_count, fnn_dims, fourier_matrix, trunk_input


def classical_branch_classical_trunk_count(m_in, d_in, depth, width, n_gen, m_f, d_y=1):
    return (dense_count(fnn_dims(m_in, width, depth, n_gen)) + dense_count(fnn_dims(d_in, width, depth, 2 * DIM))
            + m_f * d_y + 4 * DIM * n_gen + 1)


def classical_branch_circuit_trunk_count(m_in, depth, width, n_gen, d_t):
    return dense_count(fnn_dims(m_in, width, depth, n_gen)) + 4 * DIM * n_gen + BLOCK_PARAMS * d_t + 1


def circuit_branch_classical_trunk_count(d_in, depth, width, m_f, d_b, d_y=1):
    return dense_count(fnn_dims(d_in, width, depth, 2 * DIM)) + m_f * d_y + BLOCK_PARAMS * d_b + 1


def _generators(seeds):
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError('at least one member')
    return [torch.Generator().manual_seed(s) for s in seeds]


def _per_member_count(model):
    return int(sum(p[0].numel() for p in model.parameters()))


class ClassicalBranchClassicalTrunk(nn.Module):
    """Classical branch angles rotating a classical trunk state (module docstring)."""

    def __init__(self, depth, width, n_gen, m_in, m_f, sigma_f, activation, seeds, fourier_seeds, *, ham_bounds, d_y=1,
                 dtype=torch.float64, device='cpu'):
        super().__init__()
        gens = _generators(seeds)
        E = len(gens)
        if len(ham_bounds) != E or len(fourier_seeds) != E:
            raise ValueError('one Fourier seed and one observable range per member')
        self.branch = EnsembleFNN(fnn_dims(m_in, width, depth, n_gen), gens, activation, dtype, device)
        self.trunk = EnsembleFNN(fnn_dims(2 * int(m_f), width, depth, 2 * DIM), gens, activation, dtype, device)
        gp, gq = draw_generators(gens, n_gen, dtype, device)
        self.gen_p, self.gen_q = nn.Parameter(gp), nn.Parameter(gq)
        self.B = nn.Parameter(fourier_matrix(m_f, sigma_f, fourier_seeds, d_y, dtype, device))
        self.register_buffer('lam', observable_diags(ham_bounds, dtype, device))
        self.bias = nn.Parameter(torch.zeros(E, dtype=dtype, device=device))
        self.act = activation_fn(activation)
        self.E, self.d_y, self.n_gen = E, int(d_y), int(n_gen)
        self.ham_bounds = [tuple(float(v) for v in hb) for hb in ham_bounds]

    @property
    def param_count(self):
        return _per_member_count(self)

    decays = staticmethod(decays_hybrid)

    def trunk_state(self, y):
        return unit_state(self.act(self.trunk(trunk_input(y, self.E, self.d_y, self.B))))

    def forward(self, x, y):
        w = rotate_all(self.trunk_state(y), self.branch(x), self.gen_p, self.gen_q)
        return (probabilities(w) * self.lam[:, None, :]).sum(-1) + self.bias[:, None]


class ClassicalBranchCircuitTrunk(nn.Module):
    """Classical branch angles rotating the state of a circuit trunk (module docstring)."""

    def __init__(self, depth, width, n_gen, m_in, activation, seeds, *, d_t, lambda0s, phase_inits, ham_bounds, d_y=1,
                 dtype=torch.float64, device='cpu'):
        super().__init__()
        gens = _generators(seeds)
        E = len(gens)
        if len(ham_bounds) != E:
            raise ValueError('one observable range per member')
        self.branch = EnsembleFNN(fnn_dims(m_in, width, depth, n_gen), gens, activation, dtype, device)
        gp, gq = draw_generators(gens, n_gen, dtype, device)
        self.gen_p, self.gen_q = nn.Parameter(gp), nn.Parameter(gq)
        self.circ = CircuitBlocks(d_t, [int(d_y)] * E, lambda0s, phase_inits, gens, dtype, device)
        self.register_buffer('lam', observable_diags(ham_bounds, dtype, device))
        self.bias = nn.Parameter(torch.zeros(E, dtype=dtype, device=device))
        self.E, self.n_gen, self.d_t = E, int(n_gen), int(d_t)
        self.ham_bounds = [tuple(float(v) for v in hb) for hb in ham_bounds]

    @property
    def param_count(self):
        return _per_member_count(self)

    decays = staticmethod(decays_hybrid)

    def forward(self, x, y):
        if y.dim() == 2:
            y = y.unsqueeze(0).expand(self.E, -1, -1)
        w = rotate_all(self.circ.state_from_zero(y), self.branch(x), self.gen_p, self.gen_q)
        return (probabilities(w) * self.lam[:, None, :]).sum(-1) + self.bias[:, None]


class CircuitBranchClassicalTrunk(nn.Module):
    """A circuit branch run on a classical trunk state (module docstring)."""

    def __init__(self, depth, width, m_f, sigma_f, activation, seeds, fourier_seeds, *, d_b, m_in, lambda0s,
                 phase_inits, ham_bounds, d_y=1, dtype=torch.float64, device='cpu'):
        super().__init__()
        gens = _generators(seeds)
        E = len(gens)
        if len(ham_bounds) != E or len(fourier_seeds) != E:
            raise ValueError('one Fourier seed and one observable range per member')
        self.trunk = EnsembleFNN(fnn_dims(2 * int(m_f), width, depth, 2 * DIM), gens, activation, dtype, device)
        self.B = nn.Parameter(fourier_matrix(m_f, sigma_f, fourier_seeds, d_y, dtype, device))
        self.circ = CircuitBlocks(d_b, [int(m_in)] * E, lambda0s, phase_inits, gens, dtype, device)
        self.register_buffer('hdiag', observable_diags(ham_bounds, dtype, device))
        self.bias = nn.Parameter(torch.zeros(E, dtype=dtype, device=device))
        self.act = activation_fn(activation)
        self.E, self.d_y, self.d_b = E, int(d_y), int(d_b)
        self.ham_bounds = [tuple(float(v) for v in hb) for hb in ham_bounds]

    @property
    def param_count(self):
        return _per_member_count(self)

    decays = staticmethod(decays_hybrid)

    def trunk_state(self, y):
        return unit_state(self.act(self.trunk(trunk_input(y, self.E, self.d_y, self.B))))

    def forward(self, x, y):
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.E, -1, -1)
        psi = self.circ.apply_to(self.trunk_state(y), x)
        return (probabilities(psi) * self.hdiag[:, None, :]).sum(-1) + self.bias[:, None]


def fix_encoding(model):
    """Fixed frequencies: the TF-QuanONet's encoding biases are set to 0, and encoding weights and biases stop
    training (requires_grad False: no gradient, no update, no weight decay)."""
    with torch.no_grad():
        model.tf_b.zero_()
    model.tf_w.requires_grad_(False)
    model.tf_b.requires_grad_(False)
    return model


def random_diagonal(model, e, seed):
    """Random observable: member e's diagonal <- D i.i.d. U(lb, ub) of its own range (float64 draws from `seed`)."""
    lb, ub = model.ham_bounds[e]
    g = torch.Generator().manual_seed(int(seed))
    h = float(lb) + (float(ub) - float(lb)) * torch.rand(model.hdiag.shape[1], generator=g, dtype=torch.float64)
    with torch.no_grad():
        model.hdiag[e].copy_(h.to(device=model.hdiag.device, dtype=model.hdiag.dtype))
    return model
