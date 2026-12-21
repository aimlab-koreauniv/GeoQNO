"""TF-QuanONet: an ensemble of E five-qubit quantum neural operators with trainable encoding frequencies.

One register of 5 qubits runs n_blocks = 60 blocks (circuits.py): the first d_t = 60 - d_b blocks encode the query y,
the last d_b blocks encode the input function x. The 5 * d_t trunk slots read y[s mod d_y] and the 5 * d_b branch
slots read x[s mod m_in], so m_in must divide 5 * d_b. f(x, y) = <psi(x, y)| H |psi(x, y)> + c with the member's
diagonal observable H (circuits.observable_range). Every member has 60 * 40 + 1 = 2,401 parameters: ansatz (E, 1800),
tf_w and tf_b (E, 300, trunk slots first) and the output constant c ('bias').

Members may differ in input width, d_b, lambda0, phase init and observable range (a mixed ensemble); a member reads
the leading m_in columns of x. Member e is drawn from torch.Generator().manual_seed(seeds[e]): ansatz angles
U(-pi, pi), then the trunk encoding biases and the branch encoding biases (U(-pi, pi) each for phase init 'uniform',
zero for 'zero'); tf_w = lambda0.

Initialisation variants (one member at a time, used for the training changes of Section IV-A): scale_ansatz
multiplies the member's ansatz angles by a factor; loguniform_trunk_weights redraws its trunk encoding weights
log-uniformly on [low, high] from a float64 CPU generator seeded with `seed`.
"""
import numpy as np
import torch
import torch.nn as nn

from src.circuits import (BLOCK_PARAMS, N_QUBITS, SUBLAYERS, block_matrices, check_phase_init, check_range,
                          cnot_ring_matrix, complex_dtype, hadamard_matrix, observable_diag, sweep, tiles,
                          uniform_angles, zsign_matrix)

N_BLOCKS = 60
MEMBER_STATE = ('ansatz', 'tf_w', 'tf_b', 'bias', 'hdiag')


def tf_quanonet_count(n_blocks=N_BLOCKS):
    """Per-member parameter count: 40 per block and the output constant."""
    return BLOCK_PARAMS * int(n_blocks) + 1


class TFQuanONet(nn.Module):
    """E-member TF-QuanONet (module docstring); one entry per member in every list argument.

    forward(x, y): x (B, m) or (E, B, m) with m >= the widest member's m_in, y (B, d_y) or (E, B, d_y) -> (E, B)."""

    def __init__(self, widths, d_bs, lambda0s, phase_inits, ham_bounds, seeds, *, d_y=1, n_blocks=N_BLOCKS,
                 dtype=torch.float64, device='cpu'):
        super().__init__()
        seeds = [int(s) for s in seeds]
        E = len(seeds)
        if E < 1 or not (len(widths) == len(d_bs) == len(lambda0s) == len(phase_inits) == len(ham_bounds) == E):
            raise ValueError('one input width, d_b, lambda0, phase init, observable range and seed per member')
        n, n_blocks, d_y = N_QUBITS, int(n_blocks), int(d_y)
        n_slots, n_ans = n * n_blocks, 3 * n * SUBLAYERS * n_blocks
        self.widths, self.d_bs = [int(w) for w in widths], [int(d) for d in d_bs]
        self.d_ts = [n_blocks - d for d in self.d_bs]
        self.ham_bounds = [check_range(hb) for hb in ham_bounds]
        for w, d_b, d_t, init in zip(self.widths, self.d_bs, self.d_ts, phase_inits):
            check_phase_init(init)
            if not (d_b >= 1 and d_t >= 1 and tiles(n * d_b, w) and tiles(n * d_t, d_y)):
                raise ValueError(f'd_b {d_b} of {n_blocks} blocks: {w} branch inputs and {d_y} query coordinates '
                                 f'must fill the 5 d_b and 5 d_t encoding slots evenly')
        ansatz = torch.empty(E, n_ans, dtype=dtype)
        tf_w = torch.empty(E, n_slots, dtype=dtype)
        tf_b = torch.empty(E, n_slots, dtype=dtype)
        src = torch.empty(E, n_slots, dtype=torch.long)
        for e, (s, w, d_t, lam0, init) in enumerate(zip(seeds, self.widths, self.d_ts, lambda0s, phase_inits)):
            g = torch.Generator().manual_seed(s)
            n_t = n * d_t
            n_b = n_slots - n_t
            ansatz[e] = uniform_angles(g, n_ans, dtype)
            if init == 'uniform':
                bt, bb = uniform_angles(g, n_t, dtype), uniform_angles(g, n_b, dtype)
            else:
                bt, bb = torch.zeros(n_t, dtype=dtype), torch.zeros(n_b, dtype=dtype)
            tf_w[e] = float(lam0)
            tf_b[e] = torch.cat([bt, bb])
            src[e, :n_t] = torch.arange(n_t) % d_y                       # v = [y | x]: trunk slots read y
            src[e, n_t:] = d_y + torch.arange(n_b) % w                    # branch slots read x
        self.ansatz = nn.Parameter(ansatz.to(device))
        self.tf_w = nn.Parameter(tf_w.to(device))
        self.tf_b = nn.Parameter(tf_b.to(device))
        self.bias = nn.Parameter(torch.zeros(E, dtype=dtype, device=device))
        hdiag = np.stack([observable_diag(hb) for hb in self.ham_bounds])
        self.register_buffer('zsign', torch.tensor(zsign_matrix(), dtype=dtype, device=device))
        self.register_buffer('hdiag', torch.tensor(hdiag, dtype=dtype, device=device))
        self.register_buffer('hn', torch.tensor(hadamard_matrix(), dtype=torch.float64, device=device))
        self.register_buffer('ring', torch.tensor(cnot_ring_matrix(), dtype=torch.float64, device=device))
        self.register_buffer('src', src.to(device), persistent=False)
        self.E, self.d_y, self.n_blocks, self.m_max = E, d_y, n_blocks, max(self.widths)

    @property
    def param_count(self):
        return tf_quanonet_count(self.n_blocks)

    @staticmethod
    def decays(name):
        """Weight decay only on the encoding weights tf_w (ansatz angles and encoding biases are periodic angles)."""
        return name == 'tf_w'

    def member_state(self, k):
        """Member k's weights as float64 numpy arrays with a leading dimension of 1 (the shared constants zsign, hn
        and ring are left out)."""
        return {name: getattr(self, name).detach()[k:k + 1].to(device='cpu', dtype=torch.float64).numpy().copy()
                for name in MEMBER_STATE}

    def block_matrices(self):
        return block_matrices(self.ansatz, self.ring, self.hn)

    def encoder_angles(self, x, y):
        """(E, B, 5 * n_blocks) encoding angles [trunk | branch]."""
        dt = self.ansatz.dtype
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.E, -1, -1)
        if y.dim() == 2:
            y = y.unsqueeze(0).expand(self.E, -1, -1)
        if y.shape[-1] != self.d_y or x.shape[-1] < self.m_max:
            raise ValueError(f'inputs x ({x.shape[-1]}) / y ({y.shape[-1]}): need at least {self.m_max} branch '
                             f'columns and exactly {self.d_y} query coordinates')
        x, y = x[..., :self.m_max].to(dt), y.to(dt)
        v = torch.cat([y, x], dim=-1)
        idx = self.src[:, None, :].expand(-1, v.shape[1], -1)
        return torch.gather(v, 2, idx) * self.tf_w[:, None, :] + self.tf_b[:, None, :]

    def circuit_expectation(self, enc):
        """<psi| H_e |psi> per member for encoding angles enc (E, B, 5 * n_blocks) -> (E, B)."""
        E, B = enc.shape[0], enc.shape[1]
        D = self.hdiag.shape[1]
        phi = torch.full((E, B, D), 1.0 / np.sqrt(D), dtype=complex_dtype(self.ansatz.dtype), device=enc.device)
        phi = sweep(phi, enc, self.block_matrices(), self.zsign)
        prob = phi.real ** 2 + phi.imag ** 2
        return torch.bmm(prob, self.hdiag[:, :, None])[..., 0]

    def forward(self, x, y):
        return self.circuit_expectation(self.encoder_angles(x, y)) + self.bias[:, None]


def scale_ansatz(model, e, factor):
    """Multiply member e's ansatz angles by `factor`."""
    with torch.no_grad():
        model.ansatz[e] *= float(factor)


def loguniform_trunk_weights(model, e, low, high, seed):
    """Redraw member e's trunk encoding weights as exp(log low + (log high - log low) u), u ~ U(0, 1) in float64 from
    torch.Generator().manual_seed(seed), cast to the model dtype."""
    a, b = float(low), float(high)
    if not 0 < a < b:
        raise ValueError(f'log-uniform trunk weights need 0 < low < high, got {low}, {high}')
    n_t = N_QUBITS * model.d_ts[e]
    u = torch.rand(n_t, generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float64)
    with torch.no_grad():
        model.tf_w[e, :n_t] = torch.exp(np.log(a) + (np.log(b) - np.log(a)) * u).to(model.tf_w)
