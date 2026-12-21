"""GeoQNO: data re-uploading quantum neural operator, an ensemble of E members.

f(x, y) = <psi_t(y)| U_b(z)^H H U_b(z) |psi_t(y)> + c with z = Enc(x) in R^K:
- Enc is a dense encoder with layers [(m_in, K)] (enc_depth 1, linear) or [(m_in, enc_width), (enc_width, K)]
  (enc_depth 2, one hidden layer with the activation); Xavier-normal weights, zero biases.
- psi_t(y) is the trunk circuit: d_t blocks (circuits.CircuitBlocks) started from |0> that encode the query y.
- U_b(z) is the branch circuit: d_b blocks run on psi_t whose 5 * d_b encoding slots read the K features cyclically
  (slot s reads z_{s mod K}), so every feature is re-uploaded uploads = 5 * d_b / K times; K must divide 5 * d_b.
- H is the member's diagonal observable (buffer 'hdiag', circuits.observable_range) and c the output constant 'bias'.

Member e is drawn from torch.Generator().manual_seed(seeds[e]) in this order: encoder weight matrices, trunk circuit
(ansatz angles, then encoding biases), branch circuit (ansatz angles, then encoding biases). Parameter count:
encoder + 40 (d_t + d_b) + 1. Weight decay acts on the encoder weight matrices and on both tf_w.
"""
import torch
import torch.nn as nn

from src.circuits import BLOCK_PARAMS, N_QUBITS, CircuitBlocks, decays_hybrid, observable_diags, probabilities
from src.layers import EnsembleFNN, dense_count

ENC_DEPTHS = (1, 2)


def encoder_dims(m_in, K, enc_depth, enc_width):
    """Layer shapes of the encoder: [(m_in, K)] (linear) or [(m_in, enc_width), (enc_width, K)]."""
    if enc_depth == 1:
        return [(int(m_in), int(K))]
    if enc_depth == 2:
        if enc_width is None:
            raise ValueError('a one-hidden-layer encoder needs its width')
        return [(int(m_in), int(enc_width)), (int(enc_width), int(K))]
    raise ValueError(f'enc_depth {enc_depth!r}: use one of {ENC_DEPTHS} (linear, one hidden layer)')


def encoder_count(m_in, K, enc_depth, enc_width):
    return dense_count(encoder_dims(m_in, K, enc_depth, enc_width))


def geoqno_count(m_in, enc_depth, enc_width, K, d_t, d_b):
    """Per-member parameter count: encoder + 40 per circuit block + the output constant."""
    return encoder_count(m_in, K, enc_depth, enc_width) + BLOCK_PARAMS * (int(d_t) + int(d_b)) + 1


def uploads(d_b, K):
    """How many times each of the K features enters the 5 d_b branch slots (ValueError when uneven)."""
    slots, K = N_QUBITS * int(d_b), int(K)
    if K < 1 or slots < K or slots % K:
        raise ValueError(f'{slots} branch encoding slots cannot carry {K} features evenly')
    return slots // K


class GeoQNO(nn.Module):
    """E-member GeoQNO of one architecture (module docstring); lambda0s, phase_inits and ham_bounds per member.

    forward(x, y): x (B, m_in) or (E, B, m_in), y (B, d_y) or (E, B, d_y) -> (E, B)."""

    def __init__(self, enc_depth, enc_width, K, m_in, activation, seeds, *, d_t, d_b, lambda0s, phase_inits,
                 ham_bounds, d_y=1, dtype=torch.float64, device='cpu'):
        super().__init__()
        seeds = [int(s) for s in seeds]
        E = len(seeds)
        if E < 1 or len(ham_bounds) != E:
            raise ValueError('one seed and one observable range per member (at least one member)')
        uploads(d_b, K)
        gens = [torch.Generator().manual_seed(s) for s in seeds]
        self.enc = EnsembleFNN(encoder_dims(m_in, K, enc_depth, enc_width), gens, activation, dtype, device)
        self.trunk = CircuitBlocks(d_t, [int(d_y)] * E, lambda0s, phase_inits, gens, dtype, device)
        self.branch = CircuitBlocks(d_b, [int(K)] * E, lambda0s, phase_inits, gens, dtype, device)
        self.register_buffer('hdiag', observable_diags(ham_bounds, dtype, device))
        self.bias = nn.Parameter(torch.zeros(E, dtype=dtype, device=device))
        self.E, self.K, self.d_t, self.d_b = E, int(K), int(d_t), int(d_b)
        self.enc_depth, self.enc_width = int(enc_depth), None if enc_width is None else int(enc_width)
        self.ham_bounds = [tuple(float(v) for v in hb) for hb in ham_bounds]
        self._count = geoqno_count(m_in, enc_depth, enc_width, K, d_t, d_b)

    @property
    def param_count(self):
        return self._count

    decays = staticmethod(decays_hybrid)

    def forward(self, x, y):
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.E, -1, -1)
        if y.dim() == 2:
            y = y.unsqueeze(0).expand(self.E, -1, -1)
        psi = self.branch.apply_to(self.trunk.state_from_zero(y), self.enc(x))
        return (probabilities(psi) * self.hdiag[:, None, :]).sum(-1) + self.bias[:, None]
