"""Same-encoder controls of GeoQNO (Section VI-D): GeoQNO's encoder with a classical model in place of its circuits.

Both controls take the encoder shape of the selected GeoQNO of the same task (input, enc_depth, enc_width, K and the
activation) and are tuned and budget-fitted on their own (budget.c_don_arch, budget.c_iso_arch).

- C-DON (EncoderDeepONet): z = Enc(x) in R^K, then a DeepONet (deeponet.DeepONet) whose branch reads z:
  f = sum_k b_k(z) t_k(y) + c. The encoder of member e is drawn from torch.Generator().manual_seed(init_seed_e), the
  DeepONet from its head seed (and B from its Fourier seed for a Fourier trunk). Weight decay: dense weight matrices.
- C-ISO (EncoderIsospectral): the classical-branch circuit-trunk model (ladder.ClassicalBranchCircuitTrunk) whose
  branch network has GeoQNO's one-hidden-layer encoder shape: K angles rotate the trunk circuit state by K isospectral
  rotations, so the observable keeps the spectrum of GeoQNO's. Weight decay: dense weight matrices and tf_w.
"""
import torch
import torch.nn as nn

from src.deeponet import DeepONet
from src.layers import EnsembleFNN, decays_dense
from src.ladder import ClassicalBranchCircuitTrunk


class EncoderDeepONet(nn.Module):
    """C-DON (module docstring). enc_dims: the encoder's layer shapes, ending in K outputs.

    forward(x, y): x (B, m_in) or (E, B, m_in), y (B, d_y) or (E, B, d_y) -> (E, B)."""

    def __init__(self, enc_dims, enc_activation, depth, width, latent, d_in, activation, init_seeds, head_seeds, *,
                 d_y=1, fourier=None, fourier_seeds=None, dtype=torch.float64, device='cpu'):
        super().__init__()
        init_seeds, head_seeds = [int(s) for s in init_seeds], [int(s) for s in head_seeds]
        if not init_seeds or len(init_seeds) != len(head_seeds):
            raise ValueError('one encoder seed and one head seed per member (at least one member)')
        K = int(enc_dims[-1][1])
        gens = [torch.Generator().manual_seed(s) for s in init_seeds]
        self.enc = EnsembleFNN(enc_dims, gens, enc_activation, dtype, device)
        self.don = DeepONet(K, d_in, depth, width, latent, activation, head_seeds, d_y=d_y, fourier=fourier,
                            fourier_seeds=fourier_seeds, dtype=dtype, device=device)
        self.E = len(init_seeds)

    @property
    def param_count(self):
        return int(self.enc.param_count + self.don.param_count)

    decays = staticmethod(decays_dense)

    def forward(self, x, y):
        return self.don(self.enc(x), y)


class EncoderIsospectral(ClassicalBranchCircuitTrunk):
    """C-ISO (module docstring): the branch network is GeoQNO's encoder shape, m_in -> enc_width -> K angles."""

    def __init__(self, m_in, enc_width, K, activation, seeds, *, d_t, lambda0s, phase_inits, ham_bounds, d_y=1,
                 dtype=torch.float64, device='cpu'):
        super().__init__(2, enc_width, K, m_in, activation, seeds, d_t=d_t, lambda0s=lambda0s,
                         phase_inits=phase_inits, ham_bounds=ham_bounds, d_y=d_y, dtype=dtype, device=device)
