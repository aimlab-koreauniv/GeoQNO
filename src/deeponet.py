"""DeepONet with a separate latent width, an ensemble of E members.

f(x, y) = sum_k b_k(x) t_k(y) + c with the branch b = FNN(x) (no output activation) and the trunk t = act(FNN(y'))
of the trunk input y' = y (MLP trunk) or gamma(y) = [sin(2 pi B y), cos(2 pi B y)] (Fourier trunk, B fixed, not
trained and not counted). Both subnetworks have `depth` dense layers of hidden width `width` and `latent` outputs.

Initialisation of member e from torch.Generator().manual_seed(seeds[e]): the branch weight matrices layer by layer,
then the trunk weight matrices (Xavier normal), biases and c zero; B from the member's Fourier seed.
Parameter count: 1 + dense(m_in -> latent) + dense(d_in -> latent), with d_in = d_y (MLP) or 2 m_f (Fourier).
"""
import torch
import torch.nn as nn

from src.layers import activation_fn, decays_dense, dense_count, dense_stack, fnn_dims, fourier_matrix, trunk_input
from src.layers import xavier_normal


def deeponet_count(m_in, d_in, depth, width, latent):
    """Per-member parameter count of the DeepONet."""
    return 1 + dense_count(fnn_dims(m_in, width, depth, latent)) + dense_count(fnn_dims(d_in, width, depth, latent))


class DeepONetNet(nn.Module):
    """Branch and trunk networks of an E-member DeepONet (the trunk reads the prepared trunk input)."""

    def __init__(self, m_in, d_in, depth, width, latent, activation, generators, dtype=torch.float64, device='cpu'):
        super().__init__()
        generators = list(generators)
        E = len(generators)
        if E < 1:
            raise ValueError('at least one member')
        self.E, self.act = E, activation_fn(activation)
        b_dims, t_dims = fnn_dims(m_in, width, depth, latent), fnn_dims(d_in, width, depth, latent)
        bw = [torch.empty(E, i, o, dtype=dtype) for i, o in b_dims]
        tw = [torch.empty(E, i, o, dtype=dtype) for i, o in t_dims]
        for e, g in enumerate(generators):
            for W, (i, o) in zip(bw, b_dims):
                W[e] = xavier_normal(g, i, o, dtype)
            for W, (i, o) in zip(tw, t_dims):
                W[e] = xavier_normal(g, i, o, dtype)

        def zeros(dims):
            return nn.ParameterList([nn.Parameter(torch.zeros(E, o, dtype=dtype, device=device)) for _, o in dims])
        self.branch_weights = nn.ParameterList([nn.Parameter(W.to(device)) for W in bw])
        self.branch_biases = zeros(b_dims)
        self.trunk_weights = nn.ParameterList([nn.Parameter(W.to(device)) for W in tw])
        self.trunk_biases = zeros(t_dims)
        self.bias = nn.Parameter(torch.zeros(E, dtype=dtype, device=device))

    def forward(self, x, t_in):
        branch = dense_stack(x, self.branch_weights, self.branch_biases, self.act, self.E)
        trunk = self.act(dense_stack(t_in, self.trunk_weights, self.trunk_biases, self.act, self.E))
        return (branch * trunk).sum(-1) + self.bias[:, None]


class DeepONet(nn.Module):
    """E-member DeepONet (module docstring). fourier = (m_f, sigma_f) for a Fourier trunk, None for an MLP trunk.

    forward(x, y): x (B, m_in) or (E, B, m_in), y (B, d_y) or (E, B, d_y) -> (E, B)."""

    def __init__(self, m_in, d_in, depth, width, latent, activation, seeds, *, d_y=1, fourier=None, fourier_seeds=None,
                 dtype=torch.float64, device='cpu'):
        super().__init__()
        seeds = [int(s) for s in seeds]
        E = len(seeds)
        if fourier is not None:
            if int(d_in) != 2 * int(fourier[0]):
                raise ValueError(f'a Fourier trunk reads d_in = 2 m_f = {2 * int(fourier[0])} inputs, got {d_in}')
            if fourier_seeds is None or len(fourier_seeds) != E:
                raise ValueError('a Fourier trunk needs one Fourier seed per member')
        elif int(d_in) != int(d_y):
            raise ValueError(f'an MLP trunk reads the d_y = {d_y} query coordinates, got d_in = {d_in}')
        self.E, self.d_y, self.fourier = E, int(d_y), fourier
        self.net = DeepONetNet(m_in, d_in, depth, width, latent, activation,
                               [torch.Generator().manual_seed(s) for s in seeds], dtype, device)
        if fourier is not None:
            self.register_buffer('B', fourier_matrix(fourier[0], fourier[1], fourier_seeds, d_y, dtype, device))
        self._count = deeponet_count(m_in, d_in, depth, width, latent)

    @property
    def param_count(self):
        return self._count

    decays = staticmethod(decays_dense)

    def forward(self, x, y):
        return self.net(x, trunk_input(y, self.E, self.d_y, getattr(self, 'B', None)))
