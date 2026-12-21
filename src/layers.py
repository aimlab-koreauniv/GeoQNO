"""Dense ensemble networks and Fourier-feature trunk inputs shared by every model.

Every parameter carries the ensemble member on its leading dimension E, so E independent networks train in one
batched pass. Member e is drawn from its own CPU generator torch.Generator().manual_seed(seed_e): it does not depend
on the other members, and one seed gives the same numbers on every device (draw on the CPU, then move).

Dense networks: `depth` counts every dense layer, input and output layers included. Weight matrices are Xavier normal,
N(0, 2 / (fan_in + fan_out)), drawn in the model dtype layer by layer; biases start at zero. The activation acts
between layers and never after the last one.

Fourier-feature trunk input: gamma(y) = [sin(2 pi B y), cos(2 pi B y)] with B (E, m_f, d_y) ~ N(0, sigma_f^2), drawn in
float64 from the member's own Fourier seed and then cast to the model dtype.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIVATIONS = {'tanh': torch.tanh, 'relu': torch.relu, 'gelu': F.gelu, 'silu': F.silu}


def activation_fn(name):
    """The activation function called `name` (one of ACTIVATIONS)."""
    try:
        return ACTIVATIONS[name]
    except (KeyError, TypeError):
        raise ValueError(f'activation {name!r}: use one of {tuple(ACTIVATIONS)}') from None


def decays_dense(name):
    """Weight decay mask of the dense models: dense weight matrices only (never biases or the output constant)."""
    return 'weights.' in name


def fnn_dims(d_in, width, depth, d_out):
    """Layer shapes (fan_in, fan_out) of a dense network with `depth` layers (depth >= 2)."""
    if depth < 2:
        raise ValueError('depth counts the input and output layers, so it must be >= 2')
    return [(d_in, width)] + [(width, width)] * (depth - 2) + [(width, d_out)]


def dense_count(dims):
    """Weights and biases of dense layers with the given shapes."""
    return sum(i * o + o for i, o in dims)


def xavier_normal(generator, fan_in, fan_out, dtype):
    """One (fan_in, fan_out) Xavier-normal weight matrix drawn from `generator`."""
    return torch.randn(1, fan_in, fan_out, generator=generator, dtype=dtype)[0] * np.sqrt(2.0 / (fan_in + fan_out))


def dense_stack(x, weights, biases, act, E):
    """Batched dense layers: x (B, d) or (E, B, d) -> (E, B, d_out); `act` between layers, none after the last."""
    if x.dim() == 2:
        x = x.unsqueeze(0).expand(E, -1, -1)
    h = x.to(weights[0].dtype)
    last = len(weights) - 1
    for i, (w, b) in enumerate(zip(weights, biases)):
        h = torch.einsum('ebi,eio->ebo', h, w) + b[:, None, :]
        if i < last:
            h = act(h)
    return h


class EnsembleFNN(nn.Module):
    """E dense networks with layer shapes `dims`; member e is drawn from generators[e], layer by layer.

    activation may be None only for a single layer (a linear map)."""

    def __init__(self, dims, generators, activation, dtype=torch.float64, device='cpu'):
        super().__init__()
        generators = list(generators)
        E = len(generators)
        if E < 1:
            raise ValueError('at least one member (one generator per member)')
        self.dims, self.E = [(int(i), int(o)) for i, o in dims], E
        if activation is None and len(self.dims) > 1:
            raise ValueError('a network with hidden layers needs an activation')
        self.act = None if activation is None else activation_fn(activation)
        weights = [torch.empty(E, i, o, dtype=dtype) for i, o in self.dims]
        for e, g in enumerate(generators):
            for W, (i, o) in zip(weights, self.dims):
                W[e] = xavier_normal(g, i, o, dtype)
        self.weights = nn.ParameterList([nn.Parameter(W.to(device)) for W in weights])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(E, o, dtype=dtype, device=device))
                                        for _, o in self.dims])

    @property
    def param_count(self):
        return dense_count(self.dims)

    def forward(self, x):
        return dense_stack(x, self.weights, self.biases, self.act, self.E)


def fourier_matrix(m_f, sigma_f, seeds, d_y=1, dtype=torch.float64, device='cpu'):
    """B (E, m_f, d_y) ~ N(0, sigma_f^2): member e's float64 CPU draw from seeds[e], then the model dtype."""
    sigma = float(sigma_f)
    B = torch.stack([torch.randn(1, int(m_f), int(d_y), generator=torch.Generator().manual_seed(int(s)),
                                 dtype=torch.float64)[0] * sigma for s in seeds])
    return B.to(device=device, dtype=dtype)


def trunk_input(y, E, d_y, B=None):
    """(E, B, d) trunk input from the query y (B, d_y) or (E, B, d_y): gamma(y) when B is given, else y itself."""
    if y.dim() == 2:
        y = y.unsqueeze(0).expand(E, -1, -1)
    if B is None:
        return y
    if y.shape[-1] != d_y:
        raise ValueError(f'the Fourier trunk reads {d_y} query coordinates, got {y.shape[-1]}')
    proj = 2 * math.pi * torch.einsum('ebd,efd->ebf', y.to(B.dtype), B)
    return torch.cat([torch.sin(proj), torch.cos(proj)], -1)
