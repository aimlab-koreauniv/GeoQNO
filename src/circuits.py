"""Five-qubit state-vector circuits shared by TF-QuanONet, GeoQNO, C-ISO and the diagnosis models.

Register: n = 5 qubits, D = 2^n = 32 amplitudes; qubit i is bit i of the basis index (little endian).

Block. A circuit is a sequence of blocks. Block j first encodes its inputs, RX(theta_s) on every qubit with
theta_s = tf_w_s * v_s + tf_b_s for the five encoding slots s of the block, where v_s is the input that slot reads;
then come h = 2 ansatz sublayers, each RY(a) RZ(b) RY(c) on every qubit (trainable angles) followed by the CNOT ring
(control (i + 1) mod n, target i, for i = 0 .. n - 1). A block holds BLOCK_PARAMS = 40 parameters: 30 ansatz angles,
5 encoding weights tf_w and 5 encoding biases tf_b (the trainable encoding frequencies and phases).

Simulation. RX on every qubit equals H^n diag(exp(-i/2 sum_i theta_i z_i)) H^n (H^n the n-qubit Hadamard matrix), so
a block costs one elementwise phase and one product with a D x D transfer matrix K_j that depends on the ansatz angles
only; between blocks the state is kept in the Hadamard frame, where the next encoding is diagonal. The transfer
matrices of all blocks are built at once in complex128 from the angles cast to float64 and a float64 Hadamard matrix,
then cast to the model's complex dtype (built in complex64 they carry a norm inflation that grows over 60 blocks).
States are row vectors: psi <- psi K_j.

Readout. f = <psi| H |psi> + c with the diagonal observable H = (lb + ub)/2 + (ub - lb)/(2n) sum_i Z_i, whose spectrum
spans [lb, ub]. observable_range centres [lb, ub] on the range of the standardized training targets, widened by the
factor ham_width.

Initialisation of member e, from its own generator: ansatz angles U(-pi, pi), then encoding biases U(-pi, pi)
(phase init 'uniform') or 0 ('zero'); every tf_w starts at lambda0. Encoding slot s of a member with input width w reads
input s mod w, so w must divide the 5 * n_blocks slots (no input is dropped or read unevenly).

Isospectral rotations (C-ISO and the classical-branch diagnosis models): psi <- R_K(a_K) ... R_1(a_1) psi with
R_k(a) = exp(a G_k) and G_k = P_k Q_k^H - Q_k P_k^H (anti-Hermitian, rank <= 2). The real and imaginary parts of P_k,
Q_k are trainable, drawn N(0, 1 / (2D)) in float64. exp(a G) acts on span{P, Q} only and is applied in closed form
from an orthonormal basis of that span.
"""
import math

import numpy as np
import torch
import torch.nn as nn

N_QUBITS = 5
SUBLAYERS = 2
DIM = 2 ** N_QUBITS
BLOCK_PARAMS = 3 * N_QUBITS * SUBLAYERS + 2 * N_QUBITS
PHASE_INITS = ('uniform', 'zero')
CENTRES = ('range', 'mean')
_TINY = 1e-30


def decays_hybrid(name):
    """Weight decay mask of the circuit models: dense weight matrices, the Fourier matrix B and the encoding weights
    tf_w; never biases, the output constant, generators, ansatz angles or encoding biases."""
    return 'weights.' in name or name == 'B' or name.endswith('tf_w')


def complex_dtype(dtype):
    return torch.complex128 if dtype == torch.float64 else torch.complex64


def check_phase_init(phase_init):
    if phase_init not in PHASE_INITS:
        raise ValueError(f'phase init {phase_init!r}: use one of {PHASE_INITS}')
    return phase_init


def tiles(slots, width):
    """True when `width` inputs fill `slots` encoding slots evenly (no input dropped, every input read equally)."""
    return 1 <= width <= slots and slots % width == 0


def zsign_matrix(n=N_QUBITS):
    """(n, 2^n) Pauli-Z eigenvalues: entry (i, k) = 1 - 2 * (bit i of k)."""
    k = np.arange(2 ** n)
    bits = (k[None, :] >> np.arange(n)[:, None]) & 1
    return 1.0 - 2.0 * bits


def hadamard_matrix(n=N_QUBITS):
    """The n-qubit Hadamard matrix H^n (float64)."""
    h1 = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    hn = np.array([[1.0]])
    for _ in range(n):
        hn = np.kron(hn, h1)
    return hn


def cnot_ring_matrix(n=N_QUBITS):
    """Permutation matrix of the CNOT ring (control (i + 1) mod n, target i, for i = 0 .. n - 1)."""
    k = np.arange(2 ** n)
    perm = np.arange(2 ** n)
    for i in range(n):
        c = (i + 1) % n
        if c != i:
            perm = np.where((perm >> c) & 1 == 1, perm ^ (1 << i), perm)
    ring = np.zeros((2 ** n, 2 ** n))
    ring[perm, k] = 1.0
    return ring


def check_range(ham_bound):
    lb, ub = (float(v) for v in ham_bound)
    if not ub > lb:
        raise ValueError(f'observable range {ham_bound} must have ub > lb')
    return lb, ub


def observable_diag(ham_bound, n=N_QUBITS):
    """Diagonal of H = (lb + ub)/2 + (ub - lb)/(2n) sum_i Z_i (float64)."""
    lb, ub = check_range(ham_bound)
    return (lb + ub) / 2.0 + (ub - lb) / (2.0 * n) * zsign_matrix(n).sum(0)


def observable_diags(ham_bounds, dtype=torch.float64, device='cpu'):
    """(E, D) observable diagonals, one per member, in the model dtype."""
    return torch.as_tensor(np.stack([observable_diag(hb) for hb in ham_bounds]), dtype=dtype, device=device)


def observable_range(smin, smax, ham_width, centre='range'):
    """(lb, ub) of a member's observable for standardized training targets in [smin, smax].

    'range': centred on the target range, (smin + smax)/2 -/+ ham_width * (smax - smin)/2.
    'mean': the same width centred on 0, the mean of the standardized targets."""
    smin, smax = float(smin), float(smax)
    middle = (smin + smax) / 2
    half = float(ham_width) * (smax - smin) / 2
    if not half > 0:
        raise ValueError(f'observable range needs ub > lb (ham_width {ham_width}, target range {smax - smin})')
    lb, ub = float(middle - half), float(middle + half)
    if centre == 'mean':
        return (-(ub - lb) / 2, (ub - lb) / 2)
    if centre != 'range':
        raise ValueError(f'observable centre {centre!r}: use one of {CENTRES}')
    return lb, ub


def uniform_angles(generator, k, dtype):
    """k angles U(-pi, pi) drawn from `generator` in `dtype`."""
    return (torch.rand(1, k, generator=generator, dtype=dtype) * 2 - 1)[0] * np.pi


# ----------------------------------------------------------------------------------------------------- gates

def _ry(t):
    ct, st = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([ct, -st], -1), torch.stack([st, ct], -1)], -2).to(torch.complex128)


def _rz(t):
    z = torch.zeros_like(t)
    e1 = torch.complex(torch.cos(t / 2), -torch.sin(t / 2))
    e2 = torch.complex(torch.cos(t / 2), torch.sin(t / 2))
    zc = torch.complex(z, z)
    return torch.stack([torch.stack([e1, zc], -1), torch.stack([zc, e2], -1)], -2)


def _kron_qubits(g):
    """g (..., n, 2, 2) -> (..., D, D) Kronecker product with qubit n - 1 most significant."""
    n = g.shape[-3]
    full = g[..., n - 1, :, :]
    for i in range(n - 2, -1, -1):
        full = torch.einsum('...ab,...cd->...acbd', full, g[..., i, :, :])
        full = full.reshape(*full.shape[:-4], full.shape[-4] * 2, full.shape[-2] * 2)
    return full


def block_matrices(ansatz, ring, hn, n_qubits=N_QUBITS, sublayers=SUBLAYERS):
    """(E, n_blocks, D, D) row-vector transfer matrices K_j of the blocks, built in complex128, returned in the complex
    dtype of `ansatz`. ansatz (E, n_blocks * sublayers * 3 * n): per sublayer the angles [a | b | c], n each."""
    E, n = ansatz.shape[0], n_qubits
    c128 = torch.complex128
    ring, hn = ring.to(c128), hn.to(c128)
    w = ansatz.to(torch.float64).view(E, -1, 3, n)                      # (E, sublayers in all, [a | b | c], n)
    g = _ry(w[:, :, 2]) @ _rz(w[:, :, 1]) @ _ry(w[:, :, 0])             # (E, S, n, 2, 2)
    L = ring @ _kron_qubits(g)                                          # (E, S, D, D), one sublayer each
    n_blocks = L.shape[1] // sublayers
    Lb = L.view(E, n_blocks, sublayers, L.shape[-1], L.shape[-1])
    A = Lb[:, :, 0]
    for k in range(1, sublayers):
        A = Lb[:, :, k] @ A
    K = hn @ A.transpose(-1, -2)                                        # Hadamard frame in, computational out
    K = torch.cat([K[:, :-1] @ hn, K[:, -1:]], dim=1)                   # every block but the last hands over in H^n
    return K.to(complex_dtype(ansatz.dtype))


def start_state(E, B, dtype, device):
    """H^n |0>: the uniform superposition, the state in the Hadamard frame before the first block."""
    return torch.full((E, B, DIM), 1.0 / np.sqrt(DIM), dtype=complex_dtype(dtype), device=device)


def sweep(phi, enc, K, zsign, n_qubits=N_QUBITS):
    """Run the blocks: per block the diagonal encoding phase of the angles enc (E, B, n * n_blocks), then K_j."""
    n = n_qubits
    for j in range(K.shape[1]):
        ph = -0.5 * enc[..., j * n:(j + 1) * n] @ zsign
        phi = phi * torch.polar(torch.ones_like(ph), ph)
        phi = phi @ K[:, j]
    return phi


def probabilities(psi):
    return psi.real ** 2 + psi.imag ** 2


class CircuitBlocks(nn.Module):
    """n_blocks blocks per member with per-member input widths, lambda0 and phase init (module docstring).

    state_from_zero(v) is the state after the blocks started from |0>; apply_to(psi, v) runs the blocks on the state
    psi. Inputs v (E, B, w) narrower than the widest member are zero-padded."""

    def __init__(self, n_blocks, widths, lambda0s, phase_inits, generators, dtype=torch.float64, device='cpu'):
        super().__init__()
        widths, E = [int(w) for w in widths], len(widths)
        if not (len(lambda0s) == len(phase_inits) == len(generators) == E) or E < 1:
            raise ValueError('one input width, lambda0, phase init and generator per member')
        n_slots, n_ans = N_QUBITS * n_blocks, 3 * N_QUBITS * SUBLAYERS * n_blocks
        for w in widths:
            if not tiles(n_slots, w):
                raise ValueError(f'{n_blocks} blocks have {n_slots} encoding slots: {w} inputs would be dropped or '
                                 f'read unevenly')
        ansatz = torch.empty(E, n_ans, dtype=dtype)
        tf_w = torch.empty(E, n_slots, dtype=dtype)
        tf_b = torch.empty(E, n_slots, dtype=dtype)
        for e, (g, lam0, init) in enumerate(zip(generators, lambda0s, phase_inits)):
            check_phase_init(init)
            ansatz[e] = uniform_angles(g, n_ans, dtype)
            tf_b[e] = uniform_angles(g, n_slots, dtype) if init == 'uniform' else torch.zeros(n_slots, dtype=dtype)
            tf_w[e] = float(lam0)
        self.ansatz = nn.Parameter(ansatz.to(device))
        self.tf_w = nn.Parameter(tf_w.to(device))
        self.tf_b = nn.Parameter(tf_b.to(device))
        src = torch.stack([torch.arange(n_slots) % w for w in widths])     # slot s of member e reads input s mod w_e
        self.register_buffer('src', src.to(device), persistent=False)
        self.register_buffer('zsign', torch.tensor(zsign_matrix(), dtype=dtype, device=device), persistent=False)
        self.register_buffer('hn', torch.tensor(hadamard_matrix(), dtype=torch.float64, device=device),
                             persistent=False)
        self.register_buffer('ring', torch.tensor(cnot_ring_matrix(), dtype=torch.float64, device=device),
                             persistent=False)
        self.E, self.n_blocks, self.widths, self.w_max = E, int(n_blocks), widths, max(widths)

    def block_matrices(self):
        return block_matrices(self.ansatz, self.ring, self.hn)

    def angles(self, v):
        """(E, B, n * n_blocks) encoding angles of the inputs v (E, B, w)."""
        v = v.to(self.ansatz.dtype)
        if v.shape[-1] > self.w_max:
            raise ValueError(f'circuit input ({v.shape[-1]}) wider than the members\' widths ({self.w_max})')
        if v.shape[-1] < self.w_max:
            v = torch.nn.functional.pad(v, (0, self.w_max - v.shape[-1]))
        idx = self.src[:, None, :].expand(-1, v.shape[1], -1)
        return torch.gather(v, 2, idx) * self.tf_w[:, None, :] + self.tf_b[:, None, :]

    def sweep(self, phi, enc):
        return sweep(phi, enc, self.block_matrices(), self.zsign)

    def state_from_zero(self, v):
        return self.sweep(start_state(v.shape[0], v.shape[1], self.ansatz.dtype, v.device), self.angles(v))

    def apply_to(self, psi, v):
        return self.sweep(psi @ self.hn.to(psi.dtype), self.angles(v))


# ----------------------------------------------------------------------------------------------------- rotations

def gram(P, Q):
    """(e1, e2, h0, h2, h3) of G = P Q^H - Q P^H for P, Q (..., D): an orthonormal basis e1, e2 of span{P, Q} (e2 = 0
    when Q is parallel to P) and the Pauli coefficients of h = -i (B^H G B) with B = [e1, e2]."""
    nP = torch.linalg.vector_norm(P, dim=-1)
    e1 = P / nP[..., None]
    c = (e1.conj() * Q).sum(-1)
    qp = Q - c[..., None] * e1
    nq = torch.linalg.vector_norm(qp, dim=-1)
    e2 = qp / torch.clamp(nq, min=_TINY)[..., None]
    h0 = -nP * c.imag
    return e1, e2, h0, nP * nq, h0


def apply_rotation(psi, a, e1, e2, h0, h2, h3):
    """exp(a G) psi for psi (E, B, D) complex, angles a (E, B) and one generator per member (e1, e2 (E, D), h* (E,)).

    exp(a G) = I + B (exp(a g) - I) B^H with the 2 x 2 restriction g = i (h0 I + h2 sigma_y + h3 sigma_z)."""
    c1 = (e1.conj()[:, None, :] * psi).sum(-1)
    c2 = (e2.conj()[:, None, :] * psi).sum(-1)
    r = torch.sqrt(h2 ** 2 + h3 ** 2)
    ar = a * r[:, None]
    aS = a * torch.sinc(ar / math.pi)
    cs = torch.cos(ar)
    ph = torch.polar(torch.ones_like(a), a * h0[:, None])
    m11 = torch.complex(cs, aS * h3[:, None])
    m22 = torch.complex(cs, -aS * h3[:, None])
    m12 = aS * h2[:, None]
    n1 = ph * (m11 * c1 + m12 * c2)
    n2 = ph * (-m12 * c1 + m22 * c2)
    return psi + e1[:, None, :] * (n1 - c1)[..., None] + e2[:, None, :] * (n2 - c2)[..., None]


def draw_generators(generators, n_gen, dtype=torch.float64, device='cpu'):
    """(E, n_gen, 2, D) real and imaginary parts of P and Q: N(0, 1/(2D)) drawn in float64 from each member's
    generator, then the model dtype."""
    p, q = [], []
    for g in generators:
        z = torch.randn(2, n_gen, 2, DIM, generator=g, dtype=torch.float64) * math.sqrt(1.0 / (2 * DIM))
        p.append(z[0])
        q.append(z[1])
    return torch.stack(p).to(device=device, dtype=dtype), torch.stack(q).to(device=device, dtype=dtype)


def rotate_all(psi, a, gen_p, gen_q):
    """R_K(a_K) ... R_1(a_1) psi for angles a (E, B, K) and generator parts gen_p, gen_q (E, K, 2, D)."""
    P = torch.complex(gen_p[:, :, 0], gen_p[:, :, 1])
    Q = torch.complex(gen_q[:, :, 0], gen_q[:, :, 1])
    e1, e2, h0, h2, h3 = gram(P, Q)
    for k in range(gen_p.shape[1]):
        psi = apply_rotation(psi, a[..., k], e1[:, k], e2[:, k], h0[:, k], h2[:, k], h3[:, k])
    return psi


def unit_state(t):
    """t (E, B, 2D) real -> the unit vector (t_re + i t_im) / ||t|| in C^D."""
    norm = torch.clamp(torch.sqrt((t ** 2).sum(-1)), min=_TINY)
    return torch.complex(t[..., :DIM], t[..., DIM:]) / norm[..., None]
