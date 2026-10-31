"""emu-sv's XY and Heisenberg interactions (emu_base.interaction_ops) against dense matrices
built here from Pauli matrices, and end to end against emu_cheb (exact)."""

import logging
from functools import reduce

import numpy as np
import pulser
import pytest
import torch
from pulser.devices import MockDevice

from emu_base import PulserData
from emu_sv import Occupation, SVBackend, SVConfig, Solver, StateVector
from emu_sv.hamiltonian import RydbergHamiltonian
from emu_sv.lindblad_operator import RydbergLindbladian

pytestmark = pytest.mark.filterwarnings("ignore")
QUIET = dict(gpu=False, log_level=logging.WARN)
TIMES = [0.0, 0.25, 0.5, 0.75, 1.0]
C = torch.complex128
X = torch.tensor([[0, 1], [1, 0]], dtype=C)
Y = torch.tensor([[0, -1j], [1j, 0]], dtype=C)
Z = torch.diag(torch.tensor([1.0, -1.0], dtype=C))
NUM = torch.diag(torch.tensor([0.0, 1.0], dtype=C))  # |1><1|: "r" or "d"
UP = torch.diag(torch.tensor([1.0, 0.0], dtype=C))  # |u><u|


def op(single, i, n):
    """single on atom i (atom 0 = most significant bit), identity elsewhere."""
    return reduce(
        torch.kron, [single if k == i else torch.eye(2, dtype=C) for k in range(n)]
    )


def two(a, b, i, j, n):
    return op(a, i, n) @ op(b, j, n)


def coupling_stack(layers, n, seed=0):
    """Random symmetric couplings, zero diagonal: (layers, n, n)."""
    m = torch.as_tensor(np.random.default_rng(seed).uniform(-2, 2, (layers, n, n)))
    m = (m + m.transpose(1, 2)) / 2
    return m - torch.diag_embed(torch.diagonal(m, dim1=1, dim2=2))


def dense_interaction(model, m, n):
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if model == "rydberg":
        return sum(m[0, i, j] * two(NUM, NUM, i, j, n) for i, j in pairs)
    if model == "xy":  # pulser's [C3, C6]: C3 / 2 (XX + YY) + C6 |uu><uu|
        return sum(
            m[0, i, j] / 2 * (two(X, X, i, j, n) + two(Y, Y, i, j, n))
            + m[1, i, j] * two(UP, UP, i, j, n)
            for i, j in pairs
        )
    return sum(  # Heisenberg [Jxx, Jyy, Jzz]
        m[k, i, j] * two(P, P, i, j, n) for k, P in enumerate((X, Y, Z)) for i, j in pairs
    )


def dense_drive(omegas, deltas, phis, n):
    return sum(
        omegas[q]
        / 2
        * (torch.cos(phis[q]) * op(X, q, n) + torch.sin(phis[q]) * op(Y, q, n))
        - deltas[q] * op(NUM, q, n)
        for q in range(n)
    )


LAYERS = {"rydberg": 1, "xy": 2, "heisenberg": 3}


@pytest.mark.parametrize("model", LAYERS)
def test_hamiltonian_matches_dense(model):
    n = 4
    rng = torch.Generator().manual_seed(1)
    omegas, deltas, phis = (
        torch.rand(n, generator=rng, dtype=torch.float64) for _ in range(3)
    )
    m = coupling_stack(LAYERS[model], n)
    H = RydbergHamiltonian(
        omegas=omegas,
        deltas=deltas,
        phis=phis,
        interaction_matrix=m[0] if model == "rydberg" else m,
        device=torch.device("cpu"),
        noise=None,
    )
    dense = dense_drive(omegas, deltas, phis, n) + dense_interaction(model, m, n)
    psi = torch.randn(2**n, generator=rng, dtype=C)
    assert torch.allclose(H * psi, dense @ psi, atol=1e-12)


@pytest.mark.parametrize("model", ["xy", "heisenberg"])
def test_lindbladian_matches_dense(model):
    n = 3
    omegas, deltas, phis = (
        torch.tensor([1.0, 0.5, 2.0]),
        torch.tensor([0.3, -1.0, 0.0]),
        torch.zeros(3),
    )
    m = coupling_stack(LAYERS[model], n)
    lindblads = [0.3 * torch.tensor([[0, 1], [0, 0]], dtype=C), 0.2 * Z]
    L = RydbergLindbladian(omegas, deltas, phis, lindblads, m, torch.device("cpu"))
    H = dense_drive(omegas, deltas, phis, n) + dense_interaction(model, m, n)
    a = torch.randn(2**n, 2**n, dtype=C)
    rho = a @ a.conj().T
    jumps = [op(single, q, n) for single in lindblads for q in range(n)]
    expected = (
        H @ rho
        - rho @ H
        + 1j
        * sum(
            J @ rho @ J.conj().T - 0.5 * (J.conj().T @ J @ rho + rho @ J.conj().T @ J)
            for J in jumps
        )
    )
    assert torch.allclose(L @ rho, expected, atol=1e-12)


def rydberg_sequence(n):
    seq = pulser.Sequence(
        pulser.Register.rectangle(1, n, spacing=7.0, prefix="q"), MockDevice
    )
    seq.declare_channel("ch", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(500, 3.0, 1.0, 0.0), "ch")
    return seq


def xy_sequence(n):
    seq = pulser.Sequence(
        pulser.Register.rectangle(1, n, spacing=10.0, prefix="q"), MockDevice
    )
    seq.declare_channel("mw", "mw_global")
    seq.add(
        pulser.Pulse(
            pulser.BlackmanWaveform(500, np.pi), pulser.RampWaveform(500, -3.0, 3.0), 0.0
        ),
        "mw",
    )
    return seq


def occupations(results):
    return torch.stack([torch.as_tensor(o) for o in results.occupation]).real.double()


def test_heisenberg_lindblad_matches_dense():
    """Whole backend, density-matrix solver: Heisenberg stack + dephasing / relaxation
    against the dense Liouvillian, one exponential per drive step."""
    n = 3
    m = coupling_stack(3, n)
    noise = pulser.NoiseModel(dephasing_rate=0.5, relaxation_rate=0.3)
    config = SVConfig(
        observables=[Occupation(evaluation_times=TIMES)],
        noise_model=noise,
        heisenberg=m,
        solver=Solver.LINDBLAD,
        krylov_tolerance=1e-12,
        **QUIET,
    )
    seq = rydberg_sequence(n)
    sv = occupations(SVBackend(seq, config=config).run())

    (sd,) = PulserData(sequence=seq, config=config, dt=config.dt).get_sequences()
    jumps = [op(single, q, n) for single in sd.lindblad_ops for q in range(n)]
    eye = torch.eye(2**n, dtype=C)
    dissipator = sum(
        torch.kron(J, J.conj())
        - 0.5 * torch.kron(J.conj().T @ J, eye)
        - 0.5 * torch.kron(eye, (J.conj().T @ J).T.contiguous())
        for J in jumps
    )
    H_int = dense_interaction("heisenberg", m, n)
    rho = torch.zeros(2**n, 2**n, dtype=C)
    rho[0, 0] = 1.0
    occ, t = [], sd.target_times
    for k in range(len(t)):
        occ.append(torch.stack([torch.trace(op(NUM, q, n) @ rho).real for q in range(n)]))
        if k + 1 < len(t):
            H = H_int + dense_drive(sd.omega[k].real, sd.delta[k].real, sd.phi[k].real, n)
            liouvillian = (
                -1j * (torch.kron(H, eye) - torch.kron(eye, H.T.contiguous()))
                + dissipator
            )
            step = torch.linalg.matrix_exp(liouvillian * (t[k + 1] - t[k]) / 1000)
            rho = (step @ rho.reshape(-1)).reshape(2**n, 2**n)
    grid = np.asarray(t) / t[-1]
    rows = [int(np.argmin(np.abs(grid - s))) for s in TIMES]
    assert torch.allclose(sv, torch.stack(occ)[rows], atol=1e-8)


def test_ud_basis_state():
    state = StateVector.from_state_amplitudes(
        eigenstates=("u", "d"), amplitudes={"dud": 1.0}
    )
    assert state.data[0b101] == 1.0


@pytest.mark.parametrize("model", ["xy", "heisenberg"])
def test_matches_emu_cheb(model):
    """Noiseless, n = 4, from a Néel state: emu_cheb is exact (validated against dense)."""
    emu_cheb = pytest.importorskip("emu_cheb")
    n = 4
    if model == "xy":  # pulser's own XY sequence and C3 / r^3 couplings
        seq, extra = xy_sequence(n), {}
        neel = StateVector.from_state_amplitudes(
            eigenstates=("u", "d"), amplitudes={"dudu": 1.0}
        )
    else:
        seq, extra = rydberg_sequence(n), {"heisenberg": coupling_stack(3, n).numpy()}
        neel = StateVector.from_state_amplitudes(
            eigenstates=("r", "g"), amplitudes={"rgrg": 1.0}
        )
    common = dict(
        observables=[Occupation(evaluation_times=TIMES)],
        initial_state=neel,
        **extra,
        **QUIET,
    )
    sv = occupations(
        SVBackend(seq, config=SVConfig(krylov_tolerance=1e-12, **common)).run()
    )
    cheb = emu_cheb.ChebBackend(seq, config=emu_cheb.ChebConfig(**common)).run()
    assert torch.allclose(sv, occupations(cheb), atol=1e-8)


def test_gradients_are_rydberg_only():
    omegas = torch.tensor([1.0, 1.0], requires_grad=True)
    from emu_sv.time_evolution.torch import DifferentiableStateVectorEvolution

    psi = torch.tensor([1.0, 0, 0, 0], dtype=C)
    out, _ = DifferentiableStateVectorEvolution.apply(
        0.01, omegas, torch.zeros(2), torch.zeros(2), coupling_stack(3, 2), psi, 1e-10, 20
    )
    with pytest.raises(NotImplementedError):
        out.abs().sum().backward()
