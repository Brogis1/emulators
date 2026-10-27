"""fid_cheb: FID(t) = Tr[C U rho0 U^+] against dense matrices (exact and random-vector paths, batching). CPU, n <= 8."""
import numpy as np
import pytest
import torch

from emu_cheb.solvers import fid_cheb
from emu_cheb.solvers import heisenberg_cheb_fast as hcf

pytestmark = pytest.mark.filterwarnings("ignore")
TIMES = np.linspace(0, 2, 9)


def _dense_fid(J, omega, delta, rho, coil_z, coil_y, times):
    n = len(omega)
    X, Y, Z = hcf._PAULIS
    C = sum((coil_z[i] * hcf._op(Z, i, n) + coil_y[i] * hcf._op(Y, i, n)) / 2 for i in range(n))
    R0 = sum(rho[i] * hcf._op(Z, i, n) / 2 for i in range(n))
    E, V = np.linalg.eigh(hcf._dense_hamiltonian(J, omega, delta))
    U = [(V * np.exp(-1j * E * t)) @ V.conj().T for t in times]
    return np.array([np.trace(C @ u @ R0 @ u.conj().T) for u in U])


def _symmetric(rng, n):
    a = np.triu(rng.normal(0, 1, (n, n)), 1)
    return a + a.T


def high_field(n, seed=0):
    """Generic real H (XYZ couplings, drive, detuning); rho0 and coil (Lz - i Ly) on a subset."""
    rng = np.random.default_rng(seed)
    J = np.stack([_symmetric(rng, n) for _ in range(3)])
    mask = (np.arange(n) % 2 == 0).astype(float)
    return J, rng.uniform(-2, 2, n), rng.uniform(-1, 1, n), mask, mask.astype(complex), -1j * mask


def zero_field(n, seed=0):
    """Isotropic couplings, no drive: conserves sum_i Z_i. rho0 = coil = gamma-weighted Z (two heteronuclei)."""
    rng = np.random.default_rng(seed)
    Jiso = _symmetric(rng, n)
    g = np.array([1.0] * (n - 2) + [0.405] * 2)
    return np.stack([Jiso] * 3), np.zeros(n), np.zeros(n), g, g.astype(complex), np.zeros(n, complex)


@pytest.mark.parametrize("case", [high_field(5), zero_field(6)], ids=["high_field", "zero_field"])
def test_basis_matches_dense(case):
    exact = _dense_fid(*case, TIMES)
    for bounds in ("gershgorin", "lanczos"):
        fid = fid_cheb.fid_basis(*case, TIMES, device="cpu", bounds=bounds)
        assert np.abs(fid - exact).max() < 1e-10 * np.abs(exact).max(), bounds


def test_pairs_exact_with_basis_vectors():
    """The bra/ket pairing of fid_typical, fed every basis vector instead of random ones, is the exact trace."""
    J, omega, delta, rho, cz, cy = high_field(5, seed=1)
    n, dim = 5, 32
    ham = hcf._hamiltonian(*hcf._validated(J[None], omega[None], delta[None]), torch.device("cpu"), "gershgorin")
    step = fid_cheb._grouped_step(ham, n)
    rho_diag = fid_cheb._z_sum(rho[None], n, torch.device("cpu"), torch.float64)
    eye = torch.eye(dim, dtype=torch.float64)[None]
    scale = float(rho_diag.abs().max())
    coil = (fid_cheb._z_sum(cz[None], n, torch.device("cpu"), torch.complex128), torch.as_tensor(cy[None]))
    values, _ = fid_cheb._pair_values(ham, step, [eye, rho_diag[:, None] / scale * eye], coil, TIMES, 3, 8)
    exact = _dense_fid(J, omega, delta, rho, cz, cy, TIMES)
    assert np.abs(values.sum(1)[0].numpy() * scale - exact).max() < 1e-10 * np.abs(exact).max()


@pytest.mark.parametrize("case", [high_field(7), zero_field(8)], ids=["high_field", "zero_field"])
def test_typical_is_unbiased(case):
    exact = _dense_fid(*case, TIMES)
    fid, sem = fid_cheb.fid_typical(*case, TIMES, vectors=32, seed=2, device="cpu")
    assert np.all(sem[1:] > 0)  # at t = 0 the zero-field A = C rho0 is diagonal: +-1 vectors are exact there
    assert np.all(np.abs(fid - exact) <= 5 * sem + 1e-9 * np.abs(exact).max())


def test_subtraction_is_exact_and_lowers_the_error():
    case = zero_field(8, seed=3)
    exact = _dense_fid(*case, TIMES)
    stats_on, stats_off = {}, {}
    on = fid_cheb.fid_typical(*case, TIMES, vectors=32, seed=4, device="cpu", stats=stats_on)
    off = fid_cheb.fid_typical(*case, TIMES, vectors=32, seed=4, device="cpu", subtract_conserved=False,
                               stats=stats_off)
    assert stats_on["subtracted"] and not stats_off["subtracted"]
    assert np.all(np.abs(on[0] - exact) <= 5 * on[1] + 1e-9 * np.abs(exact).max())
    assert on[1].mean() < off[1].mean() / 1.5, (on[1].mean(), off[1].mean())
    stats = {}
    fid_cheb.fid_typical(*high_field(6), TIMES, vectors=4, device="cpu", stats=stats)
    assert not stats["subtracted"]  # drive and Jxx != Jyy: sum_i Z_i is not conserved


def test_results_do_not_depend_on_memory():
    case, small = high_field(6), 8 * 2 ** 6 * 120  # 120 vectors: several batches and chunks
    stats = {}
    tight = fid_cheb.fid_typical(*case, TIMES, vectors=6, seed=5, device="cpu", memory_bytes=small, stats=stats)
    loose = fid_cheb.fid_typical(*case, TIMES, vectors=6, seed=5, device="cpu")
    assert stats["batches"] > 1 and stats["chunk"] < len(TIMES), stats
    assert np.abs(tight[0] - loose[0]).max() < 1e-12 * np.abs(loose[0]).max()
    stats = {}
    tight = fid_cheb.fid_basis(*case, TIMES, device="cpu", memory_bytes=small, stats=stats)
    assert stats["batches"] > 1 and np.abs(tight - fid_cheb.fid_basis(*case, TIMES, device="cpu")).max() < 1e-12


def test_groups_equal_separate_calls():
    a, b = high_field(6, seed=6), high_field(6, seed=7)
    stacked = [np.stack([x, y]) for x, y in zip(a, b)]
    fid, sem = fid_cheb.fid_typical(*stacked, TIMES, vectors=4, seed=8, device="cpu")
    basis = fid_cheb.fid_basis(*stacked, TIMES, device="cpu")
    assert fid.shape == sem.shape == basis.shape == (2, len(TIMES))
    for g, case in enumerate((a, b)):  # same vectors for every group; one spectral interval for the batch
        alone = fid_cheb.fid_typical(*case, TIMES, vectors=4, seed=8, device="cpu")
        assert np.abs(fid[g] - alone[0]).max() < 1e-10 * np.abs(alone[0]).max()
        assert np.abs(basis[g] - fid_cheb.fid_basis(*case, TIMES, device="cpu")).max() < 1e-10
