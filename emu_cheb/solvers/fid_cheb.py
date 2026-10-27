"""fid_cheb: NMR free-induction decays FID(t) = Tr[C U(t) rho0 U(t)^+] on the Chebyshev series of heisenberg_cheb_fast.

H as in heisenberg_cheb_fast (real symmetric; rad/us, times in us), one per group g of a batch of G Hamiltonians, with
    rho0 = sum_i r_i Z_i / 2   (diagonal, traceless),   C = sum_i (z_i Z_i + y_i Y_i) / 2   (z, y complex),
D = 2^n, atom 0 = most significant bit. One reduction per group: nothing of size D x T is returned or stored.

fid_basis (exact): FID = sum_m <m|rho0|m> <m|U^+ C U|m> over the basis states with <m|rho0|m> != 0 (up to D rows).
fid_typical: FID = E_s[<U s| C |U rho0 s>] over V random vectors s with entries +-1 (E[s s^T] = 1); one vector is two
rows evolved under the same H, a = U s / sqrt(D) and b = U rho0 s / (sqrt(D) max|rho0|) (norm <= 1 for the guard).
Standard error over the V vectors; relative error ~2^(-n/2) / sqrt(V).

Variance (one vector, X = s^T S s with S the symmetric part of A = U^+ C U rho0): Gaussian vectors give
2 sum_j |S_jj|^2 + 2 sum_{j!=k} |S_jk|^2, +-1 vectors only the second sum (s_j^2 = 1). Two exact reductions:
1. +-1 vectors: the diagonal S_jj = <j|U^+ C U|j> rho0_jj adds no noise.
2. Conserved part (subtract_conserved): when Omega = 0 and Jxx = Jyy in every group (zero field), F = sum_i Z_i / 2
   commutes with H. With r = rbar + r_perp and z = zbar + z_perp, Tr[F U X U^+] = Tr[F X] = 0 for X = rho_perp, C_perp,
   so FID = rbar zbar n D / 4 + Tr[C_perp U rho_perp U^+] and only the second term is sampled: the noise scales with
   |r_perp| |z_perp| instead of |r| |z|. Measured on the exact zero-field diphosphane fragments (2 31P + 4-8 1H,
   n = 6-10, against Gaussian vectors without it): 12-25x lower standard error, i.e. 150-650x fewer vectors.
The FID is unchanged in expectation (exact algebra); only the noise per vector drops.

Propagation (as heisenberg_cheb_fast): psi(t) = e^{-ict} sum_k c_k(t) T_k(H~) psi(0), T_k real for a real start. The
output times go in chunks; each chunk is one series from the state at the end of the previous one (a complex state
runs as its real and imaginary rows; the first chunk's starts are real and run alone). The global phase e^{-ict} is the
same for every row and cancels in <a|C|b>. One Hamiltonian is stored per group (the step indexes the group, not the
row) and one spectral interval serves the batch. Vector k is seeded by (seed, k), the same for every group (common
random numbers across a scan) and for any batching: results do not depend on the memory budget.
Self-check: python -m emu_cheb.solvers.fid_cheb (dense matrices, CPU, n <= 6).
"""
from __future__ import annotations

import warnings
from typing import Literal, Sequence

import numpy as np
import torch

from . import heisenberg_cheb_fast as hcf
from . import rydberg_cheb_fast as ryd
from .rydberg_cheb_fast import GROWTH_TOL, NORM_TOL, TILE, WARPS, triton

__all__ = ["fid_basis", "fid_typical"]

# ponytail: fixed chunk and ring (CPU, n = 13, 256 times: chunks of 64 within 3 % of one series of 256, 16 is 14 %
# slower), shrunk only when memory is short; replace by a cost model once GPU timings at 18-22 spins exist.
CHUNK, BLOCK = 64, 64

if triton is not None:
    import triton.language as tl

    @triton.jit
    def _step_kernel(cur_ptr, prev_ptr, diag_ptr, w_ptr, bits_ptr, hop_ptr, out_ptr, dim, n_pairs, per,
                     N_BITS: tl.constexpr, RECURSION: tl.constexpr, BLOCK: tl.constexpr, TILES: tl.constexpr):
        """heisenberg_cheb_fast._step_kernel with one Hamiltonian per group of `per` consecutive rows."""
        pid = tl.program_id(0)
        r = pid // TILES
        g = r // per
        offs = (pid % TILES) * BLOCK + tl.arange(0, BLOCK)
        base = r.to(tl.int64) * dim
        acc = tl.load(diag_ptr + g.to(tl.int64) * dim + offs) * tl.load(cur_ptr + base + offs)
        for i in tl.static_range(N_BITS):
            acc += tl.load(w_ptr + g * N_BITS + i) * tl.load(cur_ptr + base + (offs ^ (1 << (N_BITS - 1 - i))))
        for p in range(n_pairs):
            bi = tl.load(bits_ptr + 2 * p)
            bj = tl.load(bits_ptr + 2 * p + 1)
            same = tl.load(hop_ptr + 2 * (g * n_pairs + p))
            differ = tl.load(hop_ptr + 2 * (g * n_pairs + p) + 1)
            amplitude = tl.where(((offs >> bi) ^ (offs >> bj)) & 1 == 1, differ, same)
            acc += amplitude * tl.load(cur_ptr + base + (offs ^ ((1 << bi) | (1 << bj))))
        if RECURSION:
            acc = 2.0 * acc - tl.load(prev_ptr + base + offs)
        tl.store(out_ptr + base + offs, acc)


class _Growth(Exception):
    """Chebyshev vectors grew: the spectral interval misses part of the spectrum (rydberg_cheb_fast docstring)."""


def fid_typical(J: np.ndarray, omega: np.ndarray, delta: np.ndarray, rho: np.ndarray, coil_z: np.ndarray,
                coil_y: np.ndarray, times_us: Sequence[float], vectors: int = 32, seed: int = 0,
                device: str | torch.device = "cuda", subtract_conserved: bool = True,
                bounds: Literal["gershgorin", "lanczos"] = "gershgorin", memory_bytes: float | None = None,
                stats: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Random-vector estimate of FID(t) = Tr[C U(t) rho0 U(t)^+] and its standard error (module docstring).

    Args:
        J: (3, n, n) couplings [Jxx, Jyy, Jzz] in rad/us, symmetric, or (G, 3, n, n) for G Hamiltonians.
        omega, delta: (n,) or (G, n), rad/us (H as in heisenberg_cheb_fast).
        rho: (n,) or (G, n) real weights r_i of rho0 = sum_i r_i Z_i / 2.
        coil_z, coil_y: (n,) or (G, n) complex coefficients of C = sum_i (z_i Z_i + y_i Y_i) / 2.
        times_us: non-negative, non-decreasing output times in us.
        vectors: V >= 2 random vectors, the same for every group; seed: their seed.
        subtract_conserved: sample only the part orthogonal to sum_i Z_i when every H conserves it.
        device, bounds, memory_bytes: as in heisenberg_cheb_fast.evolve.
        stats: optional dict, filled with "matvecs", "chunk", "block", "batch" (vectors per batch), "batches",
            "half_width", "bounds_used", "subtracted", "constant" (G,) the exact part added back, and after a rejected
            Lanczos interval "lanczos_rejected".

    Returns:
        (fid complex, sem float), each (T,), or (G, T) when J has a leading batch. sem = sqrt(var(Re) + var(Im) / V).
    """
    if vectors < 2:
        raise ValueError("vectors must be >= 2 (standard error)")
    times = hcf._validated_times(times_us)
    J, omega, delta, rho, coil_z, coil_y, single = _inputs(J, omega, delta, rho, coil_z, coil_y)
    G, n = omega.shape
    dim = 2 ** n
    subtract = bool(subtract_conserved and not omega.any() and np.allclose(J[:, 0], J[:, 1]))
    constant = np.zeros(G, complex)
    if subtract:
        rbar, zbar = rho.mean(1), coil_z.mean(1)
        constant = rbar * zbar * n * dim / 4
        rho, coil_z = rho - rbar[:, None], coil_z - zbar[:, None]
    seeds = np.random.SeedSequence(seed).generate_state(vectors)

    def run(ham, step, device, budget, info):
        rho_diag = _z_sum(rho, n, device, torch.float64)
        scale = rho_diag.abs().amax(1)
        scale[scale == 0] = 1.0
        rho_diag /= scale[:, None]
        coil = (_z_sum(coil_z, n, device, torch.complex128), torch.as_tensor(coil_y, device=device))
        chunk, block, batch = _plan(len(times), budget / (8 * dim) - 4 * G - 1, vectors, 2 * G, 4 * G, 2 * G)
        values = []
        for k0 in range(0, vectors, batch):
            s = _signs(seeds[k0:k0 + batch], dim, device) / dim ** 0.5
            a0 = s.expand(G, -1, -1)
            v, matvecs = _pair_values(ham, step, [a0, rho_diag[:, None] * a0], coil, times, chunk, block)
            values.append(v)
            info["matvecs"] += matvecs
        info.update(chunk=chunk, block=block, batch=batch, batches=len(values))
        return torch.cat(values, 1).numpy() * (dim * scale.cpu().numpy())[:, None, None]

    info: dict = {}
    values = _with_bounds(run, J, omega, delta, device, bounds, memory_bytes, info)
    fid = constant[:, None] + values.mean(1)
    sem = values.std(1, ddof=1) / np.sqrt(vectors)
    if stats is not None:
        stats.update(info, subtracted=subtract, constant=constant)
    return (fid[0], sem[0]) if single else (fid, sem)


def fid_basis(J: np.ndarray, omega: np.ndarray, delta: np.ndarray, rho: np.ndarray, coil_z: np.ndarray,
              coil_y: np.ndarray, times_us: Sequence[float], device: str | torch.device = "cuda",
              bounds: Literal["gershgorin", "lanczos"] = "gershgorin", memory_bytes: float | None = None,
              stats: dict | None = None) -> np.ndarray:
    """Exact FID(t) = sum_m <m|rho0|m> <m|U^+ C U|m>, complex (T,) or (G, T). Arguments as fid_typical; stats
    "batch" counts basis starts. Every basis state with <m|rho0|m> != 0 in some group is a start: n <= ~12."""
    times = hcf._validated_times(times_us)
    J, omega, delta, rho, coil_z, coil_y, single = _inputs(J, omega, delta, rho, coil_z, coil_y)
    G, n = omega.shape
    dim = 2 ** n

    def run(ham, step, device, budget, info):
        rho_diag = _z_sum(rho, n, device, torch.float64)
        starts = torch.nonzero((rho_diag.abs() > 1e-12 * float(rho_diag.abs().max())).any(0)).flatten()
        coil = (_z_sum(coil_z, n, device, torch.complex128), torch.as_tensor(coil_y, device=device))
        chunk, block, batch = _plan(len(times), budget / (8 * dim) - 4 * G - 1, len(starts), G, 2 * G, G)
        fid = torch.zeros(G, len(times), dtype=torch.complex128)
        batches = 0
        for m0 in range(0, len(starts), batch):
            idx = starts[m0:m0 + batch]
            a0 = torch.zeros(G, len(idx), dim, dtype=torch.float64, device=device)
            a0[:, torch.arange(len(idx), device=device), idx] = 1.0
            v, matvecs = _pair_values(ham, step, [a0], coil, times, chunk, block)
            fid += torch.einsum("gm,gmt->gt", rho_diag[:, idx].cpu().to(torch.complex128), v)
            info["matvecs"] += matvecs
            batches += 1
        info.update(chunk=chunk, block=block, batch=batch, batches=batches)
        return fid.numpy()

    info: dict = {}
    fid = _with_bounds(run, J, omega, delta, device, bounds, memory_bytes, info)
    if stats is not None:
        stats.update(info)
    return fid[0] if single else fid


# ---------------------------------------------------------------- helpers

def _inputs(J, omega, delta, rho, coil_z, coil_y):
    """J (G, 3, n, n), omega, delta, rho (G, n) real, coil_z, coil_y (G, n) complex, and whether no group axis was
    given; ValueError on malformed, complex (J, omega, delta, rho) or non-finite inputs."""
    single = np.ndim(omega) == 1
    J, omega, delta = (np.asarray(x)[None] if single else np.asarray(x) for x in (J, omega, delta))
    J, omega, delta = hcf._validated(J, omega, delta)
    G, n = omega.shape
    if np.iscomplexobj(rho):
        raise ValueError("rho must be real (rho0 = sum_i r_i Z_i / 2 is Hermitian)")
    try:
        rho = np.broadcast_to(np.asarray(rho, float), (G, n)).copy()
        coil_z, coil_y = (np.broadcast_to(np.asarray(c, complex), (G, n)).copy() for c in (coil_z, coil_y))
    except ValueError:
        raise ValueError(f"rho, coil_z and coil_y must be (n,) or (G, n) with n = {n}, G = {G}") from None
    if not all(np.isfinite(x).all() for x in (rho, coil_z, coil_y)):
        raise ValueError("rho, coil_z and coil_y must be finite")
    return J, omega, delta, rho, coil_z, coil_y, single


def _with_bounds(run, J, omega, delta, device, bounds, memory_bytes, info):
    """run(ham, step, device, budget bytes, info) with the spectral interval of `bounds`; after a rejected Lanczos
    interval, again with Gershgorin bounds."""
    if bounds not in ("gershgorin", "lanczos"):
        raise ValueError('bounds must be "gershgorin" or "lanczos"')
    device = torch.device(device)
    if device.type == "cuda" and device.index is not None and device.index != torch.cuda.current_device():
        with torch.cuda.device(device):  # Triton launches on the current device, not on the tensors' device
            return _with_bounds(run, J, omega, delta, device, bounds, memory_bytes, info)
    n = omega.shape[1]
    ham = hcf._hamiltonian(J, omega, delta, device, bounds)
    step = _grouped_step(ham, n)
    budget, _ = hcf._budget(device, memory_bytes)
    info.update(matvecs=0, half_width=ham.half_width, bounds_used=bounds)
    try:
        return run(ham, step, device, budget, info)
    except _Growth as growth:
        if bounds == "gershgorin":
            raise FloatingPointError(f"Chebyshev vectors grew (max ||T_k||^2 = {growth.args[0]:.3e}) with "
                                     "Gershgorin bounds") from None
        del ham, step
        out = _with_bounds(run, J, omega, delta, device, "gershgorin", memory_bytes, info)
        info["lanczos_rejected"] = growth.args[0]
        return out


def _plan(T: int, budget: float, items: int, rows_first: int, rows_later: int, states: int) -> tuple[int, int, int]:
    """(chunk, ring length, items per batch). Budget in vectors of 2^n float64; one item (vector or basis start) is
    rows_first real rows in the first chunk, rows_later after it, `states` complex states. Per item and chunk: ring and
    accumulators of the series, the states, C b and its product with a, the continuation state."""
    chunk, block = min(CHUNK, T), BLOCK
    while True:
        per_item = rows_later * (block + 2 * chunk + 1) + 2 * chunk * (states + 3) + 2 * states
        if budget >= per_item:
            return chunk, block, int(min(items, budget / per_item))
        if block > ryd.BLOCK_MIN:
            block //= 2
        elif chunk > 1:
            chunk //= 2
        else:
            raise MemoryError(f"one {'vector' if states > 1 else 'start'} needs {per_item} vectors of 2^n float64, "
                              f"the budget holds {budget:.0f}")


def _signs(seeds: np.ndarray, dim: int, device: torch.device) -> torch.Tensor:
    """(len(seeds), dim) float64 entries +-1, row k drawn from its own generator seeded by seeds[k]."""
    out = torch.empty(len(seeds), dim, dtype=torch.float64, device=device)
    for row, s in zip(out, seeds):
        gen = torch.Generator(device=device).manual_seed(int(s))
        row.copy_(torch.randint(0, 2, (dim,), generator=gen, device=device))
    return out.mul_(2).sub_(1)


def _z_sum(w: np.ndarray, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """(G, 2^n) diagonal of sum_i w[g, i] Z_i / 2 (Z = +1 on bit 0)."""
    w = torch.as_tensor(w, device=device).to(dtype)
    out = torch.zeros(w.shape[0], 2 ** n, dtype=dtype, device=device)
    for i, occupied in enumerate(ryd._occupations(n, device)):
        out += w[:, i:i + 1] * (0.5 - occupied.to(torch.float64))
    return out


def _apply_coil(diag: torch.Tensor, y: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
    """C psi for psi (G, m, 2^n, Tc): diag (G, 2^n) the Z part (1/2 included), y (G, n) the Y coefficients.
    Y|0> = i|1>, Y|1> = -i|0>: (Y psi)_0 = -i psi_1, (Y psi)_1 = i psi_0 on the bit of atom i."""
    G, m, dim, Tc = psi.shape
    out = diag[:, None, :, None] * psi
    for i in torch.nonzero(y.abs().amax(0)).flatten().tolist():
        q, o = psi.reshape(G, m, 2 ** i, 2, -1, Tc), out.view(G, m, 2 ** i, 2, -1, Tc)
        c = (0.5j * y[:, i]).view(G, 1, 1, 1, 1)
        o[:, :, :, 0] -= c * q[:, :, :, 1]
        o[:, :, :, 1] += c * q[:, :, :, 0]
    return out


def _pair_values(ham, step, starts: list[torch.Tensor], coil: tuple[torch.Tensor, torch.Tensor], times: np.ndarray,
                 chunk: int, block: int) -> tuple[torch.Tensor, int]:
    """(<a(t)| C_g |b(t)> (G, m, T) complex on the CPU, matvecs) for a = U_g a0, b = U_g b0, starts = [a0] (b = a) or
    [a0, b0], each real (G, m, 2^n) of norm <= 1. Times in chunks, each one series from the previous chunk's end."""
    G, m, dim = starts[0].shape
    re, im = list(starts), [None] * len(starts)
    out = torch.empty(G, m, len(times), dtype=torch.complex128)
    t_prev, matvecs = 0.0, 0
    for j0 in range(0, len(times), chunk):
        ts = times[j0:j0 + chunk]
        rows = [x for pair in zip(re, im) for x in pair if x is not None]
        start = torch.stack(rows, 1).reshape(-1, dim)  # group-major: row r is under H_{r // (len(rows) m)}
        norms = [(r.square().sum(-1) + (0 if i is None else i.square().sum(-1))) for r, i in zip(re, im)]
        acc, n_terms, norm2 = ryd._series(step, start.shape[0], dim, ham.half_width * (ts - t_prev), block,
                                          start.device, start=start)
        del start
        matvecs += n_terms - 1
        if not norm2 <= 1 + GROWTH_TOL:
            raise _Growth(norm2)
        z = torch.view_as_complex(acc.view(G, len(rows), m, dim, len(ts), 2))
        psi, k = [], 0
        for part in im:  # psi without the phase e^{-i c (t - t_prev)}, common to every row
            psi.append(z[:, k] if part is None else z[:, k] + 1j * z[:, k + 1])
            k += 1 if part is None else 2
        del acc, z
        a, b = psi[0], psi[-1]
        out[:, :, j0:j0 + len(ts)] = (a.conj() * _apply_coil(*coil, b)).sum(2).cpu()
        for s, p in enumerate(psi):
            re[s], im[s] = p[..., -1].real.contiguous(), p[..., -1].imag.contiguous()
            dev = float((re[s].square().sum(-1) + im[s].square().sum(-1) - norms[s]).abs().max())
            if not dev <= NORM_TOL:
                raise FloatingPointError(f"norm changed by {dev:.1e} > {NORM_TOL} over a chunk")
        del psi, a, b
        t_prev = ts[-1]
    return out, matvecs


def _grouped_step(ham, n: int):
    """step(cur, prev, out) on rows (G per, 2^n): row r under the scaled Hamiltonian r // per of ham (per = rows / G),
    as heisenberg_cheb_fast._make_step (Triton on GPU for n >= 8, torch otherwise)."""
    diagonal, omega, hop, pairs = ham.diagonal, ham.omega, ham.hop, ham.pair_list
    G, dim = diagonal.shape
    device = diagonal.device
    index = torch.arange(dim, device=device)
    differ = [((index >> (n - 1 - i)) ^ (index >> (n - 1 - j))) & 1 == 1 for i, j in pairs.tolist()]

    def torch_step(cur, prev, out):
        per = cur.shape[0] // G
        c = cur.view(G, per, dim)
        y = diagonal[:, None] * c
        for i in range(n):
            y += omega[:, i, None, None] * c.view(G, per, 2 ** i, 2, -1).flip(3).reshape(G, per, dim)
        for p, (i, j) in enumerate(pairs.tolist()):
            flipped = c.view(G, per, 2 ** i, 2, 2 ** (j - i - 1), 2, -1).flip((3, 5)).reshape(G, per, dim)
            y += torch.where(differ[p], hop[:, p, 1, None, None], hop[:, p, 0, None, None]) * flipped
        y = y.view(-1, dim)
        if prev is None:
            out.copy_(y)
        else:
            torch.sub(y.mul_(2), prev, out=out)

    if not (diagonal.is_cuda and dim >= TILE and ryd.USE_TRITON):
        return torch_step
    if triton is None:
        warnings.warn("triton unavailable: torch step on GPU (slow)", stacklevel=3)
        return torch_step
    bits = torch.as_tensor(n - 1 - pairs, dtype=torch.int32, device=device).reshape(-1, 2).contiguous()
    failed = False

    def step(cur, prev, out):
        nonlocal failed
        if not failed:
            try:
                rows = cur.shape[0]
                _step_kernel[(rows * (dim // TILE),)](cur, cur if prev is None else prev, diagonal, omega, bits, hop,
                                                      out, dim, len(pairs), rows // G, N_BITS=n,
                                                      RECURSION=prev is not None, BLOCK=TILE, TILES=dim // TILE,
                                                      num_warps=WARPS)
                return
            except Exception as error:  # first launches compile: fall back, do not crash
                warnings.warn(f"Triton kernel failed ({error!r}): torch step instead (slow)", stacklevel=2)
                failed = True
        torch_step(cur, prev, out)
    return step


# ---------------------------------------------------------------- self-check

def _dense_fid(J, omega, delta, rho, coil_z, coil_y, times):
    """Tr[C U rho0 U^+] from dense matrices (small n only)."""
    n = len(omega)
    X, Y, Z = hcf._PAULIS
    C = sum((coil_z[i] * hcf._op(Z, i, n) + coil_y[i] * hcf._op(Y, i, n)) / 2 for i in range(n))
    R0 = sum(rho[i] * hcf._op(Z, i, n) / 2 for i in range(n))
    E, V = np.linalg.eigh(hcf._dense_hamiltonian(J, omega, delta))
    U = [(V * np.exp(-1j * E * t)) @ V.conj().T for t in times]
    return np.array([np.trace(C @ u @ R0 @ u.conj().T) for u in U])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, times = 6, np.linspace(0, 2, 9)
    a = np.triu(rng.normal(0, 1, (n, n)), 1)
    iso = a + a.T
    g = np.array([1.0] * (n - 2) + [0.405] * 2)
    mask = (np.arange(n) % 2 == 0).astype(float)
    cases = {"zero field": (np.stack([iso] * 3), np.zeros(n), np.zeros(n), g, g, np.zeros(n)),
             "high field": (np.stack([iso, 0.7 * iso, 1.3 * iso]), rng.uniform(-2, 2, n), rng.uniform(-1, 1, n),
                            mask, mask, -1j * mask)}
    for name, case in cases.items():
        exact = _dense_fid(*case, times)
        error = np.abs(fid_basis(*case, times, device="cpu") - exact).max() / np.abs(exact).max()
        stats: dict = {}
        fid, sem = fid_typical(*case, times, vectors=64, device="cpu", stats=stats)
        z = (np.abs(fid - exact) / sem).max()
        relative_sem = sem.mean() / np.abs(exact).max()
        print(f"{name}: fid_basis max relative error {error:.1e}; fid_typical (64 vectors, subtracted "
              f"{stats['subtracted']}) max |error| / sem = {z:.1f}, mean relative sem {relative_sem:.1e}")
        assert error < 1e-11 and z < 5, (name, error, z)
    print("self-check OK")
