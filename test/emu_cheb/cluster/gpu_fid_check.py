"""GPU check of fid_cheb on diphosphane fragments (2 31P + 2 + 2m 1H, Stadler et al. couplings), zero and high field:
1. the grouped Triton kernel: fid_basis on GPU against CPU (n = 8), fid_typical within 5 standard errors of fid_basis
   (n = 10);
2. speed-up against the previous random-vector code (spynach external/spynach_emu/emulate.py `_typical_fid`, copied
   below as old_typical: Gaussian vectors, no subtraction): wall time for V vectors, standard error, and the
   time-to-equal-error ratio (t_old var_old) / (t_new var_new), var = mean_t sem^2 V (per-vector variance).
Usage (repo root): python test/emu_cheb/cluster/gpu_fid_check.py [--sizes 10 12 14] [--vectors 32]
"""
import argparse
import time
import warnings

import numpy as np
import torch

from emu_cheb.solvers import fid_cheb
from emu_cheb.solvers import heisenberg_cheb_fast as hcf
from emu_cheb.solvers import rydberg_cheb_fast as ryd

SWEEP, NPOINTS = 2500.0, 512  # Hz, points: dwell 0.4 ms (H scaled to rad per dwell, times = 0..511 "us")
NU0 = {"1H": 500e6, "31P": 202.4e6}  # Hz at 11.7 T
GAMMA = {"1H": 1.0, "31P": 0.4048}


def diphosphane(methyls):
    """(isotopes, shifts ppm, J Hz) of (tBu)HP-PH(tBu) with `methyls` methyl protons per side (external/molecules.py)."""
    n = 4 + 2 * methyls
    J = np.zeros((n, n))
    J[0, 1] = 301.99
    J[0, 2] = J[1, 3] = -321.62
    J[0, 3] = J[1, 2] = -19.15
    for k in range(methyls):
        J[0, 4 + k] = J[1, 4 + methyls + k] = 15.63
    isotopes = ["31P", "31P", "1H", "1H"] + ["1H"] * (2 * methyls)
    return isotopes, np.array([-43.844, -43.844, 4.09, 4.09] + [1.354] * (2 * methyls)), J + J.T


def problems(methyls):
    """{field: (J3, omega, delta, rho, coil_z, coil_y)} in rad per dwell. Zero field: H = 2 pi sum J S.S,
    rho0 = coil = sum gamma_i Z_i / 2. High field, detecting 1H after a pi/2 pulse, in the frame of the pulse
    (as spynach pulse_acquire_fid): secular H (unlike pairs ZZ only), offsets centred per isotope, X <-> Z swapped."""
    isotopes, shifts, J = diphosphane(methyls)
    n, dwell = len(isotopes), 1 / SWEEP
    iso = 2 * np.pi * J / 4 * dwell
    g = np.array([GAMMA[i] for i in isotopes])
    zero = np.zeros(n)
    zf = (np.stack([iso] * 3), zero, zero, g, g.astype(complex), np.zeros(n, complex))
    like = np.equal.outer(isotopes, isotopes)
    stack = np.stack([iso * like, iso * like, iso])  # [Jxx, Jyy, Jzz]
    offset = 2 * np.pi * shifts * 1e-6 * np.array([NU0[i] for i in isotopes]) * dwell
    for i in set(isotopes):
        on = np.array(isotopes) == i
        offset[on] -= offset[on].mean()
    mask = np.array([i == "1H" for i in isotopes], float)
    hf = (stack[[2, 1, 0]], -offset, zero, mask, mask.astype(complex), -1j * mask)
    return {"zero field": zf, "high field": hf}


def old_typical(J3, omega, delta, rho_weights, z_coil, y_coil, times, vectors, seed, device):
    """spynach's _typical_fid (H already in rad per dwell): Gaussian vectors, real and imaginary rows (the first
    chunk's imaginary rows are zeros), chunks from MAX_OUTPUT_BYTES, ring of 16."""
    n = len(omega)
    dim, R = 2 ** n, 2 * vectors
    index = np.arange(dim)
    rho = sum(g * (0.5 - ((index >> (n - 1 - i)) & 1)) for i, g in enumerate(rho_weights))
    rho_scale = np.abs(rho).max()
    z_diag = sum(complex(c) * (1 - 2 * ((index >> (n - 1 - i)) & 1)) for i, c in enumerate(z_coil) if c)
    z_diag = torch.as_tensor(np.broadcast_to(z_diag, (dim,)).astype(complex), device=device)
    u = np.random.default_rng(seed).standard_normal((vectors, dim))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    real = torch.as_tensor(np.concatenate([u, u * (rho / rho_scale)]), device=device)
    imag = torch.zeros_like(real)
    J = np.broadcast_to(J3, (2 * R, 3, n, n)).copy()
    om, de = (np.broadcast_to(x, (2 * R, n)).copy() for x in (omega, delta))
    ham = hcf._hamiltonian(*hcf._validated(J, om, de), device, "gershgorin")
    chunk = max(1, int(2 ** 33 // (16 * 2 * R * dim)))
    values = np.zeros((vectors, len(times)), complex)
    t_prev = 0.0
    for j0 in range(0, len(times), chunk):
        ts = times[j0:j0 + chunk]
        acc, _, norm2 = ryd._series(ham.step, 2 * R, dim, ham.half_width * (ts - t_prev), 16, device,
                                    start=torch.cat([real, imag]))
        assert norm2 <= 1 + ryd.GROWTH_TOL
        rows = torch.view_as_complex(acc.view(2 * R, dim, len(ts), 2))
        psi = rows[:R] + 1j * rows[R:]
        del acc, rows
        a, b = psi[:vectors], psi[vectors:]
        value = torch.einsum("vdt,d->vt", a.conj() * b, z_diag)
        for i in np.flatnonzero(y_coil):
            qa, qb = a.reshape(vectors, 2 ** i, 2, -1, len(ts)), b.reshape(vectors, 2 ** i, 2, -1, len(ts))
            value += complex(y_coil[i]) * (1j * (qa[:, :, 1].conj() * qb[:, :, 0]).sum((1, 2))
                                           - 1j * (qa[:, :, 0].conj() * qb[:, :, 1]).sum((1, 2)))
        values[:, j0:j0 + len(ts)] = (value / 2 * dim * rho_scale).cpu().numpy()
        real, imag = psi[:, :, -1].real.contiguous(), psi[:, :, -1].imag.contiguous()
        t_prev = ts[-1]
        del psi
    return values.mean(0), values.std(0, ddof=1) / np.sqrt(vectors)


def timed(f, *args, **kwargs):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = f(*args, **kwargs)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 12, 14])
    parser.add_argument("--vectors", type=int, default=32)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    print(torch.cuda.get_device_name(), flush=True)
    times = np.arange(NPOINTS, dtype=float)
    gpu, cpu = torch.device("cuda"), torch.device("cpu")

    for field, case in problems(2).items():  # n = 8: Triton grouped kernel against the CPU torch step
        t = times[:64]
        a, b = fid_cheb.fid_basis(*case, t, device=gpu), fid_cheb.fid_basis(*case, t, device=cpu)
        print(f"n=8 {field}: fid_basis GPU vs CPU max relative difference {np.abs(a - b).max() / np.abs(b).max():.1e}",
              flush=True)
        assert np.abs(a - b).max() < 1e-11 * np.abs(b).max()
    for field, case in problems(3).items():  # n = 10: typical against exact
        t_basis, exact = timed(fid_cheb.fid_basis, *case, times, device=gpu)
        t_typ, (fid, sem) = timed(fid_cheb.fid_typical, *case, times, vectors=args.vectors, device=gpu)
        z = np.abs(fid - exact) / np.maximum(sem, 1e-12 * np.abs(exact).max())
        print(f"n=10 {field}: fid_basis {t_basis:.2f} s; fid_typical {t_typ:.2f} s, max |error| / sem {z.max():.1f}",
              flush=True)
        assert z.max() < 5

    print(f"\n{'n':>3} {'field':>10} | {'old s':>7} {'new s':>7} | {'old sem':>9} {'new sem':>9} | "
          f"{'time ratio':>10} {'sem ratio':>9} {'speed-up at equal error':>24}", flush=True)
    for n in args.sizes:
        for field, case in problems((n - 4) // 2).items():
            old_typical(*case, times[:8], 2, 0, gpu)  # warm-up
            t_old, (f_old, s_old) = timed(old_typical, *case, times, args.vectors, 0, gpu)
            stats = {}
            t_new, (f_new, s_new) = timed(fid_cheb.fid_typical, *case, times, vectors=args.vectors, device=gpu,
                                          stats=stats)
            var_old, var_new = np.mean(s_old ** 2), np.mean(s_new ** 2)
            agree = np.abs(f_old - f_new).max() / np.sqrt(np.max(s_old ** 2 + s_new ** 2))
            print(f"{n:3d} {field:>10} | {t_old:7.2f} {t_new:7.2f} | {np.sqrt(var_old):9.3g} {np.sqrt(var_new):9.3g} | "
                  f"{t_old / t_new:10.2f} {np.sqrt(var_old / var_new):9.1f} {t_old * var_old / (t_new * var_new):24.0f}"
                  f"   (old vs new: max |diff| / sem {agree:.1f}; chunk {stats['chunk']}, batch {stats['batch']}, "
                  f"subtracted {stats['subtracted']})", flush=True)
    print("gpu_fid_check OK")
