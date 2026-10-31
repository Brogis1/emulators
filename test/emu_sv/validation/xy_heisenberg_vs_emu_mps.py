"""emu-sv's XY and Heisenberg interactions against emu-mps (which has had them first), on the very same PulserData
samples. emu-sv and emu-mps take their operators from emu_base.interaction_ops, so this checks the plumbing (stacks,
drive, noise, basis, observables); the operators themselves are checked against dense matrices in
test/emu_sv/test_xy_heisenberg.py.

- noiseless (N_CLEAN atoms, from the ground state): XY (pulser's mw_global, C3 / r^3, |uu> C6 term) and the Heisenberg
  stack (1.0, 0.7, 1.3) J0 (a / r)^3 of examples/emu_cheb/benchmarks/cheb_vs_mps.py; max |<n_i> difference| at dt = 10
  and 5 ns. emu-mps' floor is its TDVP error with long-range couplings (~1e-6, shrinking with dt); emu-sv is exact up
  to its Krylov tolerance (1e-12 against emu_cheb).
  Don't read emu-mps' error off harder cases: from a Néel state (XY 4e-3) or with strong all-to-all random couplings
  (Heisenberg 1e-2 at dt = 10, 1.5e-3 at dt = 2) emu-mps is off by its own time-step / projection error, while emu-sv
  and emu_cheb still agree to 1e-12 (measured 2026-10-30, n = 6).
- noisy (N_NOISY atoms, the same Heisenberg stack, dephasing + relaxation): emu-sv's density matrix (the exact Lindblad
  average) against N_TRAJ emu-mps trajectories: z = |mean_mps - rho| / (sd / sqrt(N_TRAJ)), the per-time standard
  deviation floored by 1 / sqrt(N_TRAJ) (no jump yet at early times). All times share the trajectories: max |z| < ~4.5.

Usage (repo root): python test/emu_sv/validation/xy_heisenberg_vs_emu_mps.py [--traj N]   (CPU, ~10 min for N = 500)
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import random
import time
import warnings

import numpy as np
import pulser
import torch
from pulser.devices import MockDevice

from emu_base import HamiltonianType, PulserData
from emu_mps import MPSBackend, MPSConfig
from emu_mps import Occupation as MPSOccupation
from emu_sv import Occupation, SVBackend, SVConfig, Solver

N_CLEAN, N_NOISY = 6, 4
TIMES = [k / 10 for k in range(11)]
QUIET = dict(gpu=False, log_level=logging.WARNING)


def sequence(n, xy):
    """1 µs of a shaped drive on a chain: pulser's XY channel (spacing 10 µm) or the Rydberg channel (7 µm)."""
    seq = pulser.Sequence(pulser.Register.rectangle(1, n, spacing=10.0 if xy else 7.0, prefix="q"), MockDevice)
    seq.declare_channel("ch", "mw_global" if xy else "rydberg_global")
    seq.add(pulser.Pulse(pulser.BlackmanWaveform(1000, np.pi), pulser.RampWaveform(1000, -3.0, 3.0), 0.0), "ch")
    return seq


def heisenberg_stack(n):
    """[Jxx, Jyy, Jzz] = (1.0, 0.7, 1.3) / r^3 rad/µs on all pairs of the chain (lattice units)."""
    r = np.abs(np.arange(n)[:, None] - np.arange(n)[None]).astype(float)
    with np.errstate(divide="ignore"):
        J = np.where(r > 0, 1.0 / r**3, 0.0)
    return np.stack([a * J for a in (1.0, 0.7, 1.3)])


def run_sv(seq, dt, stack=None, noise=None):
    config = SVConfig(dt=dt, observables=[Occupation(evaluation_times=TIMES)], heisenberg=stack, noise_model=noise,
                      solver=Solver.LINDBLAD, krylov_tolerance=1e-12, **QUIET)
    res = SVBackend(seq, config=config).run()
    return torch.stack([torch.as_tensor(o) for o in res.occupation]).real.double().numpy()


def run_mps(seq, dt, stack=None, noise=None, n_traj=1):
    """(T, n) occupations of every trajectory: (n_traj, T, n). With a stack, emu-mps' Heisenberg route (the samples'
    interaction replaced, as emu_cheb.backend.heisenberg_samples)."""
    config = MPSConfig(dt=dt, observables=[MPSOccupation(evaluation_times=TIMES)], noise_model=noise,
                       n_trajectories=n_traj, optimize_qubit_ordering=False, precision=1e-10,
                       **QUIET)
    random.seed(0)  # emu-mps' jumps draw from python's random
    out = []
    for sd in PulserData(sequence=seq, config=config, dt=dt).get_sequences():
        if stack is not None:
            couplings = torch.as_tensor(stack)
            sd = dataclasses.replace(sd, interaction_matrix=lambda t: couplings, hamiltonian_type=HamiltonianType.XY)
        res = MPSBackend._run_from_sequence_data(sd, config)
        out.append(torch.stack([torch.as_tensor(o) for o in res.occupation]).real.double().numpy())
    return np.stack(out)


def noiseless():
    for model in ("XY", "Heisenberg"):
        xy = model == "XY"
        stack = None if xy else heisenberg_stack(N_CLEAN)
        seq = sequence(N_CLEAN, xy)
        for dt in (10, 5):
            sv = run_sv(seq, dt, stack)
            mps = run_mps(seq, dt, stack)[0]
            print(f"noiseless {model:10s} n={N_CLEAN} dt={dt:2d} ns: max |<n_i> diff| = {np.abs(sv - mps).max():.2e}"
                  f"   (dynamics: max |<n_i>(t) - <n_i>(0)| = {np.abs(sv - sv[0]).max():.2f})", flush=True)


def noisy(n_traj):
    noise = pulser.NoiseModel(dephasing_rate=0.5, relaxation_rate=0.5)
    stack = heisenberg_stack(N_NOISY)
    seq = sequence(N_NOISY, xy=False)
    t0 = time.perf_counter()
    rho = run_sv(seq, 10, stack, noise)
    t1 = time.perf_counter()
    traj = run_mps(seq, 10, stack, noise, n_traj=n_traj)
    t2 = time.perf_counter()
    clean = run_sv(seq, 10, stack)
    sd = np.maximum(traj.std(0), 1 / np.sqrt(n_traj))
    z = np.abs(traj.mean(0) - rho) / (sd / np.sqrt(n_traj))
    print(f"noisy Heisenberg n={N_NOISY}, {n_traj} emu-mps trajectories: max |z| = {z.max():.2f}, "
          f"mean z^2 = {(z**2).mean():.2f}; noise effect max |rho - clean| = {np.abs(rho - clean).max():.3f}; "
          f"emu-sv Lindblad {t1 - t0:.1f} s, emu-mps {t2 - t1:.0f} s", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj", type=int, default=500)
    args = parser.parse_args()
    noiseless()
    noisy(args.traj)
