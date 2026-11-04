# Fast exact emulation of neutral-atom dynamics, with and without noise

Exact state-vector solvers for pulser sequences, built on the Chebyshev / Triton tricks of Mathieu Garrigues'
`rydberg_cheb_fast.py`. Without noise they are exact to round-off; with noise they run exact quantum trajectories (no
time step, no truncation), so the only error is the statistical one, $1/\sqrt{N_{traj}}$. They read the same
`SequenceData` that emu-base prepares for emu-mps, so every pulser noise channel and pulse feature arrives exactly as
in emu-mps — and each has been checked against emu-mps ([Validation](#validation)).

Range: a state vector of $2^n$ amplitudes, up to n ≈ 26 atoms on a 40 GB A100 (emu-mps goes further when entanglement
stays low). Largest speed-ups: constant Hamiltonians (quenches) and many trajectories (noise statistics).

## Layout

The engines are the `emu_cheb.solvers` subpackage of [`emu_cheb`](../README.md) (installed with
`pip install -e ci/emu_cheb`, as emu-sv / emu-mps); `emu_cheb`'s `ChebBackend` puts them behind the emu-sv interface.
Their tests, validation and cluster tools, notebooks and experiments follow the repository's layout:

```
emu_cheb/
├── README.md                      emu_cheb: ChebBackend / ChebConfig (the familiar API)
├── __init__.py  config.py  backend.py  observables.py
├── notebooks/                     stress_tests.ipynb + stress_results/*.jsonl (stress-suite results)
└── solvers/
    ├── README.md                  this file: the engines, algorithms, validation, timings
    ├── rydberg_cheb_fast.py       noiseless Rydberg quench solver (Mathieu Garrigues)
    ├── heisenberg_cheb_fast.py    noiseless Heisenberg / XYZ solver, Pauli-noise trajectories
    ├── noisy_cheb.py              noisy engine, REFERENCE (clarity first, one trajectory at a time)
    ├── noisy_cheb_fast.py         noisy engine, batched (validated against the reference)
    ├── noisy_cheb_turbo.py        noisy engine to USE (fastest; validated against fast and the reference)
    └── fid_cheb.py                NMR free-induction decays Tr[C U rho0 U^+]: exact and random-vector
ci/emu_cheb/pyproject.toml         packaging (symlinks, as ci/emu_sv)
test/emu_cheb/
├── test_backend.py  test_engine_hook.py  test_fid.py  test_self_checks.py     pytest
├── test_noisy_memory.py           noisy engines' peak memory against their planner (CPU, always on)
├── test_stress.py  stress_cases.py                stress suite: light (local) and heavy (cluster) tiers
├── validation/                    noisy_vs_emu_mps.py harness, FRESNEL job array and comparison
└── cluster/                       pasqal-dgx: Slurm templates, persistent GPU test runner, GPU checks
examples/emu_cheb/
├── quench_emu_cheb.ipynb  noisy_quench_emu_cheb.ipynb  heisenberg.ipynb  xy.ipynb    ChebBackend examples
├── benchmarks/                    engine-level notebooks: exact targets, emu-mps comparison, timings
└── experiments/                   ideas tried but not adopted (yet): tiled kernel, multi-GPU driver
```

| Path | What it is |
|---|---|
| `solvers/rydberg_cheb_fast.py` | Mathieu Garrigues' noiseless Rydberg solver: quench, batched realizations, Triton kernel, memory planner, Lanczos guard. Backward-compatible additions: a start vector for the series (`_series(start=...)`), the ellipse parameter `rho` of the Bessel cut (`_bessel`, `_coefficients`), the opt-in `on_state` hook of `evolve`. |
| `solvers/heisenberg_cheb_fast.py` | Noiseless Heisenberg/XYZ solver (`evolve`, with the same `on_state` hook), Pauli-noise trajectories (`evolve_noisy`: dephasing/depolarizing only), Rydberg in Heisenberg form (`rydberg_as_heisenberg`, `evolve_noisy_rydberg`). |
| `solvers/fid_cheb.py` | NMR FIDs on the Heisenberg series ([NMR signals](#nmr-signals-fid_cheb)): `fid_basis` (exact sum over basis starts) and `fid_typical` (random ±1 vectors, conserved part removed at zero field), a batch of G Hamiltonians, output chunks continued from the state. Uses `heisenberg_cheb_fast._hamiltonian`, which also returns its scaled tensors (additive change). |
| `solvers/noisy_cheb.py` | Reference noisy engine: all pulser noise channels, any pulse, one trajectory at a time. The yardstick of the others. |
| `solvers/noisy_cheb_fast.py` | Same trajectories, batched: one block for all trajectories of a sample, jumps detected at segment ends, cached Bessel tables, interaction part reused across drive steps, optional complex64. |
| `solvers/noisy_cheb_turbo.py` | Same trajectories, plus: per-row Hamiltonians (shot-to-shot samples batched), Lanczos bounds, batched jumps, Newton jump location and a single-launch series kernel for small registers on GPU. |
| `test/emu_cheb/validation/noisy_vs_emu_mps.py` | Harness: `python test/emu_cheb/validation/noisy_vs_emu_mps.py [CASE ...] --engine reference\|fast\|turbo` (needs emu-mps). |
| `test/emu_cheb/validation/fresnel_mps_task.py`, `fresnel_compare.py` | 2000-trajectory emu-mps job array for FRESNEL's model; three-way comparison emu-mps / ours / exact Lindblad. |
| `test/emu_cheb/test_stress.py`, `stress_cases.py` | Stress suite ([Stress tests](#stress-tests)): 1D/2D/3D registers, drives, durations and noise regimes against dense `expm`, dense Lindblad, emu-sv and emu-mps; results to `emu_cheb/notebooks/stress_results/`. |
| `emu_cheb/notebooks/stress_tests.ipynb` | Stress-suite results: coverage, register gallery, errors against tolerance, z-scores, series lengths, findings. |
| `test/emu_cheb/cluster/run_*.sh` | Slurm templates (adapt the `/work/isokolov/heisenberg_cheb` paths): harness, GPU checks, memory check, FRESNEL array, full notebook. |
| `test/emu_cheb/cluster/runner.py` | Persistent GPU test runner (see [Fast iteration on the cluster](#fast-iteration-on-the-cluster)). |
| `test/emu_cheb/cluster/gpu_turbo_check.py` | turbo vs fast trajectory by trajectory on GPU (small n), then timings. |
| `test/emu_cheb/cluster/gpu_turbo_large.py` | turbo vs fast at n = 14–20: exactness at n = 16, timings and matvec counts. |
| `test/emu_cheb/cluster/gpu_memory_check.py` | Peak GPU memory of every engine at n = 20–26, runs repeated in one process. |
| `examples/emu_cheb/benchmarks/noisy_cheb_benchmark.ipynb` | Like `examples/emu_mps/heisenberg.ipynb`: exact state vector and exact Lindblad as targets, emu-mps and our engines, observable dynamics, NMR-like local control with connected correlators, FRESNEL's model, timings. `FULL = False` (n = 4, ~6 min) or `True` (n = 6; `test/emu_cheb/cluster/run_nb_full.sh`). |
| `examples/emu_cheb/benchmarks/heisenberg_benchmark.ipynb` | Noiseless: emu-mps vs Chebyshev with Gershgorin / Lanczos bounds, with an explanation of both. |
| `examples/emu_cheb/experiments/tiled_step.py` | IO-aware tiled step kernel prototype: correct, but slower than the current kernel in Triton. |
| `examples/emu_cheb/experiments/multi_gpu.py` (+ `multi_gpu_check.py`) | Trajectories split over several GPUs, one process per GPU; identical results to one GPU. |
| `examples/emu_cheb/experiments/bench_large_interleaved.py` | fast vs turbo interleaved at large n, time split by component. |

Everything imports the engines from the installed package (`from emu_cheb.solvers import noisy_cheb_turbo`); run
scripts from the repository root (e.g. `python test/emu_cheb/cluster/gpu_turbo_check.py`), a solver's self-check as
`python -m emu_cheb.solvers.noisy_cheb_turbo`.

## Which engine?

* Noiseless quench (constant H), Rydberg: `rydberg_cheb_fast.evolve`; Heisenberg/XYZ: `heisenberg_cheb_fast.evolve`.
  One Chebyshev series gives every output time; batched over realizations.
* Anything with noise, pulse shapes, local addressing, DMM, SLM, XY or Heisenberg couplings: **`noisy_cheb_turbo`**.
  `noisy_cheb` and `noisy_cheb_fast` stay as references. fast and turbo give the same trajectories for the same seed
  (one random stream per trajectory); the reference gives them too when handed the same per-trajectory streams (its
  self-checks do), but `noisy_cheb.run_sequence_data` draws all trajectories from one stream, so for the same seed it
  agrees statistically.
* Statistics-level runs (errors ~1e-2): `single=True` (complex64), ~1.8–1.9× faster from n ≈ 20.

## Quick start

```python
import numpy as np, pulser
from emu_cheb.solvers import noisy_cheb_turbo as turbo
from emu_cheb.solvers.noisy_cheb import readout

reg = pulser.Register.rectangle(1, 6, spacing=7.0, prefix="q")      # any pulser sequence: global / local channels,
seq = pulser.Sequence(reg, pulser.devices.MockDevice)                # DMM, SLM mask, XY channel
seq.declare_channel("r", "rydberg_global")
seq.add(pulser.Pulse.ConstantPulse(2000, 2 * np.pi, 3.0, 0.0), "r")

noise = pulser.NoiseModel(relaxation_rate=0.1, dephasing_rate=0.2)   # or device.default_noise_model
res = turbo.simulate(seq, noise, n_trajectories=2000, eval_fractions=np.linspace(0, 1, 21), device="cuda")

occ = res.occupations.mean(0)                                 # <n_i>(t), shape (T, n)
err = res.occupations.std(0) / np.sqrt(2000)                  # standard error
conn = res.correlations - occ[:, :, None] * occ[:, None, :]  # connected <n_i n_j> - <n_i><n_j>
bits = readout(res.probabilities[-1], 0.15, 0.06)            # measured bitstrings with SPAM readout errors
```

Heisenberg / NMR-like couplings: replace the interaction of the samples by a $3\times n\times n$ stack
$[J^{xx}, J^{yy}, J^{zz}]$ — independent matrices, any graph, no geometric profile imposed (pulser's own XY channel is
$\frac{C_3}{r^3}(1-3\cos^2\theta)\frac{XX+YY}{2}$ plus a $C_6/r^6$ shift on $|uu\rangle$; the stack replaces all of it):

```python
import dataclasses, torch
from emu_base import HamiltonianType
J3 = torch.as_tensor(np.stack([J, J, J]))   # e.g. isotropic scalar couplings J_ij (rad/us)

def to_heisenberg(sd):                       # module-level function (picklable, e.g. for examples/emu_cheb/experiments/multi_gpu.py)
    return dataclasses.replace(sd, interaction_matrix=lambda t: J3, hamiltonian_type=HamiltonianType.XY)

res = turbo.simulate(seq, noise, n_trajectories=2000, eval_fractions=fr, replace_sequence_data=to_heisenberg)
```

Options: `initial_state="0101"` (basis state, atom 0 first, 0 = ground / "u"), `single=True`, `seed=...`,
`bounds="gershgorin"`, `small_kernel=False`, `vectorized=False` (first validated turbo version), `memory_bytes=...`.
Results: `res.probabilities` (mean $|\psi|^2$ over all atoms; bad and leaked atoms in bit 0), `res.occupations` and
`res.leaked` per trajectory, `res.correlations` (mean $\langle n_in_j\rangle$), `res.stats` (jumps, matvecs, accuracy
indicators such as `jump_norm_dev` and `max_growth`). `on_state=f` (all engines): `f` receives psi at every output
time while the engine holds it (`f(j, traj_ids, psi, active)` for the noisy engines, `f(j, psi)` for the quench
solvers' `evolve`); default `None`, unchanged code path.

## Familiar API: `emu_cheb`

The same engines behind the emu-sv / emu-mps interface: [`emu_cheb`](../README.md)
(`ChebBackend(seq, config=ChebConfig(observables=[...], noise_model=..., n_trajectories=...)).run()` returns a pulser
`Results`; `optimization="auto" | "quench" | "turbo" | "fast" | "reference"` picks the engine). Examples:
`examples/emu_cheb/` (emu-sv's quench tutorials, `examples/emu_mps/heisenberg.ipynb`).

## Conventions

* Units: frequencies in rad/µs, sequence times in ns (µs inside the solvers). Atom 0 = most significant bit.
* Local basis as emu-mps: index 0 = ground ("g" / "u"), 1 = excited ("r" / "d"); $n = |1\rangle\langle1|$.
* $H = \sum_i \frac{\Omega_i}{2}(\cos\phi_i X_i + \sin\phi_i Y_i) - \sum_i \delta_i n_i + \sum_k\sum_{i<j} M_k[i,j]\, O_k(i)O_k(j)$
  with $(M, O) = (J, n)$ for Rydberg; $(C_3, X/\sqrt2), (C_3, Y/\sqrt2), (C_6, |0\rangle\langle0|)$ for pulser's XY
  channel; $(J^{xx}, X), (J^{yy}, Y), (J^{zz}, Z)$ for a Heisenberg stack.
* Drives are piecewise constant on emu-mps' time grid (`dt`, midpoint samples): both codes integrate the very same
  discretized pulse.

## How it works (short)

Step by step, with derivations and references: [../ALGORITHMS.md](../ALGORITHMS.md).

* **Chebyshev series.** With $\tilde H = (H - c)/w$ (spectrum in $[-1,1]$),
  $e^{-iHt}\psi = e^{-ict}\sum_k (2-\delta_{k0})(-i)^k J_k(wt)\, T_k(\tilde H)\psi$, $T_{k+1} = 2\tilde H T_k - T_{k-1}$:
  one matrix-vector product per term, about $wt$ terms; only the coefficients depend on $t$, so one series serves every
  output time. $[c-w, c+w]$ comes from Gershgorin (rigorous) or Lanczos (tighter, guarded).
* **Noise = quantum trajectories** (as emu-mps): between jumps $\psi$ evolves with $H_{\rm eff} = H - iG$,
  $G = \frac12\sum L^\dagger L$, and jumps when $\|\psi\|^2$ reaches a random threshold. $H_{\rm eff}$ is not
  Hermitian, but the same series converges: its numerical range lies in an ellipse around $[-1,1]$, the series is cut
  where $|J_k|\rho^k$ is negligible, and every series is checked against $\|T_k\psi\| \le (1+\sqrt2)\rho^k\|\psi\|$
  (a violation stops the run instead of returning wrong numbers). Pauli noise keeps $\rho = 1$. The terms of a
  non-Hermitian series grow like $\rho^{w\Delta}$ before they cancel, so every engine ends a segment where
  $\rho^{w\Delta} = 10^4$ (round-off $\lesssim 5\times10^{-12}$), and a series whose output norm exceeds its input's
  raises.
* **Jump times** to ~1e-15: interpolation of the norm between $m+1$ probe times, $m = 16 + \lceil x + 5x^{1/3}\rceil$
  with $x = w\Delta$ (Bessel-tail margin; reference, fast, turbo at large n), or Newton iteration with the exact derivative $dN/dt = -2\langle G\rangle$ (turbo, small registers on GPU).
* **Leakage**: the leaked atom is dark (nothing drives, couples to or leaves $|x\rangle$), so the trajectory continues
  without it. **Bad atoms** are removed, as in emu-mps. **Readout errors** are applied exactly to the probabilities.
* **Speed**: fused Triton step kernels (one launch per Chebyshev term), trajectories batched as rows of one block,
  shot-to-shot samples batched with per-row Hamiltonians, and for $2^n \le 4096$ a kernel that runs a whole series in
  one launch (one thread block per trajectory).
* **Memory**: a trajectory (batch row) of `noisy_cheb_fast` / `noisy_cheb_turbo` holds at most `ROW_VECTORS` = 103
  vectors of $2^n$ amplitudes (16 B each, 8 B with `single=True`: the 65-probe block of a long-window jump search, the
  32-vector ring, a few states), beside a fixed part (two $T\times2^n$ float64 output accumulators, $H$ caches of
  $2^n$ vectors bounded to 1 GB each). Batch sizes from 40 % of the free GPU memory (after emptying PyTorch's cache)
  minus the fixed part; a single trajectory may take up to 90 %; if even that does not fit, a `MemoryError` before
  any work (n = 25 in complex128 on a 40 GB A100: 51.5 GiB per trajectory). The reference engine stops with a clear
  `MemoryError` when its probe block does not fit (n ≈ 25+). No view keeps a large block alive.

## NMR signals (`fid_cheb`)

$F(t) = \mathrm{Tr}[C\,U(t)\rho_0 U(t)^\dagger]$ with $\rho_0 = \sum_i r_i Z_i/2$, $C = \sum_i (z_i Z_i + y_i Y_i)/2$,
H real symmetric (heisenberg_cheb_fast's), for G Hamiltonians at once; one reduction per Hamiltonian is kept, never
$|\psi|^2$ per row and time.

- `fid_basis`: exact, $\sum_m \langle m|\rho_0|m\rangle \langle m|U^\dagger C U|m\rangle$ over basis starts (n ≲ 12).
- `fid_typical`: $F = E_s[\langle Us|C|U\rho_0 s\rangle]$ over V vectors with entries ±1, two rows per vector, mean
  and standard error. With $S$ the symmetric part of $U^\dagger C U \rho_0$, Gaussian vectors have variance
  $2\sum_j |S_{jj}|^2 + 2\sum_{j\ne k}|S_{jk}|^2$, ±1 vectors only the second sum. At zero field ($\Omega = 0$,
  $J_{xx} = J_{yy}$) $F = \sum_i Z_i/2$ is conserved and $F(t) = \bar r \bar z\, n 2^n/4 + \mathrm{Tr}[C_\perp U \rho_\perp
  U^\dagger]$ exactly; only the second term is sampled (`subtract_conserved=True`, applied only when it holds).
  Exact zero-field diphosphane fragments (2 ³¹P + 4–8 ¹H, n = 6–10), against Gaussian vectors without the
  subtraction: 12×, 19×, 25× lower standard error (150–650× fewer vectors); the gain grows with n.
- Output times in chunks of 64, each one series from the previous chunk's final state (real and imaginary rows; the
  first chunk runs the real starts alone); identical to one series to 1e-15 (CPU, n = 13). Chunk, ring and vectors
  per batch are shrunk to fit the memory budget; vector k is seeded by (seed, k), so results do not depend on it.

GPU (one A100, 32 vectors, 512 points, diphosphane fragments, `test/emu_cheb/cluster/gpu_fid_check.py`, against
the previous Spynach `_typical_fid`): time to equal error 1100–2700x shorter at zero field (n = 10–16; standard error
25–37x lower, wall time 1.4–2x shorter), 2–7x at high field (the ±1 vectors give 1.0–1.2x there; the rest is one
Hamiltonian per group and real-only first chunks). Triton grouped kernel = CPU to 8e-16 (n = 8). Not measured: 18–22
spins.

### emu_cheb against emu-mps (`examples/emu_cheb/benchmarks/cheb_vs_mps.py`)

![emu_cheb vs emu-mps](../../examples/emu_cheb/benchmarks/cheb_vs_mps_data/cheb_vs_mps.png)

XY (`Jxx = Jyy = (a/r)^3`) and Heisenberg (`(1, 0.7, 1.3) (a/r)^3`) chains, all pairs, constant drive (Omega = 3,
delta = 1 rad/us) for 2 us from the ground state, dt = 10 ns, 11 output times; the same pulser samples for every code.
Noise: FRESNEL's default model (dephasing, relaxation, SPAM; a stand-in for these models), 100 trajectories (emu-mps
timed on 5 and scaled: its cost is linear in the trajectories). emu_cheb engines on one A100 (kernels compiled before
timing); emu-mps on the same GPU and on one CPU thread of a dedicated CPU node (faster than 8 threads at these sizes).
Arrows: fastest emu-mps / fastest emu_cheb at n = 16: 850x and 537x noiseless, 1830x and 1552x with noise. Noiseless
occupations agree with emu-mps to 3e-6–5e-5 (TDVP error at dt = 10 ns). Below n = 8 the engines use the torch step on
GPU (no Triton below 2^8 amplitudes), hence the bump at n = 4–6. Per-trajectory cost: emu-mps 2.3–35 s (CPU), emu_cheb
turbo 3–22 ms.

Noisy turbo against noisy emu-sv (same A100, 100 trajectories, 2 us; rerun 2026-11-04 after the stress-test fixes):

| n | turbo | emu-sv Monte Carlo (100 traj.) | emu-sv Lindblad (exact average) |
|---|---|---|---|
| 8 | 0.4 s | 310–960 s (820–2200x) | 23–27 s (60x) |
| 12 | 0.8–0.9 s | 430–1960 s (560–2200x) | 200–400 s (260–440x) |
| 16 | 1.9–2.4 s | 580–3270 s (300–1400x) | – (4^16 density matrix) |

Ranges span XY, Heisenberg and Rydberg; the lower speed-ups are Rydberg (diagonal interaction, emu-sv's cheapest).
Monte Carlo is like for like (sampled trajectories); against Lindblad turbo still carries 1/sqrt(100) sampling noise.
The rerun was 1.2–1.3x slower than the first one for every code, including the unchanged emu-sv and emu-mps (shared
node); relative to them emu_cheb's timings are unchanged (quench 1.03, fast 1.06, turbo 0.97, spread ~15%).

## Noise channels

| pulser channel | how | checked against emu-mps |
|---|---|---|
| dephasing, depolarizing | Lindblad jumps ($L^\dagger L \propto 1$) | yes (statistical) |
| relaxation | Lindblad jumps, non-Hermitian $H_{\rm eff}$ | yes |
| eff_noise (any 2×2 operators) | Lindblad jumps | yes |
| leakage (qutrit) | jumps into a dark state | yes |
| SPAM state preparation | bad atoms per sample (from PulserData) | yes (per trajectory) |
| SPAM readout | exact classical channel on P | yes (bitstrings) |
| amplitude, laser waist, detuning, high-frequency detuning, Doppler, register | per-sample drives / couplings (from PulserData) | yes (per trajectory) |
| hyperfine dephasing | digital basis only: not supported (nor by emu-mps) | – |

## Validation

All of it rerun with each engine (`noisy_cheb`, `noisy_cheb_fast`, `noisy_cheb_turbo`):

* **Exactness.** Single trajectories against dense quantum jumps with the same random numbers: ≤4e-15
  (`python -m emu_cheb.solvers.noisy_cheb`). Fast and turbo against the reference, trajectory by trajectory: ≤2e-14 on CPU and GPU,
  identical jump counts (`python -m emu_cheb.solvers.noisy_cheb_fast`, `python -m emu_cheb.solvers.noisy_cheb_turbo`,
  `test/emu_cheb/cluster/gpu_turbo_check.py`, `test/emu_cheb/cluster/gpu_turbo_large.py`). Noiseless pulse features (shaped pulses, local pulses + DMM, SLM mask, XY channel,
  Heisenberg with local pulses) against dense piecewise exponentials: ≤1.5e-15.
* **Lindblad limit.** Trajectory averages against the dense Lindblad equation: within 3 standard errors.
* **emu-mps** (`test/emu_cheb/validation/noisy_vs_emu_mps.py`, 3 atoms): every channel above, the pulse features with and without noise,
  FRESNEL's model (dephasing 0.222/µs, relaxation 0.01/µs, readout 0.15/0.06). Deterministic cases agree trajectory
  by trajectory to 3e-15–8e-11 (quenches, shot-to-shot channels) and up to 1e-6 for shaped / local / XY pulses —
  emu-mps' own TDVP error, ours being ≤1.5e-15 against dense exponentials. Random cases agree within the statistics
  (max z ≤ 3.0 over 33 values), with noise effects of 6–18 standard errors. FRESNEL with 2000 emu-mps trajectories
  (cluster array) and exact Lindblad: all three agree (max z ≤ 2.9), noise effect 39 standard errors.
* **Memory** (`test/emu_cheb/cluster/gpu_memory_check.py`, A100-40GB, time-dependent drive): peak 15 GiB (reference, n = 24),
  20–21 GiB (fast / turbo, n = 24, 8 trajectories, on that workload's short windows: not an upper bound), 34 GiB
  (`heisenberg_cheb_fast.evolve`, n = 26); no growth across repeated runs. Upper bound of fast / turbo per batch:
  rows × 103 × $2^n$ × 16 B + 2 $T$ $2^n$ × 8 B + $H$ caches (`_plan_bytes`), reached by jumps in windows longer than
  32 / w (long segments under dephasing + relaxation): 25.75 GiB per trajectory at n = 24, one trajectory per batch
  on a 40 GB A100 (before the fix of 2026-11-03 this path needed ~43 GiB and ran out of memory;
  `test/emu_cheb/test_noisy_memory.py` checks the bound on CPU).

### Stress tests

`test/emu_cheb/test_stress.py` runs the solvers and `ChebBackend` over a grid of cases plus seeded random draws
(`stress_cases.py`: chains, rings, squares, triangular and isolated clusters, close-packed atoms at 2.5 µm,
tetrahedron, bipyramid, stacked lines, cube, random 2D/3D registers; Rydberg, XY and XYZ couplings; zero, tiny and
large Ω and δ, local, phased, shaped and piecewise drives; durations from 0 to 6 µs; every noise channel, extreme
rates, SPAM and FRESNEL's model). Two tiers, chosen by `EMU_CHEB_STRESS`:

* **light** (n ≤ 5, CPU, ~13 min, 980 cases): quench solvers against dense `expm` (1e-10, both bounds) and register
  symmetry; noisy engines against dense jumps with the same random numbers (1e-8), fast = turbo (1e-8), turbo's mean
  against dense Lindblad (z ≤ 5), turbo's `jump_norm_dev` ≤ 1e-13; `ChebBackend` against emu-sv (1e-8).
* **heavy** (n up to 16, pasqal-dgx): `ChebBackend` against emu-sv (1e-7) and emu-mps (1e-6), noisy `ChebBackend`
  against emu-sv's Lindblad solver and emu-mps (5 standard errors, bitstrings under extreme SPAM), CUDA against CPU
  for the quench solvers (1e-10) and the noisy engines (1e-8).

Every check appends one JSON row (error, tolerance, timings, solver stats; solver exceptions as failed rows) to
`emu_cheb/notebooks/stress_results/<tier>_<device>.jsonl`; `emu_cheb/notebooks/stress_tests.ipynb` shows them.
Three always-on tests lock the fixes the suite led to: the norm check scaled with the series length, the probe
count, and the relaxation segment cap with its guard.

Errors the quench solvers' `evolve` raises besides malformed input: `ValueError` if one series would need more than
`MAX_SERIES_TERMS` = 2e6 terms (atoms far too close or wrong units: a 0.5 µm pair at 40 µs needs ~1e9 terms);
`FloatingPointError` if $\max|\sum P - 1|$ exceeds $\max(10^{-12}, \epsilon K)$ for a $K$-term series
(`norm_tol`; float64 round-off grows like $K$), or if the Chebyshev vectors grow with Gershgorin bounds.

Statistical tests take the per-trajectory spread from a large separate sample: early in a trajectory,
population-changing jumps are rare events and a small sample's own spread underestimates the error.

How to rerun: `pytest test/emu_cheb` (the backend, the `on_state` hooks; ~15 s, CPU) and the self-checks
(`python -m emu_cheb.solvers.<engine>`, or `EMU_CHEB_SELF_CHECKS=1 pytest test/emu_cheb`; minutes, CPU);
`python test/emu_cheb/validation/noisy_vs_emu_mps.py --engine turbo` (emu-mps results of cases without shot-to-shot
noise are cached in `EMU_MPS_CACHE`); the notebooks; the GPU checks through `test/emu_cheb/cluster/run_*.sh`.
Stress suite: `EMU_CHEB_STRESS=light pytest test/emu_cheb/test_stress.py` (one case: `-k "<case id>"`;
`EMU_CHEB_STRESS_DRAWS`, `EMU_CHEB_STRESS_SEED`, `EMU_CHEB_STRESS_OUT` change the random draws and the results file);
on pasqal-dgx `sbatch test/emu_cheb/cluster/run_stress_gpu.sh` / `run_stress_cpu.sh` (heavy; `TIER=light` for the
light tier, `K="<expr>"` for one family).

## Performance (measured, one A100-40GB unless noted)

Noiseless, Heisenberg XYZ chain, quench to 4 µs, 19 output times (`heisenberg_cheb_fast.evolve`):

| n | 16 | 20 | 22 | 24 | 26 |
|---|---|---|---|---|---|
| Gershgorin | 0.37 s | 0.46 s | 0.67 s | 1.7 s | 6.9 s |
| Lanczos | 0.05 s | 0.10 s | 0.30 s | 1.4 s | 6.6 s |

(emu-mps at 2 µs, 11 times: 68–129 s at n = 20–24, error 1e-5 to 1e-11.)

Noisy, FRESNEL noise model, per trajectory:

| n | emu-mps | noisy_cheb (reference) | noisy_cheb_fast | noisy_cheb_turbo |
|---|---|---|---|---|
| 8 (2 µs) | 34 s | 0.11 s | 4.7 ms | 1.5 ms |
| 10 (2 µs) | 46 s | 0.12 s | 6.3 ms | 1.8 ms |
| 12 (2 µs) | 62 s | 0.16 s | 9.3 ms | 4.0 ms |
| 14 (4 µs) | | | 36 ms | 22 ms |
| 16 (4 µs) | 172 s | 0.46 s | 91 ms | 68 ms |
| 18 (4 µs) | | | 312 ms | 276 ms |
| 20 (4 µs) | 241 s | 1.96 s | 1.33 s | 1.25 s |

Shot-to-shot noise (amplitude, Doppler + Lindblad), 2 µs, n = 8–12: turbo 9.6–13 ms per trajectory, 12–14× faster than
noisy_cheb_fast (which cannot batch samples with different H). From n ≈ 18 both are limited by memory traffic of the
same kernels; turbo keeps 5–15 % (Lanczos bounds, cheaper jumps).

What each step contributes (measured, from the tables above and the runs cited):

| step | gain |
|---|---|
| fast vs reference (batched trajectories, jump detection at segment ends) | 17–23× at n = 8–12, 5× at n = 16, 1.5× at n = 20 |
| turbo vs fast, Lindblad noise (batched jumps, Newton jump location, single-launch kernel) | 2.3–3.5× at n = 8–12, 1.3× at n = 16, 1.07× at n = 20 |
| turbo vs fast, shot-to-shot noise (one batch for samples with different H) | 12–14× at n = 8–12 |
| `single=True` (complex64; means within ~5e-7 of complex128) | 1.37× (n = 10), 1.77× (n = 20), 1.92× (n = 22) |
| two GPUs (`examples/emu_cheb/experiments/multi_gpu.py`) | 1.62× wall / 1.79× compute on an 80 s run (n = 18), plus ~4.5 s worker start-up |
| tiled step kernel (`examples/emu_cheb/experiments/tiled_step.py`) | none: correct but slower in Triton |

From n ≈ 18 the run time is memory traffic of the step kernel, which is why turbo's lead over fast fades; further
gains need cheaper jump location or a hand-written CUDA tiled kernel.

## Experiments (`examples/emu_cheb/experiments/`)

* **Tiled step kernel** (`tiled_step.py`): handles groups of bits per thread block so that all their flips happen in
  registers (2–3 passes over the state per step instead of ~12). Correct (2e-16 / 1e-7), but slower in Triton (best
  0.64 vs 0.52 ms per step at n = 22): in-tile permutations (reshape + flip, `tl.gather`) cost more than the DRAM
  traffic saved. A gain needs a CUDA kernel with an explicit shared-memory tile (cuStateVec-style).
* **Multi-GPU** (`multi_gpu.py`): one process per GPU, same per-trajectory random streams, identical results;
  worthwhile for runs of a minute or more (SequenceData must be picklable).

## Fast iteration on the cluster

`test/emu_cheb/cluster/runner.py` keeps torch / pulser / emu-mps imported, Triton kernels compiled and test data cached on a GPU
allocation, and runs task files dropped into its inbox (modules reloaded when changed): a test takes seconds instead of
a batch job. Start it from the repository root inside tmux, with emu_cheb installed in the cluster's environment
(`pip install -e ci/emu_cheb`; release the allocation when done):

```
srun -p internal -G2 -c 16 --mem 96G --time 02:00:00 python -u test/emu_cheb/cluster/runner.py /work/<user>/runner
```

Tasks are Python files executed in the runner namespace (`G` persists across tasks); upload them under a temporary
name and rename into `<dir>/inbox/` (the runner must not read a half-written file); output appears in
`<dir>/outbox/<name>.out`, then `<name>.done`. Do not start multiprocessing from a task: run such scripts as a
subprocess (`examples/emu_cheb/experiments/multi_gpu_check.py`).

## Known limitations and caveats

* State vector: n ≲ 26 on one 40 GB GPU.
* Time-dependent drives restart the series at every drive step (piecewise constant, as emu-mps): exact, but the
  one-series advantage of quenches is lost (~10–15 terms per 10 ns step).
* Lanczos bounds only for sequences with at most 8 constant pieces (otherwise the Lanczos work exceeds the savings).
* The single-launch kernel needs a GPU and $2^n \le 4096$ (n ≤ 12).
* Leakage: operators must stay in {g, r} or map {g, r} into x, never leave x.
* Suspected emu-base issue (affects emu-mps and us alike, since we use its operators): `eff_noise` 3×3 operators are
  converted from pulser's basis by flipping only their {g, r} block, so a leakage operator $|x\rangle\langle r|$
  arrives as $|x\rangle\langle g|$ (`emu_base/jump_lindblad_operators.py`).
* FRESNEL's device spec is fetched from Pasqal Cloud and kept outside the repository (`FRESNEL_SPECS`, default
  `~/.cache/pasqal/fresnel_specs.json`).
