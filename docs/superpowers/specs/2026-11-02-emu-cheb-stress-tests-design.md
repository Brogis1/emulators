# emu_cheb stress tests: register shapes and parameter regimes, light and heavy tiers

Date: 2026-11-02. Status: design approved 2026-11-02 (tables, 3D shapes and the results notebook added on request;
details revised the same day while planning: two duration sets, heavy N up to 16, JSON results).

## Goal

The current tests (`test/emu_cheb/`, engine self-checks) validate the engines at a handful of hand-picked points:
1D chains, one seed, Omega and delta of order 1, t <= 1.5 us, CPU only. A stress suite sweeps register shapes,
parameter regimes, durations and noise regimes so that a failing engine shows up, and says which case broke it.

Two tiers, one case generator:

- **light**: tiny registers (N <= 5), raw solvers against dense references, plus `ChebBackend` against emu-sv on the
  same tiny registers; CPU. About 15 minutes in full; one family (`-k quench`, `-k noisy`, `-k backend`) or one case
  in seconds. For fast local debugging, and the first thing run on the cluster.
- **heavy**: larger registers (N up to 16), full pulser sequences through `ChebBackend` against the original
  emulators (emu-sv, emu-mps), and every GPU result against the same case on CPU; on pasqal-dgx.

Dense references only in light mode; the comparison of record is emu-sv / emu-mps.

## Files

| File | Content |
|---|---|
| `test/emu_cheb/stress_cases.py` | `Case` dataclass and the tables below as dicts (`SHAPES`, `DRIVES`, `DURATIONS`, `PULSER_DURATIONS`, `NOISE`); case lists `quench_cases(tier)`, `noisy_cases(tier)`, `backend_cases(tier)`, `noisy_backend_cases()`, `random_cases(tier, kind, k, base)`; converters `quench_inputs(case)` (quench solvers), `sequence_data(case)` (noisy engines), `pulser_sequence(case)`, `observables(case)`, `initial_state(case)`, `noise_model(case)` (backends) |
| `test/emu_cheb/test_stress.py` | light and heavy tests, parametrized over the cases; skipped unless `EMU_CHEB_STRESS` is set (the series-length guard test always runs) |
| `test/emu_cheb/cluster/run_stress_gpu.sh` | Slurm template, partition `internal`, 1 GPU: `EMU_CHEB_STRESS=heavy EMU_CHEB_DEVICE=cuda pytest test/emu_cheb/test_stress.py` |
| `test/emu_cheb/cluster/run_stress_cpu.sh` | Slurm template, partition `cpu`: same with `EMU_CHEB_DEVICE=cpu` |
| `emu_cheb/notebooks/stress_results/<tier>_<device>.jsonl` | one JSON line per check (case, check, error, tolerance, pass, timings, solver stats), appended by every run |
| `emu_cheb/notebooks/stress_tests.ipynb` | showcase of the results: coverage tables, register gallery, errors against tolerances, series length, noise z-scores, heavy tier against N, CPU vs GPU |

`emu_cheb/notebooks` is excluded from the wheel (`ci/emu_cheb/pyproject.toml`).

Run switches (environment, as `EMU_CHEB_SELF_CHECKS`):

| Variable | Values | Default |
|---|---|---|
| `EMU_CHEB_STRESS` | `light`, `heavy` | unset: suite skipped |
| `EMU_CHEB_DEVICE` | `cpu`, `cuda` | `cpu` |
| `EMU_CHEB_STRESS_DRAWS` | random draws per test | light 20, heavy 100 |
| `EMU_CHEB_STRESS_SEED` | base seed of the random draws | 0 |
| `EMU_CHEB_STRESS_OUT` | results file | `emu_cheb/notebooks/stress_results/<tier>_<device>.jsonl` |

One case alone: `pytest test/emu_cheb/test_stress.py -k "rydberg-square4-big_omega-long"` or `-k rand-quench17`. Grid
ids are `{model}-{shape}{N}-{drive}-{duration}-{noise}-{initial}`; random draws `rand-{kind}{seed}`.

## What is tested

### Register shapes (Rydberg: C6 / r^6; XY and Heisenberg: C3 / r^3; pulser MockDevice's C6, C3; spacing 7 um unless stated)

| id | Layout | light N | heavy N | Stresses |
|---|---|---|---|---|
| `single` | 1 atom | 1 | - | n = 1, no couplings |
| `pair_close` | 2 atoms, 4 um | 2 | - | wide spectrum, many Chebyshev terms |
| `pair_far` | 2 atoms, 50 um | 2 | - | J ~ 0: nearly decoupled |
| `chain` | 1D line | 4 | 10, 12, 16 | baseline (what existed before) |
| `ring` | regular polygon, 7 um sides | 5 | 10 | periodic; every atom equivalent |
| `square` | 2x2 / 3x3 / 3x4 / 4x4 | 4 | 9, 12, 16 | 2D, diagonal couplings |
| `triangular` | the N triangular-lattice sites nearest the origin | 3 | 10 | frustrated geometry |
| `cluster_isolated` | N - 1 atoms on a 4.5 um triangular patch + 1 at 80 um | 4 | 10 | zero row in J, decoupled atom |
| `close_dense` | 3 atoms 2.5 um apart | 3 | - | very wide spectrum, longest series |
| `tetrahedron` | 3D, regular tetrahedron, 7 um edges | 4 | - | 3D, every atom equivalent (pulser `Register3D`) |
| `bipyramid` | 3D, triangular bipyramid | 5 | - | 3D, two coupling scales |
| `stacked_lines` | 3D, two parallel lines 7 um apart in z | 4 | 12 | 3D layers |
| `cube` | 3D, 2x2x2 / 2x2x3 | - | 8, 12 | 3D lattice |
| `random_2d`, `random_3d` | uniform in a box of side 7 N^(1/d) um, min distance 4 um | 3-5 | 8-12 | random draws only |

Models on every layout: `rydberg` (C6 / r^6 n_i n_j), `xy` (pulser XY channel, C3 / r^3 (XX + YY) / 2), `xyz`
(Heisenberg (Jxx, Jyy, Jzz) = (1, 0.5, -0.3) C3 / r^3, `heisenberg=` in ChebConfig / SVConfig). Quench and noisy
engines run `rydberg` and `xyz`; the backends all three.

### Drive regimes (rad/us)

| id | Omega | delta | phi | Pulse | Used by |
|---|---|---|---|---|---|
| `typical` | 3 | 2 | 0 | constant | all |
| `omega_zero` | 0 | 2 | 0 | constant | quench, backend (diagonal H: pure phases) |
| `delta_zero` | 3 | 0 | 0 | constant | quench (resonant) |
| `tiny_omega` | 1e-6 | 1 | 0 | constant | quench (perturbative) |
| `big_omega` | 200 | 5 | 0 | constant | all (many terms, Lanczos interval) |
| `big_delta` | 1 | -300 | 0 | constant | quench, backend (large spectral centre shift, phase e^{-ict}) |
| `local` | per atom x U(0.5, 1.5) | per atom x U(0.5, 1.5) | 0 | constant | quench (inhomogeneous drive) |
| `phase` | 3 | 2 | 0.7 | constant | backend (laser-phase gauge, turbo path) |
| `shaped` | Blackman, area pi | ramp -5 -> 5 | 0 | pulser waveform | backend (turbo path) |
| `piecewise` | U(1, 4) per step and atom | U(-2, 2) | 0 | piecewise constant | noisy engines |

### Durations (us)

| id | Quench solvers (output times) | Backends and noisy engines (pulser: integer ns) |
|---|---|---|
| `t0_only` | 0 | - |
| `short` | 0, 1e-4, 1e-3 | 0, 0.02, 0.05 |
| `typical` | 0, 0.5, 0.5 (repeated), 2 | 0, 0.5, 1, 2 |
| `long` | 0, 3, 6 | 0, 3, 6 |

### Noise regimes

| id | Content | Raw engines (light) | Backend (heavy) |
|---|---|---|---|
| `none` | noiseless | quench | all noiseless cases |
| `zero_rate` | dephasing and relaxation declared with rate 0 | yes | yes |
| `dephasing`, `depolarizing`, `relaxation` | each alone, rate 0.5 /us | yes | yes |
| `eff_noise` | general non-Hermitian 2x2 operator | yes | yes (rydberg) |
| `high_rate` | dephasing + relaxation at 20 /us | yes | yes |
| `bad_atoms` | relaxation 0.5 /us + state preparation error (raw: atom 1 bad; pulser: `state_prep_error=0.3`) | yes | yes |
| `spam_extreme` | relaxation 0.5 /us + readout `p_false_pos=0.3`, `p_false_neg=0.2` | - | yes, bitstrings too |
| `shot_to_shot` | `amp_sigma=0.2`, `detuning_sigma=2.0`; raw: one turbo batch with spectral widths spread 100x | mixed-width batch | yes |
| `fresnel` | FRESNEL's `default_noise_model` from `FRESNEL_SPECS` (values not in the repo); skipped if the file is missing | - | yes |

Leakage stays with `test/emu_cheb/validation/noisy_vs_emu_mps.py`, which already compares it against emu-mps.

Initial states (backend tier): ground and Neel, alternating over the cases (the raw engines start from the ground
state).

## Checks

| Tier | What runs | Reference | Pass criterion |
|---|---|---|---|
| always | quench `evolve` on a spectrum x duration beyond `MAX_SERIES_TERMS` | - | `ValueError` naming the limit, at once |
| light | `rydberg_cheb_fast.evolve`, `heisenberg_cheb_fast.evolve`, both bounds | dense `expm` (`_dense_reference`) | max abs(psi - ref) <= 1e-10 |
| light | `noisy_cheb` single trajectories | dense quantum jumps, same random numbers (`_dense_trajectory`) | max abs(dP) <= 1e-8 |
| light | `noisy_cheb_fast` vs `noisy_cheb_turbo` | each other, same seed | per trajectory <= 1e-8 |
| light | `noisy_cheb_turbo`, trajectory mean | dense Lindblad (`_dense_lindblad`) | z <= 5 on <n_i>(t) |
| light | `noisy_cheb_turbo`, one batch with widths spread 100x, both bounds | `noisy_cheb_fast` | per trajectory <= 1e-8 |
| light | `ChebBackend`, N <= 5, noiseless | emu-sv, `krylov_tolerance=1e-12` | <= 1e-8 on occupations, correlations, energy / max(1, abs(E)) |
| heavy | `ChebBackend` noiseless, N <= 16 | emu-sv | <= 1e-7 (same quantities) |
| heavy | `ChebBackend` noiseless, N >= 10, rydberg / xy, ground state, typical / shaped drive | emu-mps, bond dimension 2^(N/2) (exact), precision 1e-10 | <= 1e-6 |
| heavy | `ChebBackend` noisy, N <= 9 | emu-sv Lindblad (sampled noise: 200 samples) | abs(mean difference) <= 5 s sqrt(1/N_cheb + 1/N_ref) on <n_i>(t), s the per-trajectory spread; bitstrings for `spam_extreme` |
| heavy | `ChebBackend` noisy, chain of 10, dephasing / relaxation | emu-mps, 200 trajectories | same bound |
| heavy (cuda) | quench solvers and noisy fast / turbo on `cuda` | the same case on `cpu`, same seed | <= 1e-10 (quench), <= 1e-8 (noisy, complex128) |
| light, quench | registers with every atom equivalent (`pair_*`, `ring`, `tetrahedron`), uniform drive | reference-free | max over atoms of abs(<n_i> - <n_0>) <= 1e-10 |

Failure messages carry the case id, the worst error and the solver stats (matvecs, segments, bounds, engine), so a case
can be rerun alone at once; every check, passed or not, is one line of the results file.

## Found while scoping

A probe of the quench solvers (2026-11-02) ran 2 atoms 0.5 um apart (J ~ 5e7 rad/us) to t = 40 us: about w t ~ 1e9
Chebyshev terms; the run gave no warning or refusal and had not finished when stopped (that case is the likely culprit,
not isolated yet). The suite includes such a case expecting a clear error; the solvers get a series-length guard
(estimated terms above `MAX_SERIES_TERMS` -> ValueError naming w t_max).

The same probe at feasible extremes (2 um pair, t <= 6 us) passed: 864 quench cases (9 shapes x 6 drive regimes x
4 durations x 2 solvers x 2 bounds, N <= 5, CPU) all within 1e-10 of dense expm, in about 4 minutes. The quench
solvers look sound; the noisy engines, the backend wiring and the GPU paths are still unprobed.

3D probe (same day): 192 quench cases on 4 3D registers (tetrahedron, bipyramid, stacked lines, random) within 1e-10
of dense expm; `ChebBackend` on pulser `Register3D` (Rydberg and XY channels, quench and turbo paths) agrees with
emu-sv on occupations, correlations and energy: <= 2e-13 (Rydberg), <= 6e-9 (XY, C3 / r^3: absolute energy error on a
close random register; hence the energy is compared relative to its scale).

## Out of scope

Performance and memory benchmarks (`examples/emu_cheb/benchmarks/`), `fid_cheb` (own tests in `test_fid.py`),
multi-GPU experiments, leakage (see above).
