"""Stress tests of emu_cheb over register shapes (1D, 2D, 3D), drive regimes, durations and noise (stress_cases.py).

Opt-in, as the self-checks: EMU_CHEB_STRESS=light (N <= 5: raw solvers and ChebBackend against exact dense
references; CPU, ~22 min, one family with -k quench / noisy / backend) or heavy (N <= 13 against exact dense references
on both sides of every size switch of emu_cheb (stress_cases.DENSE_SIZES), cuda against cpu, N <= 16 cross-checks;
pasqal-dgx, cluster/run_stress_{gpu,cpu}.sh; above the dense range, n = 14-20, each hyperparameter moved against its
default and invariants, and the cost from n = 8 to 24: -k "large or cost"). Pass / fail is decided by exact
references, knob-vs-default agreement and invariants: rows against emu-sv / emu-mps (not exact: Krylov / TDVP step
errors) carry role="cross-check", timings role="cost", and never fail a test.
EMU_CHEB_DEVICE=cpu|cuda. Every check appends one JSON line to EMU_CHEB_STRESS_OUT (default
emu_cheb/notebooks/stress_results/<tier>_<device>.jsonl), shown by emu_cheb/notebooks/stress_tests.ipynb.
Tables: docs/superpowers/specs/2026-11-02-emu-cheb-stress-tests-design.md.
One case alone: pytest test/emu_cheb/test_stress.py -k "rydberg-square4-big_omega-long"."""
import contextlib
import dataclasses
import json
import logging
import math
import os
import pathlib
import sys
import time

import numpy as np
import pytest
import torch
from scipy.special import jv

from emu_base import PulserData
from emu_cheb import BitStrings, ChebBackend, ChebConfig, StateResult
from emu_cheb.solvers import heisenberg_cheb_fast as hcf
from emu_cheb.solvers import noisy_cheb, noisy_cheb_fast, noisy_cheb_turbo
from emu_cheb.solvers import rydberg_cheb_fast as ryd
from emu_sv import Solver, SVBackend, SVConfig

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).parent))  # stress_cases, next to this file
sys.path.insert(0, str(ROOT / ".claude" / "skills" / "emu-cheb"))  # dense_reference, the skill's exact references

import dense_reference as dr  # noqa: E402
import stress_cases as sc  # noqa: E402

TIER = os.environ.get("EMU_CHEB_STRESS")
DEVICE = os.environ.get("EMU_CHEB_DEVICE", "cpu")
DRAWS = int(os.environ.get("EMU_CHEB_STRESS_DRAWS", 100 if TIER == "heavy" else 20))
SEED = int(os.environ.get("EMU_CHEB_STRESS_SEED", 0))
OUT = pathlib.Path(os.environ.get("EMU_CHEB_STRESS_OUT",
                                  ROOT / "emu_cheb" / "notebooks" / "stress_results" / f"{TIER}_{DEVICE}.jsonl"))
pytestmark = pytest.mark.filterwarnings("ignore")
light = pytest.mark.skipif(TIER != "light", reason="opt-in: EMU_CHEB_STRESS=light")
heavy = pytest.mark.skipif(TIER != "heavy", reason="opt-in: EMU_CHEB_STRESS=heavy")


def check(name, case, error, tol, **extra):
    """Record one check as a JSON line of OUT (appended: the notebook keeps the last line per tier, device, check, case
    and bounds) and return [] if error <= tol, else [message]. Tests collect the messages and assert once at the end,
    so every check of a case is recorded even when an early one fails. role="cross-check" (against emu-sv / emu-mps)
    and role="cost" (timings): recorded with their verdict, never returned as a failure."""
    error = float(error)
    error = error if error == error else float("inf")  # NaN fails
    row = dict(tier=TIER, device=DEVICE, check=name, error=error, tol=float(tol), passed=error <= tol, time=time.time(),
               **(case.summary() if case is not None else {}), **extra)
    if TIER:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("a") as f:
            f.write(json.dumps(row, default=float) + "\n")
    if row["passed"] or extra.get("role") in ("cross-check", "cost"):
        return []
    return [f"{name} {row.get('case')}: error {error:.2e} > tol {tol:.0e} {extra}"]


def _triton(n, device):
    """The quench solvers' step runs the Triton kernel (rydberg_cheb_fast / heisenberg_cheb_fast _make_step)."""
    return bool(ryd.triton is not None and ryd.USE_TRITON and torch.device(device).type == "cuda"
                and 2 ** n >= ryd.TILE)


def switch_path(case, expected, taken, **extra):
    """cuda: a failed row when a size switch did not take the expected path (a moved threshold, Triton missing), so a
    switch cannot silently degenerate to one side; thresholds written out here, not read from the solvers. cpu: []."""
    if DEVICE != "cuda":
        return []
    return check("switch_path", case, float(expected != taken), 0.0, expected=expected, taken=taken, **extra)


def _small_expected(n_good):
    """turbo's single-launch kernel (vectorized: one output per series, MP = SMALL_M = 4 accumulators) on cuda for
    32 <= 2^n <= SMALL_DIM = 4096 with 4 x 2^n <= SMALL_ELEMS = 16384: n = 5 .. 12 (n = good atoms; no case leaks)."""
    return 5 <= n_good <= 12


# ---------------------------------------------------------------- always on


def test_series_length_guard():
    """A spectrum x duration needing more than MAX_SERIES_TERMS Chebyshev terms is refused at once instead of running
    for hours (found by the 2026-11-02 probe: 2 atoms 0.5 um apart, J ~ 5e7 rad/us, to 40 us: w t ~ 1e9)."""
    J = ryd.couplings(np.array([[0, 0], [0.5, 0]]))[None]  # w ~ J / 2 ~ 2.8e7 rad/us: w t ~ 5.5e6 terms at 0.2 us
    omega, delta = np.ones((1, 2)), np.zeros((1, 2))
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="MAX_SERIES_TERMS"):
        ryd.evolve(J, omega, delta, [0.0, 0.2], device="cpu")
    with pytest.raises(ValueError, match="MAX_SERIES_TERMS"):
        hcf.evolve(np.stack([J[0]] * 3)[None], omega, delta, [0.0, 40.0], device="cpu")
    assert time.perf_counter() - t0 < 10


def test_norm_tol_scales_with_series_length():
    """norm_tol(K) = max(1e-12, eps K): 2.5 um apart, Omega = 1e-6, to 2 us (K = 6.7e4) the state is right but
    |sum P - 1| = 1.7e-12 (the fixed 1e-12 check raised: rydberg-close_dense3-tiny_omega-typical)."""
    assert ryd.norm_tol(1000) == 1e-12 and ryd.norm_tol(10 ** 6) == np.finfo(np.float64).eps * 10 ** 6
    case = sc.make_case("rydberg", "close_dense", 3, "tiny_omega", "typical")
    module, J, omega, delta, times = sc.quench_inputs(case)
    stats: dict = {}
    psi = module.evolve(J, omega, delta, times, device="cpu", output="state", stats=stats).numpy()[:, 0]
    assert stats["norm_dev"] > 1e-12  # the case still needs the scaled check
    assert np.abs(psi - module._dense_reference(J[0], omega[0], delta[0], times)).max() <= 1e-10


def test_probe_count_window():
    """_probe_window inverts _probe_count on the whole probe range, and m = _probe_count(x) leaves |J_m(x)| <= 2e-14,
    the interpolation error of the norm's fastest component (a margin of 16, m = 16 + ceil(x), left 1.9e-6)."""
    assert [noisy_cheb._probe_count(noisy_cheb._probe_window(m)) for m in range(17, 65)] == list(range(17, 65))
    xs = np.linspace(1e-3, noisy_cheb._probe_window(64), 50)
    assert max(abs(jv(noisy_cheb._probe_count(x), x)) for x in xs) <= 2e-14


def test_noisy_segment_cap(monkeypatch):
    """Relaxation (rho = 1.13, w = 664 rad/us, 2 us): fast and turbo equal noisy_cheb trajectory by trajectory (same
    streams) only because segments stop where rho^(w s) = SERIES_GROWTH; uncapped, the series' cancellation of terms
    ~1e25 destroyed the state (half the jumps missed) and _check_contraction must raise instead."""
    case = sc.make_case("rydberg", "pair_close", 2, "typical", "typical", "high_rate", durations=sc.PULSER_DURATIONS)
    sd, fr = sc.sequence_data(case), sc.fractions(case)
    model = noisy_cheb._Model(sd, torch.device("cpu"))
    out_times, stats = model.output_times(fr), dict(TRAJ_STATS)
    P = torch.stack([model.trajectory(out_times, np.random.default_rng(s), stats)[0]
                     for s in np.random.SeedSequence(5).spawn(4)])
    occ = ryd.moments(P, case.n)[0]
    for engine in (noisy_cheb_fast, noisy_cheb_turbo):
        res = engine.run_sequence_data([sd] * 4, fr, seed=5)
        assert (res.occupations - occ).abs().max() <= 1e-10, engine.__name__
        assert res.stats["jumps"] == stats["jumps"], engine.__name__
    monkeypatch.setattr(noisy_cheb, "SERIES_GROWTH", math.inf)
    for engine in (noisy_cheb_fast, noisy_cheb_turbo):
        with pytest.raises(FloatingPointError, match="round-off destroyed the state"):
            engine.run_sequence_data([sd] * 4, fr, seed=5)


def test_cases_are_well_formed():
    """Unique ids per family, positions of the right dimension and spacing, sizes as in the spec tables."""
    import stress_cases as sc
    dense = (sc.dense_backend_cases("cpu"), sc.dense_backend_cases("cuda"), sc.quench_dense_cases(),
             sc.noisy_heavy_cases("cuda"), sc.noisy_dense_cases("heavy"))
    for tier in ("light", "heavy"):
        for family in (sc.quench_cases(tier), sc.noisy_cases(tier), sc.backend_cases(tier),
                       sc.random_cases(tier, "quench", 10, 0), sc.random_cases(tier, "backend", 10, 0)) + (
                       dense if tier == "heavy" else (sc.noisy_dense_cases("light"),)):
            ids = [c.id for c in family]
            assert len(ids) == len(set(ids)), [i for i in ids if ids.count(i) > 1][:3]
            for c in family:
                assert c.positions.ndim == 2 and c.positions.shape[1] in (2, 3) and c.n >= 1, c.id
                if c.n > 1:
                    r = np.linalg.norm(c.positions[:, None] - c.positions[None], axis=-1)[np.triu_indices(c.n, 1)]
                    assert r.min() >= 2.5 - 1e-9, (c.id, r.min())
                assert np.all(np.diff(c.times) >= 0) and c.times[0] == 0, c.id
                assert c.n <= (5 if tier == "light" else 16), c.id
    assert {c.positions.shape[1] for c in sc.quench_cases("light")} == {2, 3}  # 1D / 2D layouts and 3D ones
    assert len(sc.noisy_backend_cases()) > 0
    for family in (sc.large_quench_cases("cuda"), sc.large_noisy_cases("cuda"), sc.cost_cases()):  # n up to 24
        assert len({c.id for c in family}) == len(family)
        for c in family:
            r = np.linalg.norm(c.positions[:, None] - c.positions[None], axis=-1)[np.triu_indices(c.n, 1)]
            assert r.min() >= 4 - 1e-9 and c.n <= 24 and c.times[0] == 0, c.id
    assert sorted(map(len, sc.symmetry_orbits(sc.SHAPES["square"][0](16)))) == [4, 4, 8]  # corners, centre, edges
    assert [len(o) for o in sc.symmetry_orbits(sc.SHAPES["ring"][0](20))] == [20]
    assert all(len(o) == 1 for o in sc.symmetry_orbits(sc.SHAPES["random3d"][0](20)))
    for c in sc.dense_backend_cases("cuda") + sc.noisy_dense_cases("light"):  # the new drives build (local, piecewise)
        sc.pulser_sequence(c)
        if c.shape == "lattice3d":  # genuinely 3D from n = 4: not coplanar
            assert np.linalg.matrix_rank(c.positions[1:] - c.positions[0]) == 3, c.id


def test_dense_values_on_cpu():
    """dense_values returns cpu tensors whatever the default device around it (on cuda a tensor built under the cuda
    default device met ChebBackend's cpu results: every backend_vs_dense row failed with a device mismatch). On a
    cpu-only machine the stand-in is the meta device (no data: any tensor left on the default device is meta), and the
    independent moments match dense_reference.state_dynamics from a non-symmetric start (bit order)."""
    case = sc.make_case("rydberg", "chain", 2, "typical", "short", initial="neel", durations=sc.PULSER_DURATIONS)
    seq, extra = sc.pulser_sequence(case)
    config = ChebConfig(observables=sc.observables(case), initial_state=sc.initial_state(case), gpu=False,
                        log_level=logging.WARN, **extra)
    sd, bits = _sample(seq, config)
    assert bits == "10"
    rows = list(range(len(sd.target_times)))
    with torch.device("meta"):
        occ, corr, energy, _ = dense_values(case, seq, sd, bits, rows, "cpu")
    assert {t.device.type for t in (occ, corr, energy)} == {"cpu"}
    assert torch.equal(occ[0], torch.tensor([1.0, 0.0], dtype=torch.float64))
    assert (occ - dr.state_dynamics(sd, dense_interaction(case, seq), bits)[rows]).abs().max() < 1e-12
    assert torch.equal(torch.diagonal(corr, dim1=1, dim2=2), occ)


# ---------------------------------------------------------------- quench solvers vs dense expm


def _ids(case):
    return case.id


@light
@pytest.mark.parametrize("case", sc.quench_cases("light") + sc.random_cases("light", "quench", DRAWS, SEED), ids=_ids)
def test_quench_vs_dense(case):
    failures = quench_checks(case)
    assert not failures, failures


@heavy
@pytest.mark.parametrize("case", sc.quench_dense_cases(), ids=_ids)
def test_quench_vs_dense_heavy(case):
    failures = quench_checks(case)
    assert not failures, failures


PLANNER_VECTORS = 17  # budget in float64 vectors of 2^n: _plan restarts 4 series for the 4 "typical" times


@heavy
@pytest.mark.parametrize("model", ["rydberg", "xyz"])
def test_quench_planner_vs_dense(model):
    """A short memory_bytes forces the planner's restarted series (rydberg_cheb_fast._plan; on GPU with output="state"
    also the output waiting on the host): psi(t) or |psi(t)|^2 still equal dense expm, and stats show the path."""
    case = sc.make_case(model, "chain", 10, "typical", "typical")
    module, J, omega, delta, times = sc.quench_inputs(case)
    reference = module._dense_reference(J[0], omega[0], delta[0], times)
    failures = []
    for output in ("probabilities",) + (("state",) if DEVICE == "cuda" else ()):  # CPU: no host path, state won't fit
        stats: dict = {}
        try:
            out = module.evolve(J, omega, delta, times, device=DEVICE, output=output, stats=stats,
                                memory_bytes=8 * 2 ** case.n * PLANNER_VECTORS).cpu().numpy()[:, 0]
        except Exception as e:
            failures += check("quench_planner_vs_dense", case, float("inf"), 1e-10, output=output,
                              exception=f"{type(e).__name__}: {e}"[:300])
            continue
        ref = reference if output == "state" else np.abs(reference) ** 2
        path = dict(output=output, segments=stats["segments"], output_on_host=stats["output_on_host"],
                    block=stats["block"], budget_vectors=PLANNER_VECTORS, triton=_triton(case.n, DEVICE))
        failures += check("quench_planner_vs_dense", case, np.abs(out - ref).max(), 1e-10, **path)
        failures += check("quench_planner_segmented", case, 0.0 if stats["segments"] > 1 else 1.0, 0.0, **path)
        if output == "state":  # cuda: 4 complex outputs (8 vectors) + the series exceed 17 vectors on the device
            failures += check("quench_planner_output_on_host", case, 0.0 if stats["output_on_host"] else 1.0, 0.0,
                              **path)
    assert not failures, failures


def quench_checks(case):
    """psi(t) of both quench solvers, both spectral bounds, against dense expm; equal <n_i> on symmetric registers."""
    module, J, omega, delta, times = sc.quench_inputs(case)
    reference = module._dense_reference(J[0], omega[0], delta[0], times)
    triton = _triton(case.n, DEVICE)
    failures = switch_path(case, case.n >= 8, triton, engine="quench")  # Triton step from 2^n >= TILE = 256
    for bounds in ("gershgorin", "lanczos"):
        stats: dict = {}
        t0 = time.perf_counter()
        try:
            psi = module.evolve(J, omega, delta, times, device=DEVICE, output="state", bounds=bounds, stats=stats)
        except Exception as e:
            # solver errors (e.g. the norm guard's FloatingPointError) must reach the results file, not only the test log
            failures += check("quench_vs_dense", case, float("inf"), 1e-10, bounds=bounds,
                              exception=f"{type(e).__name__}: {e}"[:300])
            continue
        psi = psi.cpu().numpy()[:, 0]
        failures += check("quench_vs_dense", case, np.abs(psi - reference).max(), 1e-10, bounds=bounds,
                          seconds=time.perf_counter() - t0, matvecs=stats["matvecs"], segments=stats["segments"],
                          half_width=stats["half_width"], bounds_used=stats["bounds_used"], triton=triton)
        if case.shape in sc.SYMMETRIC and case.drive != "local":
            occ = ryd.moments(torch.as_tensor(np.abs(psi) ** 2), case.n)[0]
            failures += check("quench_symmetry", case, (occ - occ[:, :1]).abs().max(), 1e-10, bounds=bounds)
    return failures


# ---------------------------------------------------------------- noisy engines

TRAJ_STATS = dict(trajectories=0, jumps=0, leaks=0, segments=0, matvecs=0, jump_norm_dev=0.0, max_growth=0.0)


@light
@pytest.mark.parametrize("case", sc.noisy_cases("light"), ids=_ids)
def test_noisy_engines(case):
    failures = noisy_engine_checks(case)
    assert not failures, failures


@heavy
@pytest.mark.parametrize("case", sc.noisy_heavy_cases(DEVICE), ids=_ids)
def test_noisy_engines_heavy(case):
    """The light checks across turbo's small-kernel switches: dense jumps for n <= 10 (high_rate only for n <= 5:
    hundreds of jumps x scipy expm + brentq per trajectory; xyz-chain7-piecewise-long-high_rate ran > 1.5 h on the
    cluster), Lindblad for n <= 6; n >= 12 (cuda): fast = turbo and turbo cuda = cpu only."""
    failures = noisy_engine_checks(case, dense_jumps=case.n <= 10 and (case.noise != "high_rate" or case.n <= 5),
                                   lindblad=case.n <= 6)
    if case.n >= 12:
        failures += noisy_cuda_vs_cpu(case, (("turbo", noisy_cheb_turbo),))
    assert not failures, failures


def noisy_engine_checks(case, dense_jumps=True, lindblad=True):
    """reference = dense quantum jumps (same random numbers); fast = turbo trajectory by trajectory; turbo's mean =
    dense Lindblad (z <= 5; 200 trajectories: 400 made the family take ~10 min, 4 of them in one case), and its
    jump_norm_dev <= 1e-13."""
    sd, fr = sc.sequence_data(case), sc.fractions(case)
    model = noisy_cheb._Model(sd, torch.device("cpu"))
    out_times = model.output_times(fr)
    failures, worst, stats = [], 0.0, dict(TRAJ_STATS)
    if dense_jumps:
        try:
            for seed in range(2):
                P, _ = model.trajectory(out_times, np.random.default_rng(seed), stats)
                dense = noisy_cheb._dense_trajectory(model, out_times, np.random.default_rng(seed))
                worst = np.max([worst, np.abs(P.cpu().numpy() - dense).max()])  # np.max: a NaN is not dropped
        except Exception as e:
            # engine errors must reach the results file, not only the test log
            failures += check("noisy_reference_vs_dense_jumps", case, float("inf"), 1e-8,
                              exception=f"{type(e).__name__}: {e}"[:300])
        else:
            failures += check("noisy_reference_vs_dense_jumps", case, worst, 1e-8, jumps=stats["jumps"])

    try:
        a = noisy_cheb_fast.run_sequence_data([sd] * 8, fr, seed=3, device=DEVICE)
        b = noisy_cheb_turbo.run_sequence_data([sd] * 8, fr, seed=3, device=DEVICE)
    except Exception as e:
        failures += check("noisy_fast_vs_turbo", case, float("inf"), 1e-8, exception=f"{type(e).__name__}: {e}"[:300])
    else:
        path = dict(engine="turbo", small_kernel_calls=b.stats["small_kernel_calls"])
        failures += check("noisy_fast_vs_turbo", case, (a.occupations.cpu() - b.occupations.cpu()).abs().max(), 1e-8,
                          jumps=b.stats["jumps"], **path)
        failures += switch_path(case, _small_expected(int(model.good.sum())), path["small_kernel_calls"] > 0, **path)

    if not lindblad:
        return failures
    n_traj = 200
    try:
        t0 = time.perf_counter()
        res = noisy_cheb_turbo.run_sequence_data([sd] * n_traj, fr, seed=1, device=DEVICE)
        seconds = time.perf_counter() - t0
        exact = torch.as_tensor(noisy_cheb._dense_lindblad(model, out_times))
        occ_exact = exact @ ryd.moments(torch.eye(2 ** case.n, dtype=torch.float64), case.n)[0]
        occ = res.occupations.cpu()
        z = ((occ.mean(0) - occ_exact).abs() / (occ.std(0) / n_traj ** 0.5).clamp(min=1e-3)).max()
    except Exception as e:
        return failures + check("noisy_turbo_vs_lindblad", case, float("inf"), 5.0, n_traj=n_traj,
                                exception=f"{type(e).__name__}: {e}"[:300])
    failures += check("noisy_turbo_vs_lindblad", case, z, 5.0, n_traj=n_traj, seconds=seconds, jumps=res.stats["jumps"],
                      engine="turbo", small_kernel_calls=res.stats["small_kernel_calls"])
    # |N(tau) - r| at the located jumps: the probe count's Bessel margin (noisy_cheb._probe_count) under turbo's
    # tight Lanczos bounds (a margin of 16 gave 1.6e-10)
    return failures + check("noisy_turbo_jump_norm", case, res.stats["jump_norm_dev"], 1e-13, jumps=res.stats["jumps"])


@light
def test_noisy_turbo_mixed_widths():
    """One turbo batch whose samples' spectral widths spread 100x (one interval per batch): trajectory by trajectory
    equal to fast, both bounds."""
    case = sc.make_case("rydberg", "chain", 4, "typical", "typical", "dephasing", durations=sc.PULSER_DURATIONS)
    base, fr = sc.sequence_data(case), sc.fractions(case)
    matrix = base.interaction_matrix(0.0)
    sds = [dataclasses.replace(base, omega=base.omega * s, interaction_matrix=(lambda m: lambda t: m)(matrix * s))
           for s in np.geomspace(0.1, 10, 8)]
    failures = []
    try:
        a = noisy_cheb_fast.run_sequence_data(sds, fr, seed=4, device=DEVICE)
    except Exception as e:
        # no fast reference: every bounds check fails
        a, err = None, f"{type(e).__name__}: {e}"[:300]
    for bounds in ("gershgorin", "lanczos"):
        try:
            if a is None:
                raise RuntimeError(f"fast reference failed: {err}")
            b = noisy_cheb_turbo.run_sequence_data(sds, fr, seed=4, device=DEVICE, bounds=bounds)
            failures += check("noisy_turbo_mixed_widths", case,
                              (a.occupations.cpu() - b.occupations.cpu()).abs().max(), 1e-8, bounds=bounds,
                              batches=b.stats["batches"], lanczos_rejected=b.stats["lanczos_rejected"])
        except Exception as e:
            failures += check("noisy_turbo_mixed_widths", case, float("inf"), 1e-8, bounds=bounds,
                              exception=f"{type(e).__name__}: {e}"[:300])
    assert not failures, failures


# ---------------------------------------------------------------- ChebBackend vs emu-sv / emu-mps: cross-checks


def _stack(results, tag):
    return torch.stack([torch.as_tensor(v) for v in getattr(results, tag)]).cpu()


def compare_noiseless(case, tol, reference, dt=10):
    """Occupations, correlations (absolute) and energy (relative to max(1, |E|)) of ChebBackend against emu-sv
    (krylov_tolerance 1e-12) or emu-mps (bond dimension 2^(n/2): exact up to TDVP's step error), both sampling the
    drive every dt ns. A cross-check: recorded, never a failure (pass / fail: test_backend_vs_dense)."""
    name = f"backend_vs_{reference}"
    try:
        error, extras = noiseless_error(case, reference, dt)
    except Exception as e:
        # backend / reference errors must reach the results file, not only the test log
        return check(name, case, float("inf"), tol, role="cross-check", exception=f"{type(e).__name__}: {e}"[:300])
    return check(name, case, error, tol, role="cross-check", **extras)


def compare_mps(case, tol=1e-6):
    """emu-mps cross-check at dt = 10 ns and, if off by more than tol, again at dt = 5 ns (both backends): TDVP's
    error is O(dt^2) (one symmetric 2-site sweep per dt), so step_ratio = error / error_dt5 near 4 or above means
    step error, near 1 an error that does not shrink with dt (a convention bug worth reading)."""
    name = "backend_vs_emu-mps"
    try:
        error, extras = noiseless_error(case, "emu-mps", 10)
        if error > tol:
            error_dt5, _ = noiseless_error(case, "emu-mps", 5)
            extras.update(error_dt5=error_dt5, step_ratio=error / error_dt5)
    except Exception as e:
        return check(name, case, float("inf"), tol, role="cross-check", exception=f"{type(e).__name__}: {e}"[:300])
    return check(name, case, error, tol, role="cross-check", dt=10, **extras)


def noiseless_error(case, reference, dt):
    """(error, extras) of compare_noiseless; raises what the backends raise."""
    seq, extra = sc.pulser_sequence(case)
    kw = dict(initial_state=sc.initial_state(case), gpu=DEVICE == "cuda", log_level=logging.WARN, dt=dt, **extra)
    t0 = time.perf_counter()
    backend = ChebBackend(seq, config=ChebConfig(observables=sc.observables(case), **kw))
    cheb = backend.run()
    t_cheb, t0 = time.perf_counter() - t0, time.perf_counter()
    if reference == "emu-sv":
        ref = SVBackend(seq, config=SVConfig(observables=sc.observables(case), krylov_tolerance=1e-12, **kw)).run()
    else:
        from emu_mps import MPSBackend, MPSConfig
        ref = MPSBackend(seq, config=MPSConfig(observables=sc.observables(case), precision=1e-10,
                                               max_bond_dim=2 ** (case.n // 2), optimize_qubit_ordering=False,
                                               **kw)).run()
    t_ref = time.perf_counter() - t0
    errors = [float((_stack(cheb, t) - _stack(ref, t)).abs().max()) for t in ("occupation", "correlation_matrix")]
    energy = _stack(ref, "energy")
    errors.append(float((_stack(cheb, "energy") - energy).abs().max()) / max(1.0, float(energy.abs().max())))
    error = np.max(errors)  # not builtin max: max(a, nan) == a would hide a NaN from check
    return error, dict(engine=backend.raw.stats["optimization"], seconds=t_cheb, ref_seconds=t_ref)


@light
@pytest.mark.parametrize("case", sc.backend_cases("light") + sc.random_cases("light", "backend", DRAWS, SEED), ids=_ids)
def test_backend_vs_emu_sv(case):
    compare_noiseless(case, 1e-8, "emu-sv")  # cross-check: recorded only


# ---------------------------------------------------------------- heavy (pasqal-dgx)

MPS_DRIVES = ("typical", "shaped")


def _mps_ok(case):
    """emu-mps reference: N >= 10, no Heisenberg option and no StateVector initial state there, two drives (cost)."""
    return case.n >= 10 and case.model != "xyz" and case.initial == "ground" and case.drive in MPS_DRIVES + ("random",)


@heavy
@pytest.mark.parametrize("case", sc.backend_cases("heavy") + sc.random_cases("heavy", "backend", DRAWS, SEED), ids=_ids)
def test_backend_heavy(case):
    """Cross-checks only (recorded, never failing): N <= 16 against emu-sv, N >= 10 also against emu-mps."""
    compare_noiseless(case, 1e-7, "emu-sv")
    if _mps_ok(case):
        compare_mps(case)


def compare_noisy(case, reference, n_traj=2000, n_ref=200):
    """Trajectory mean of <n_i>(t) against emu-sv Lindblad (sampled noise: n_ref samples) or emu-mps (n_ref
    trajectories): |difference| <= 5 s sqrt(1/n_traj + 1/n_ref), s the largest per-trajectory spread (floor 0.05).
    spam_extreme: bitstring frequencies against readout(diag rho) too. Cross-checks: recorded, never a failure (pass /
    fail against the exact Lindblad equation: test_noisy_backend_vs_dense)."""
    if case.noise == "fresnel" and not os.path.exists(sc.FRESNEL_SPECS):
        pytest.skip("FRESNEL_SPECS missing")
    name = f"noisy_backend_vs_{reference}"
    spam = case.noise == "spam_extreme"
    shots = 20
    failures = []
    try:
        seq, extra = sc.pulser_sequence(case)
        noise = sc.noise_model(case)
        kw = dict(gpu=DEVICE == "cuda", log_level=logging.WARN, **extra)
        cheb_obs = sc.observables(case, diagonal_only=True) + ([BitStrings(evaluation_times=[1.0], num_shots=shots)]
                                                               if spam else [])
        t0 = time.perf_counter()
        backend = ChebBackend(seq, config=ChebConfig(observables=cheb_obs, noise_model=noise, n_trajectories=n_traj,
                                                     seed=1, **kw))
        cheb = backend.run()
        seconds = time.perf_counter() - t0
        if reference == "emu-sv":
            n_ref = n_ref if case.noise in sc.STOCHASTIC else float("inf")  # pure Lindblad: exact
            ref_obs = sc.observables(case, diagonal_only=True) + ([StateResult(evaluation_times=[1.0])] if spam else [])
            ref = SVBackend(seq, config=SVConfig(observables=ref_obs, noise_model=noise, solver=Solver.LINDBLAD,
                                                 n_trajectories=1 if n_ref == float("inf") else n_ref, **kw)).run()
        else:
            from emu_mps import MPSBackend, MPSConfig
            ref = MPSBackend(seq, config=MPSConfig(observables=sc.observables(case, diagonal_only=True),
                                                   noise_model=noise, n_trajectories=n_ref, precision=1e-10,
                                                   optimize_qubit_ordering=False, **kw)).run()
        spread = max(float(backend.raw.occupations.cpu().std(0).max()), 0.05)
        bound = 5 * spread * (1 / n_traj + 1 / n_ref) ** 0.5
        error = (_stack(cheb, "occupation") - _stack(ref, "occupation")).abs().max()
        extras = dict(n_traj=n_traj, n_ref=n_ref, seconds=seconds, engine=backend.raw.stats["optimization"])
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"[:300]
        failures = check(name, case, float("inf"), 0.0, role="cross-check", exception=msg)
        if spam:
            failures += check("noisy_backend_bitstrings", case, float("inf"), 0.0, role="cross-check", exception=msg)
        return failures
    failures = check(name, case, error, bound, role="cross-check", **extras)
    if spam:
        failures += check_bitstrings("noisy_backend_bitstrings", case, cheb, lambda: ref.state[-1].data.diagonal().real,
                                     n_traj, shots, role="cross-check")
    return failures


def check_bitstrings(name, case, cheb, diagonal, n_traj, shots, **extra):
    """ChebBackend's final bitstring frequencies (n_traj x shots shots) against readout(diag rho(T)) with spam_extreme's
    rates: |difference| <= 5 x 0.5 / sqrt(n_traj) (trajectories) + 5 x 0.5 / sqrt(n_traj shots) (shots).
    diagonal: a callable returning diag rho(T) (2^n,), called inside the try (a failing reference is a failed row)."""
    tol = 5 * 0.5 / n_traj ** 0.5 + 5 * 0.5 / (n_traj * shots) ** 0.5
    rates = sc.NOISE["spam_extreme"][1]
    try:
        exact = noisy_cheb.readout(diagonal().double().cpu(), rates["p_false_pos"], rates["p_false_neg"])
        counts = cheb.final_bitstrings
        freq = torch.tensor([counts.get(format(x, f"0{case.n}b"), 0) for x in range(2 ** case.n)],
                            dtype=torch.float64) / (n_traj * shots)
        error = (freq - exact).abs().max()
    except Exception as e:
        return check(name, case, float("inf"), tol, exception=f"{type(e).__name__}: {e}"[:300], **extra)
    return check(name, case, error, tol, n_traj=n_traj, shots=shots, **extra)


@heavy
@pytest.mark.parametrize("case", sc.noisy_backend_cases(), ids=_ids)
def test_noisy_backend_vs_emu_sv(case):
    compare_noisy(case, "emu-sv")  # cross-check: recorded only


@heavy
@pytest.mark.parametrize("noise", ["dephasing", "relaxation"])
def test_noisy_backend_vs_emu_mps(noise):
    case = sc.make_case("rydberg", "chain", 10, "typical", "typical", noise, durations=sc.PULSER_DURATIONS)
    compare_noisy(case, "emu-mps")  # cross-check: recorded only


# ---------------------------------------------------------------- ChebBackend vs exact dense references (pass / fail)

LINDBLAD_SUB = 80  # RK4 substeps per 10 ns of dense_reference.lindblad_dynamics and lindblad_diagonal: against expm of
# the Liouvillian the default 10 left errors up to 1.5e-2 on <n_i>, 80 at worst 6.2e-6 (the error falls as n_sub^-4)


@contextlib.contextmanager
def _dense_on(device):
    """dense_reference's matrices on `device`: its Pauli matrices are module constants (moved here and restored), its
    torch.zeros / torch.eye follow the default device."""
    saved = {k: getattr(dr, k) for k in ("X", "Y", "Z", "N1", "P0")}
    try:
        for k, v in saved.items():
            setattr(dr, k, v.to(device))
        with torch.device(device):
            yield
    finally:
        for k, v in saved.items():
            setattr(dr, k, v)


def dense_interaction(case, seq):
    """dense_reference's H_int built here from the register as pulser defines its Hamiltonian, not from PulserData's
    matrix: distances r rounded to COORD_PRECISION = 6 decimals (pulser's _distances; exact distances move <n_i> by
    1e-8 .. 1e-6 wherever r is irrational); rydberg C6 / r^6 n_i n_j; xy pulser's XY mode C3 (1 - 3 cos^2 theta) /
    r^3 (XX + YY) / 2 + C6 / r^6 |uu><uu|, theta the angle to the sequence's magnetic field (cos = 0 in a 2D register,
    which lies across the default field along z); xyz the stack XYZ x the same dipolar C3 term (ChebConfig
    heisenberg=(Jx, Jy, Jz) scales the sequence's own XY matrix)."""
    pos = np.array([np.asarray(q.as_array(), float) for q in seq.register.qubits.values()])
    pos = np.pad(pos, ((0, 0), (0, 3 - pos.shape[1])))
    diff = pos[:, None] - pos[None]
    exact = np.linalg.norm(diff, axis=-1) + np.eye(case.n)  # 1 on the diagonal: no 0 / 0 (zeroed below)
    r, off = np.round(exact, 6), 1 - np.eye(case.n)
    C6 = sc.C6 / r ** 6 * off
    if case.model == "rydberg":
        H = dr.pair_sum(C6, dr.N1, dr.N1, case.n)
    else:
        cos = diff @ (seq.magnetic_field / np.linalg.norm(seq.magnetic_field)) / exact
        C3 = sc.C3 * (1 - 3 * cos ** 2) / r ** 3 * off
        H = dr.xy_int(C3, C6) if case.model == "xy" else dr.heisenberg_int(np.stack([w * C3 for w in sc.XYZ]))
    return H + torch.zeros(2 ** case.n, 2 ** case.n, dtype=dr.dtype)  # one atom: the pair sums are the integer 0


def _bits_matrix(n):
    """x (2^n, n) float64 on the cpu, x[k, i] = bit of atom i in basis index k (atom 0 = most significant bit, 1 =
    excited): <n_i> = P x and <n_i n_j> = sum_k P_k x_ki x_kj, diagonal <n_i> (pulser's CorrelationMatrix). Built here,
    not with rydberg_cheb_fast.moments, which makes ChebBackend's own occupations and correlations."""
    k, i = torch.arange(2 ** n, device="cpu"), torch.arange(n, device="cpu")
    return ((k[:, None] >> (n - 1 - i)) & 1).double()


def dense_values(case, seq, sd, bits, rows, device):
    """(<n_i> (T, n), <n_i n_j> (T, n, n), energy (T,), scale) at the dt-grid rows, every tensor on the cpu whatever
    `device` the dense matrices run on: dense_reference.state_dynamics (piecewise exact matrix_exp per dt step of the
    sample sd, H_int = dense_interaction(case, seq), from basis state `bits`) extended to correlations and to
    the energy <H> of the step ending at each row (the first step at t = 0, as emu-sv / ChebBackend); scale = max(1,
    max ||H||_inf at the rows), the size of <H>'s round-off (|dE| ~ ||H|| |dpsi|: 1.1e-9 at E ~ 0, ||H|| ~ 7e4 in
    close_dense3-big_omega). One matrix_exp per run of equal (H, dt): a constant drive at n = 13 is one 8192 x 8192
    exponential, not one per 10 ns. Each exponential is of H + 1 / dt (a global phase, undone exactly):
    torch.linalg.matrix_exp (2.x, complex128) loses up to 1e-10 per call at norms ~0.01 .. 0.05, i.e. state_dynamics'
    own steps, 1.5e-9 after 300 steps of one atom; near norm 1 it is within 1e-14.
    Inside _dense_on(device) the default device is `device`: only .cpu() copies and Python floats leave it, and the
    returned tensors are built after it with device="cpu" (test_dense_values_on_cpu)."""
    P, E, scale, last, U = {}, {}, 1.0, None, None
    with _dense_on(device):
        H_int = dense_interaction(case, seq)
        psi = torch.zeros(H_int.shape[0], dtype=dr.dtype, device=H_int.device)
        psi[int(bits, 2)] = 1
        eye = torch.eye(len(psi), dtype=dr.dtype, device=psi.device)

        def record(r, H):
            nonlocal scale
            P[r], E[r] = (psi.abs() ** 2).cpu(), float(torch.vdot(psi, H @ psi).real)
            scale = max(scale, float(H.abs().sum(1).max()))

        for k, (H, t0, t1) in enumerate(zip(dr._hamiltonians(sd, H_int), sd.target_times, sd.target_times[1:])):
            if k == 0 and 0 in rows:
                record(0, H)
            if last is None or t1 - t0 != last[1] or not torch.equal(H, last[0]):
                dt = (t1 - t0) / 1000  # ns -> us
                last, U = (H, t1 - t0), torch.linalg.matrix_exp(-1j * dt * H - 1j * eye) * np.exp(1j)
            psi = U @ psi
            if k + 1 in rows:
                record(k + 1, H)
    P, x = torch.stack([P[r] for r in rows]), _bits_matrix(len(bits))  # both on the cpu
    return (P @ x, torch.einsum("tk,ki,kj->tij", P, x, x),
            torch.tensor([E[r] for r in rows], dtype=torch.float64, device="cpu"), scale)


def lindblad_diagonal(sd, H_int, bits, n_sub=LINDBLAD_SUB):
    """diag rho(T) (2^n,) of the Lindblad equation drho/dt = -i (H_eff rho - rho H_eff^dag) + sum_k L_k rho L_k^dag,
    H_eff = H - i/2 sum_k L_k^dag L_k, by RK4 (n_sub substeps per dt step) from the basis state `bits`: H from
    dense_reference._hamiltonians (H_int = dense_interaction), L_k the sample's sd.lindblad_ops on every atom (emu
    basis). dense_reference.lindblad_dynamics' scheme, kept here because it returns <n_i> only; independent of
    emu_cheb's noisy_cheb model."""
    n = len(bits)
    Ls = [dr.op(L.cpu().to(dr.dtype), j, n) for L in sd.lindblad_ops for j in range(n)]
    G = 0.5 * sum((L.mH @ L for L in Ls), torch.zeros(2 ** n, 2 ** n, dtype=dr.dtype))
    rho = torch.zeros(2 ** n, 2 ** n, dtype=dr.dtype)
    rho[int(bits, 2), int(bits, 2)] = 1
    for H, t0, t1 in zip(dr._hamiltonians(sd, H_int), sd.target_times, sd.target_times[1:]):
        H_eff, h = H - 1j * G, (t1 - t0) / 1000 / n_sub

        def f(r):
            return -1j * (H_eff @ r - r @ H_eff.mH) + sum((L @ r @ L.mH for L in Ls), torch.zeros_like(r))

        for _ in range(n_sub):
            k1 = f(rho)
            k2 = f(rho + h / 2 * k1)
            k3 = f(rho + h / 2 * k2)
            rho = rho + h / 6 * (k1 + 2 * k2 + 2 * k3 + f(rho + h * k3))
    return rho.diagonal().real


def _sample(seq, config):
    """(sd, bits): the first PulserData sample of (seq, config), the one the dense references run on (without
    stochastic noise every sample is this one), and the initial basis state ("1" = excited, atom 0 first): the index of
    the StateVector's largest amplitude (sc.initial_state: basis states only), all 0 for the default ground state."""
    sd = next(iter(PulserData(sequence=seq, config=config, dt=config.dt).get_sequences()))
    n, state = len(sd.qubit_ids), config.initial_state
    return sd, "0" * n if state is None else format(int(state.data.abs().argmax()), f"0{n}b")


def _rows(sd, results, tag="occupation"):
    """dt-grid rows of the times `results` stored `tag` at (fractions of the duration, on the grid: sc.observables)."""
    fraction = np.asarray(sd.target_times, float) / sd.target_times[-1]
    return [int(np.argmin(np.abs(fraction - f))) for f in results.get_result_times(tag)]


def compare_dense(case, tol=1e-9):
    """<n_i>, <n_i n_j> (absolute) and energy of ChebBackend (noiseless: quench solvers or turbo) against dense_values
    on the same PulserData sample; on cuda the dense matrices run on the GPU. The energy error is divided by
    dense_values' scale = max(1, ||H||_inf) deliberately, not by max(1, |E|): <H>'s round-off is ||H|| |dpsi| even
    where E crosses 0. Rows record the engine and its size-switch path (quench: Triton; turbo: small_kernel_calls),
    checked on cuda by switch_path."""
    try:
        seq, extra = sc.pulser_sequence(case)
        config = ChebConfig(observables=sc.observables(case), initial_state=sc.initial_state(case),
                            gpu=DEVICE == "cuda", log_level=logging.WARN, **extra)
        t0 = time.perf_counter()
        backend = ChebBackend(seq, config=config)
        cheb = backend.run()
        t_cheb, t0 = time.perf_counter() - t0, time.perf_counter()
        sd, bits = _sample(seq, config)
        occ, corr, energy, scale = dense_values(case, seq, sd, bits, _rows(sd, cheb), DEVICE)
        errors = [float((_stack(cheb, "occupation") - occ).abs().max()),
                  float((_stack(cheb, "correlation_matrix") - corr).abs().max()),
                  float((_stack(cheb, "energy") - energy).abs().max()) / scale]
        error = np.max(errors)  # np.max: a NaN fails
        stats = backend.raw.stats
        path = dict(engine=stats["optimization"], small_kernel_calls=stats.get("small_kernel_calls"),
                    triton=_triton(case.n, DEVICE) if stats["optimization"] == "quench" else None)
        extras = dict(seconds=t_cheb, ref_seconds=time.perf_counter() - t0, **path)
    except Exception as e:
        return check("backend_vs_dense", case, float("inf"), tol, exception=f"{type(e).__name__}: {e}"[:300])
    if path["engine"] == "quench":
        expected, taken = case.n >= 8, path["triton"]
    else:
        expected, taken = _small_expected(case.n), path["small_kernel_calls"] > 0
    return check("backend_vs_dense", case, error, tol, **extras) + switch_path(case, expected, taken, **path)


@light
@pytest.mark.parametrize("case", sc.backend_cases("light") + sc.random_cases("light", "backend", DRAWS, SEED), ids=_ids)
def test_backend_vs_dense_light(case):
    failures = compare_dense(case)
    assert not failures, failures


@heavy
@pytest.mark.parametrize("case", sc.dense_backend_cases(DEVICE), ids=_ids)
def test_backend_vs_dense(case):
    failures = compare_dense(case)
    assert not failures, failures


def compare_noisy_dense(case, n_traj):
    """Trajectory mean of <n_i>(t) of the noisy ChebBackend (turbo) against dense_reference.lindblad_dynamics (RK4 on
    rho, the sample's Lindblad operators): z <= 5 as in test_noisy_engines (standard error floored at 1e-3).
    spam_extreme: bitstring frequencies against readout(diag rho(T)) too (check_bitstrings), rho(T) from
    lindblad_diagonal (from the case's initial state)."""
    spam, shots = case.noise == "spam_extreme", 20
    try:
        seq, extra = sc.pulser_sequence(case)
        config = ChebConfig(observables=sc.observables(case, diagonal_only=True)
                            + ([BitStrings(evaluation_times=[1.0], num_shots=shots)] if spam else []),
                            initial_state=sc.initial_state(case), noise_model=sc.noise_model(case),
                            n_trajectories=n_traj, seed=1, gpu=DEVICE == "cuda", log_level=logging.WARN, **extra)
        t0 = time.perf_counter()
        backend = ChebBackend(seq, config=config)
        cheb = backend.run()
        t_cheb, t0 = time.perf_counter() - t0, time.perf_counter()
        sd, bits = _sample(seq, config)
        exact = dr.lindblad_dynamics(sd, dense_interaction(case, seq), bits, n_sub=LINDBLAD_SUB)[_rows(sd, cheb)]
        occ = backend.raw.occupations.cpu()
        z = ((occ.mean(0) - exact).abs() / (occ.std(0) / n_traj ** 0.5).clamp(min=1e-3)).max()
        extras = dict(n_traj=n_traj, n_sub=LINDBLAD_SUB, engine=backend.raw.stats["optimization"], seconds=t_cheb,
                      ref_seconds=time.perf_counter() - t0,
                      small_kernel_calls=backend.raw.stats.get("small_kernel_calls"))
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"[:300]
        failures = check("noisy_backend_vs_lindblad", case, float("inf"), 5.0, n_traj=n_traj, exception=msg)
        return failures + (check("noisy_backend_bitstrings_vs_dense", case, float("inf"), 0.0, exception=msg)
                           if spam else [])
    failures = check("noisy_backend_vs_lindblad", case, z, 5.0, **extras)
    if spam:
        failures += check_bitstrings("noisy_backend_bitstrings_vs_dense", case, cheb,
                                     lambda: lindblad_diagonal(sd, dense_interaction(case, seq), bits), n_traj, shots)
    return failures


@light
@pytest.mark.parametrize("case", sc.noisy_dense_cases("light"), ids=_ids)
def test_noisy_backend_vs_dense_light(case):
    failures = compare_noisy_dense(case, n_traj=500)
    assert not failures, failures


@heavy
@pytest.mark.parametrize("case", sc.noisy_dense_cases("heavy"), ids=_ids)
def test_noisy_backend_vs_dense(case):
    failures = compare_noisy_dense(case, n_traj=2000)
    assert not failures, failures


cuda_only = pytest.mark.skipif(DEVICE != "cuda", reason="needs EMU_CHEB_DEVICE=cuda")


@heavy
@cuda_only
@pytest.mark.parametrize("case", sc.quench_cases("heavy"), ids=_ids)
def test_quench_cuda_vs_cpu(case):
    """Triton kernels and the GPU planner against the CPU (torch) path: same amplitudes."""
    module, J, omega, delta, times = sc.quench_inputs(case)
    failures = []
    for bounds in ("gershgorin", "lanczos"):
        try:
            t0 = time.perf_counter()
            a = module.evolve(J, omega, delta, times, device="cpu", output="state", bounds=bounds)
            t_cpu, t0 = time.perf_counter() - t0, time.perf_counter()
            stats: dict = {}
            b = module.evolve(J, omega, delta, times, device="cuda", output="state", bounds=bounds, stats=stats).cpu()
            error, seconds = (a - b).abs().max(), time.perf_counter() - t0
            extras = dict(bounds=bounds, cpu_seconds=t_cpu, seconds=seconds, matvecs=stats["matvecs"],
                          half_width=stats["half_width"], triton=_triton(case.n, "cuda"))
        except Exception as e:
            failures += check("quench_cuda_vs_cpu", case, float("inf"), 1e-10, bounds=bounds,
                              exception=f"{type(e).__name__}: {e}"[:300])
            continue
        failures += check("quench_cuda_vs_cpu", case, error, 1e-10, **extras)
    assert not failures, failures


@heavy
@cuda_only
@pytest.mark.parametrize("case", sc.noisy_cases("heavy"), ids=_ids)
def test_noisy_cuda_vs_cpu(case):
    failures = noisy_cuda_vs_cpu(case, (("fast", noisy_cheb_fast), ("turbo", noisy_cheb_turbo)))
    assert not failures, failures


def noisy_cuda_vs_cpu(case, engines):
    """Same trajectories (seed) on cuda as on cpu, per engine (name, module)."""
    sd, fr = sc.sequence_data(case), sc.fractions(case)
    failures = []
    for name, engine in engines:
        try:
            a = engine.run_sequence_data([sd] * 16, fr, seed=2, device="cpu")
            b = engine.run_sequence_data([sd] * 16, fr, seed=2, device="cuda")
            error = (a.occupations.cpu() - b.occupations.cpu()).abs().max()
        except Exception as e:
            failures += check(f"noisy_{name}_cuda_vs_cpu", case, float("inf"), 1e-8,
                              exception=f"{type(e).__name__}: {e}"[:300])
            continue
        failures += check(f"noisy_{name}_cuda_vs_cpu", case, error, 1e-8)
    return failures


# ---------------------------------------------------------------- large registers (beyond dense): knobs, invariants
# No exact reference above the dense range, so every hyperparameter tuned at small n is moved once against its default
# (monkeypatched for one run) and the answer must not change. Module constants are read at call time where they act:
# rydberg_cheb_fast.BESSEL_TOL (also by heisenberg_cheb_fast, through ryd._series) and ryd.USE_TRITON (every engine);
# noisy_cheb.SERIES_GROWTH and noisy_cheb._probe_count (PROBES_AIRY) by fast and turbo as ref.*. TILE is imported by
# value into heisenberg_cheb_fast and fid_cheb and is not moved. A knob counts only if the run shows it reached the code
# (row large_knob_reached: matvecs, segments, Triton launches, probe counts, turbo's batch class, the state dtype);
# a knob that changes nothing is a test bug, not a pass.

LARGE_OUTPUT = "state" if DEVICE == "cuda" else "probabilities"  # memory knob: cpu has no host output (planner test)
LARGE_TRAJ, SYMMETRY_TRAJ, COST_TRAJ = 8, 64, 64


def _exception(e):
    return f"{type(e).__name__}: {e}"[:300]


class _Launches:
    """Stand-in for a Triton kernel: each kernel[grid](...) is launched, then counted once it returned (the quench steps
    swallow a Triton failure and fall back to torch, so a launch that raised must not count)."""

    def __init__(self, kernel):
        self.kernel, self.count = kernel, 0

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def counted(*args, **kwargs):
            out = launch(*args, **kwargs)
            self.count += 1
            return out
        return counted


def test_launch_counter():
    class Kernel:
        def __init__(self, fail):
            self.fail = fail

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                if self.fail:
                    raise RuntimeError("compile failed")
                return "ok"
            return launch

    bad, good = _Launches(Kernel(True)), _Launches(Kernel(False))
    with pytest.raises(RuntimeError):
        bad[(1,)](1, x=2)
    assert bad.count == 0
    assert good[(1,)](1, x=2) == "ok" and good.count == 1


def _spy(mp, owner, name):
    """owner.name (function or method) wrapped for this monkeypatch context; returns the list of its return values."""
    calls, original = [], getattr(owner, name)

    def wrapper(*args, **kwargs):
        calls.append(original(*args, **kwargs))
        return calls[-1]

    mp.setattr(owner, name, wrapper)
    return calls


def _proof(default, moved, keys):
    return {f"{side}_{k}": info.get(k) for side, info in (("default", default), ("moved", moved)) for k in keys}


def _count_launches(mp, module):
    """_Launches wrapped around module._step_kernel for this monkeypatch context (absent without Triton: stays 0)."""
    launches = _Launches(getattr(module, "_step_kernel", None))
    if launches.kernel is not None:
        mp.setattr(module, "_step_kernel", launches)
    return launches


def _large_quench(case, knob=None, **kwargs):
    """(psi (T, 2^n) on the cpu, or P with output="probabilities", stats + seconds + Triton step launches) of one quench
    solver run with the backend's bounds (lanczos) unless kwargs say otherwise; knob = (module, name, value)
    monkeypatched for this run only."""
    module, J, omega, delta, times = sc.quench_inputs(case)
    stats: dict = {}
    with pytest.MonkeyPatch.context() as mp:
        if knob:
            mp.setattr(*knob)
        launches = _count_launches(mp, module)
        t0 = time.perf_counter()
        out = module.evolve(J, omega, delta, times, device=DEVICE, stats=stats,
                            **{"bounds": "lanczos", "output": "state", **kwargs}).cpu().numpy()[:, 0]
    return out, dict(stats, seconds=time.perf_counter() - t0, launches=launches.count)


@heavy
@pytest.mark.parametrize("case", sc.large_quench_cases(DEVICE), ids=_ids)
def test_large_quench(case):
    failures = large_quench_checks(case)
    assert not failures, failures


def large_quench_checks(case):
    """Each knob of the quench solvers against the defaults (amplitudes, 1e-10), then invariants of the default run:
    norm_dev <= norm_tol(K), equal <n_i> on every symmetry orbit of the register (1e-10), and turbo with zero-rate noise
    (the noisy engines' code path: per-row H~, its own step; independent except the Bessel coefficients, ryd._bessel
    shared) against the quench solver (1e-9)."""
    T = len(case.times)
    # memory_bytes in vectors of 2^n: 2 T + 9 leaves the amplitudes waiting on the host (cuda), T + 13 one series per
    # few times with probabilities (cpu, no host output): both below one series' need (_plan, checked by the proof)
    small = 8 * 2 ** case.n * (2 * T + 9 if LARGE_OUTPUT == "state" else T + 13)
    knobs = {  # name: (run kwargs, reached(default stats, moved stats))
        "BESSEL_TOL 1e-16 -> 1e-18": (dict(knob=(ryd, "BESSEL_TOL", 1e-18)),
                                      lambda d, m: m["matvecs"] > d["matvecs"]),
        # proof by the Lanczos run itself, not by a wider interval: Lanczos may be clipped to Gershgorin's (same
        # half-width, e.g. rydberg-random3d14), where the knob rightly changes nothing
        "bounds lanczos -> gershgorin": (dict(bounds="gershgorin"), lambda d, m: d["bounds_used"] == "lanczos"
                                         and d["lanczos_matvecs"] > 0 and m["bounds_used"] == "gershgorin"
                                         and m["lanczos_matvecs"] == 0),
        "memory_bytes default -> small": (dict(memory_bytes=small, output=LARGE_OUTPUT),
                                          lambda d, m: d["segments"] == 1 and not d["output_on_host"] and m["segments"] > 1
                                          and (m["output_on_host"] or DEVICE != "cuda")),
    }
    if DEVICE == "cuda":  # the torch step on cpu either way
        # completed Triton launches: one per step, Lanczos steps included (they run through the same step)
        knobs["USE_TRITON True -> False"] = (dict(knob=(ryd, "USE_TRITON", False)),
                                             lambda d, m: d["launches"] == d["matvecs"] + d["lanczos_matvecs"] > 0
                                             and m["launches"] == 0)
    try:
        psi, d = _large_quench(case)
    except Exception as e:
        return check("large_quench_default", case, float("inf"), 0.0, exception=_exception(e))
    failures = []
    for name, (kwargs, reached) in knobs.items():
        try:
            out, m = _large_quench(case, **kwargs)
            error = np.abs(out - (psi if np.iscomplexobj(out) else np.abs(psi) ** 2)).max()
            proof = _proof(d, m, ("matvecs", "segments", "half_width", "bounds_used", "output_on_host", "launches"))
            ok = bool(reached(d, m))
        except Exception as e:
            failures += check("large_knob", case, float("inf"), 1e-10, knob=name, engine="quench",
                              exception=_exception(e))
            continue
        failures += check("large_knob", case, error, 1e-10, knob=name, engine="quench", seconds=m["seconds"],
                          default_seconds=d["seconds"], **proof)
        failures += check("large_knob_reached", case, 0.0 if ok else 1.0, 0.0, knob=name, engine="quench", **proof)

    # independent of the solver's own check: sum_x |psi|^2 - 1 from the returned amplitudes against norm_tol(K); one
    # series by default, K = matvecs + 1 terms (several segments: K per segment is not in stats, row skipped)
    if d["segments"] == 1:
        failures += check("large_quench_norm", case, np.abs((np.abs(psi) ** 2).sum(-1) - 1).max(),
                          ryd.norm_tol(d["matvecs"] + 1), matvecs=d["matvecs"], solver_norm_dev=d["norm_dev"])
    occ = ryd.moments(torch.as_tensor(np.abs(psi) ** 2), case.n)[0]  # (T, n)
    orbits = [o for o in sc.symmetry_orbits(case.positions) if len(o) > 1]
    if orbits:
        error = np.max([float((occ[:, o] - occ[:, o[:1]]).abs().max()) for o in orbits])  # np.max: NaN fails
        failures += check("large_quench_symmetry", case, error, 1e-10, orbits=len(orbits))
    try:
        sd = sc.sequence_data(dataclasses.replace(case, noise="zero_rate"))
        t0 = time.perf_counter()
        res = noisy_cheb_turbo.run_sequence_data([sd], sc.fractions(case), seed=0, device=DEVICE)
        error = (res.occupations[0].cpu() - occ).abs().max()
    except Exception as e:
        return failures + check("large_quench_vs_turbo", case, float("inf"), 1e-9, exception=_exception(e))
    return failures + check("large_quench_vs_turbo", case, error, 1e-9, seconds=time.perf_counter() - t0,
                            jumps=res.stats["jumps"], small_kernel_calls=res.stats["small_kernel_calls"])


def _large_noisy(engine, case, knob=None, n_traj=LARGE_TRAJ, seed=3, **kwargs):
    """(results, info) of one run of `engine` (noisy_cheb_fast or noisy_cheb_turbo), knob = (owner, name, value)
    monkeypatched for this run only. info: jumps, seconds and what shows a knob reached the code: segments, the probe
    counts noisy_cheb._probe_count returned, vectorized turbo segments (_TurboBatchV._segment calls), the state dtypes
    on_state saw, Lanczos matvecs, small-kernel calls."""
    sd, fr = sc.sequence_data(case), sc.fractions(case)
    dtypes = set()
    with pytest.MonkeyPatch.context() as mp:
        if knob:
            mp.setattr(*knob)
        probes = _spy(mp, noisy_cheb, "_probe_count")
        vectorized = _spy(mp, noisy_cheb_turbo._TurboBatchV, "_segment")
        t0 = time.perf_counter()
        res = engine.run_sequence_data([sd] * n_traj, fr, seed=seed, device=DEVICE,
                                       initial_state=sc.raw_initial_state(case),
                                       on_state=lambda j, ids, psi, active: dtypes.add(str(psi.dtype)), **kwargs)
        seconds = time.perf_counter() - t0
    st = res.stats
    return res, dict(seconds=seconds, jumps=st["jumps"], segments=st["segments"], matvecs=st["matvecs"],
                     probe_calls=len(probes), probes=int(np.sum(probes)), vectorized_segments=len(vectorized),
                     dtypes=sorted(dtypes), lanczos_matvecs=st.get("lanczos_matvecs"),
                     small_kernel_calls=st.get("small_kernel_calls"), jump_norm_dev=st["jump_norm_dev"])


@heavy
@pytest.mark.parametrize("case", sc.large_noisy_cases(DEVICE), ids=_ids)
def test_large_noisy(case):
    failures = large_noisy_checks(case)
    assert not failures, failures


def large_noisy_checks(case):
    """Each knob of the noisy engines against the engine's default run, same seeds: trajectory by trajectory 1e-8
    (single precision: the trajectory mean, 1e-5, the measured max recorded); jumps of both runs recorded. Invariants
    of the default runs: fast = turbo trajectory by trajectory (1e-8), turbo jump_norm_dev <= 1e-13, and on ring and
    square registers under the constant drive equal <n_i> on every symmetry orbit (z <= 5, SYMMETRY_TRAJ
    trajectories, standard error floored at 1e-3 as in test_noisy_engines)."""
    engines = {"fast": noisy_cheb_fast, "turbo": noisy_cheb_turbo}
    try:
        default = {name: _large_noisy(engine, case) for name, engine in engines.items()}
    except Exception as e:
        return check("large_noisy_default", case, float("inf"), 0.0, exception=_exception(e))
    (a, ia), (b, ib) = default["fast"], default["turbo"]
    failures = check("large_noisy_fast_vs_turbo", case, (a.occupations.cpu() - b.occupations.cpu()).abs().max(), 1e-8,
                     jumps=ib["jumps"], fast_jumps=ia["jumps"], seconds=ib["seconds"], fast_seconds=ia["seconds"])
    failures += check("large_noisy_jump_norm", case, ib["jump_norm_dev"], 1e-13, engine="turbo", jumps=ib["jumps"])

    knobs = [("PROBES_AIRY 5 -> 10", e, dict(knob=(noisy_cheb, "PROBES_AIRY", 10)), 1e-8,
              lambda d, m: m["probes"] > d["probes"] > 0) for e in engines]
    # rho > 1 and 3 us between outputs: the cap (35-210 ns at n = 14-20) cuts every interval. Not dephasing (Pauli
    # noise: rho = 1, no cap) nor high_rate (outputs 20-30 ns apart, about the cap: segments unchanged at n = 4)
    if case.noise in ("relaxation", "eff_noise"):
        knobs += [("SERIES_GROWTH 1e4 -> 1e2", e, dict(knob=(noisy_cheb, "SERIES_GROWTH", 1e2)), 1e-8,
                   lambda d, m: m["segments"] > d["segments"]) for e in engines]
    # small_kernel: only 2^n <= SMALL_DIM (n <= 12) on cuda, so at these sizes the knob is vectorized (batched jumps)
    knobs += [("small_kernel, vectorized on -> off", "turbo", dict(small_kernel=False, vectorized=False), 1e-8,
               lambda d, m: d["vectorized_segments"] > 0 and m["vectorized_segments"] == 0),
              ("bounds lanczos -> gershgorin", "turbo", dict(bounds="gershgorin"), 1e-8,
               lambda d, m: d["lanczos_matvecs"] > 0 and m["lanczos_matvecs"] == 0),
              ("single False -> True", "turbo", dict(single=True), 1e-5,
               lambda d, m: d["dtypes"] == ["torch.complex128"] and m["dtypes"] == ["torch.complex64"])]
    keys = ("jumps", "segments", "matvecs", "probes", "vectorized_segments", "lanczos_matvecs", "small_kernel_calls",
            "dtypes")
    for knob, name, kwargs, tol, reached in knobs:
        res0, d = default[name]
        try:
            res, m = _large_noisy(engines[name], case, **kwargs)
            x, y = res.occupations.cpu().double(), res0.occupations.cpu()
            error = ((x.mean(0) - y.mean(0)) if kwargs.get("single") else (x - y)).abs().max()
            proof = _proof(d, m, keys)
            ok = bool(reached(d, m))
        except Exception as e:
            failures += check("large_knob", case, float("inf"), tol, knob=knob, engine=name, exception=_exception(e))
            continue
        failures += check("large_knob", case, error, tol, knob=knob, engine=name, seconds=m["seconds"],
                          default_seconds=d["seconds"], **proof)
        failures += check("large_knob_reached", case, 0.0 if ok else 1.0, 0.0, knob=knob, engine=name, **proof)

    orbits = [o for o in sc.symmetry_orbits(case.positions) if len(o) > 1]
    if case.shape not in ("ring", "square") or case.drive == "piecewise" or case.initial != "ground" or not orbits:
        return failures  # piecewise: per-atom drive; Neel: not symmetric
    try:
        res, info = _large_noisy(noisy_cheb_turbo, case, n_traj=SYMMETRY_TRAJ, seed=1)
        occ, z = res.occupations.cpu(), []
        for o in orbits:
            dev = occ[:, :, o] - occ[:, :, o].mean(2, keepdim=True)  # (trajectories, T, |orbit|): paired differences
            z.append(float((dev.mean(0).abs() / (dev.std(0) / SYMMETRY_TRAJ ** 0.5).clamp(min=1e-3)).max()))
        error = np.max(z)  # np.max: NaN fails
    except Exception as e:
        return failures + check("large_noisy_symmetry", case, float("inf"), 5.0, n_traj=SYMMETRY_TRAJ,
                                exception=_exception(e))
    return failures + check("large_noisy_symmetry", case, error, 5.0, n_traj=SYMMETRY_TRAJ, orbits=len(orbits),
                            jumps=info["jumps"], seconds=info["seconds"])


# ---------------------------------------------------------------- cost curve (informational)


@heavy
@cuda_only
@pytest.mark.parametrize("case", sc.cost_cases(), ids=_ids)
def test_cost_curve(case):
    cost_curve(case)  # role="cost": recorded, never a failure


def cost_curve(case):
    """One timed run after an untimed warm-up (Triton compiles per n): noiseless, rydberg_cheb_fast.evolve
    (probabilities, the backend's lanczos bounds); noisy, turbo with COST_TRAJ trajectories. One row "cost_curve",
    error 0, tol 1, role="cost", with seconds, matvecs, segments, matvecs per second, seconds per trajectory and the
    size switches taken (triton, small_kernel_calls): a jump between neighbouring n in seconds per matvec or in segments
    marks a threshold to look at (notebook)."""
    noisy = case.noise != "none"
    engine = "turbo" if noisy else "quench"
    try:
        if noisy:
            sd, fr = sc.sequence_data(case), sc.fractions(case)
            noisy_cheb_turbo.run_sequence_data([sd], fr, seed=0, device=DEVICE)
            t0 = time.perf_counter()
            stats = noisy_cheb_turbo.run_sequence_data([sd] * COST_TRAJ, fr, seed=0, device=DEVICE).stats
        else:
            module, J, omega, delta, times = sc.quench_inputs(case)
            module.evolve(J, omega, delta, times, device=DEVICE, bounds="lanczos")
            stats = {}
            with pytest.MonkeyPatch.context() as mp:
                launches = _count_launches(mp, module)
                t0 = time.perf_counter()
                module.evolve(J, omega, delta, times, device=DEVICE, bounds="lanczos", stats=stats)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
    except Exception as e:
        return check("cost_curve", case, float("inf"), 1.0, role="cost", engine=engine, exception=_exception(e))
    extras = dict(engine=engine, seconds=seconds, matvecs=stats["matvecs"], segments=stats["segments"],
                  matvecs_per_second=stats["matvecs"] / seconds, small_kernel_calls=stats.get("small_kernel_calls"),
                  triton=_triton(case.n, DEVICE))  # noisy: the configuration (turbo's launches are not counted)
    if not noisy:
        extras.update(triton=launches.count > 0, triton_launches=launches.count)  # what ran, not what was configured
    if noisy:
        extras.update(matvecs_per_second=stats["row_matvecs"] / seconds, n_traj=COST_TRAJ, seconds_per_trajectory=seconds / COST_TRAJ, row_matvecs=stats["row_matvecs"],
                      jumps=stats["jumps"], batches=stats["batches"])
    return check("cost_curve", case, 0.0, 1.0, role="cost", **extras)
