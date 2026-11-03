"""Stress tests of emu_cheb over register shapes (1D, 2D, 3D), drive regimes, durations and noise (stress_cases.py).

Opt-in, as the self-checks: EMU_CHEB_STRESS=light (N <= 5: raw solvers against dense references, ChebBackend against
emu-sv; CPU, ~15 min, one family with -k quench / noisy / backend) or heavy (N <= 16: ChebBackend against emu-sv /
emu-mps, and cuda against cpu; pasqal-dgx, cluster/run_stress_{gpu,cpu}.sh). EMU_CHEB_DEVICE=cpu|cuda. Every check
appends one JSON line to EMU_CHEB_STRESS_OUT (default emu_cheb/notebooks/stress_results/<tier>_<device>.jsonl), shown
by emu_cheb/notebooks/stress_tests.ipynb. Tables: docs/superpowers/specs/2026-11-02-emu-cheb-stress-tests-design.md.
One case alone: pytest test/emu_cheb/test_stress.py -k "rydberg-square4-big_omega-long"."""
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

from emu_cheb import ChebBackend, ChebConfig
from emu_cheb.solvers import heisenberg_cheb_fast as hcf
from emu_cheb.solvers import noisy_cheb, noisy_cheb_fast, noisy_cheb_turbo
from emu_cheb.solvers import rydberg_cheb_fast as ryd
from emu_sv import SVBackend, SVConfig

sys.path.insert(0, str(pathlib.Path(__file__).parent))  # stress_cases, next to this file

import stress_cases as sc  # noqa: E402

TIER = os.environ.get("EMU_CHEB_STRESS")
DEVICE = os.environ.get("EMU_CHEB_DEVICE", "cpu")
DRAWS = int(os.environ.get("EMU_CHEB_STRESS_DRAWS", 100 if TIER == "heavy" else 20))
SEED = int(os.environ.get("EMU_CHEB_STRESS_SEED", 0))
ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(os.environ.get("EMU_CHEB_STRESS_OUT",
                                  ROOT / "emu_cheb" / "notebooks" / "stress_results" / f"{TIER}_{DEVICE}.jsonl"))
pytestmark = pytest.mark.filterwarnings("ignore")
light = pytest.mark.skipif(TIER != "light", reason="opt-in: EMU_CHEB_STRESS=light")
heavy = pytest.mark.skipif(TIER != "heavy", reason="opt-in: EMU_CHEB_STRESS=heavy")


def check(name, case, error, tol, **extra):
    """Record one check as a JSON line of OUT (appended: the notebook keeps the last line per tier, device, check, case
    and bounds) and return [] if error <= tol, else [message]. Tests collect the messages and assert once at the end,
    so every check of a case is recorded even when an early one fails."""
    error = float(error)
    error = error if error == error else float("inf")  # NaN fails
    row = dict(tier=TIER, device=DEVICE, check=name, error=error, tol=float(tol), passed=error <= tol, time=time.time(),
               **(case.summary() if case is not None else {}), **extra)
    if TIER:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("a") as f:
            f.write(json.dumps(row, default=float) + "\n")
    return [] if row["passed"] else [f"{name} {row.get('case')}: error {error:.2e} > tol {tol:.0e} {extra}"]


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
    for tier in ("light", "heavy"):
        for family in (sc.quench_cases(tier), sc.noisy_cases(tier), sc.backend_cases(tier),
                       sc.random_cases(tier, "quench", 10, 0), sc.random_cases(tier, "backend", 10, 0)):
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


# ---------------------------------------------------------------- light: quench solvers vs dense expm


def _ids(case):
    return case.id


@light
@pytest.mark.parametrize("case", sc.quench_cases("light") + sc.random_cases("light", "quench", DRAWS, SEED), ids=_ids)
def test_quench_vs_dense(case):
    """psi(t) of both quench solvers, both spectral bounds, against dense expm; equal <n_i> on symmetric registers."""
    module, J, omega, delta, times = sc.quench_inputs(case)
    reference = module._dense_reference(J[0], omega[0], delta[0], times)
    failures = []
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
                          half_width=stats["half_width"], bounds_used=stats["bounds_used"])
        if case.shape in sc.SYMMETRIC and case.drive != "local":
            occ = ryd.moments(torch.as_tensor(np.abs(psi) ** 2), case.n)[0]
            failures += check("quench_symmetry", case, (occ - occ[:, :1]).abs().max(), 1e-10, bounds=bounds)
    assert not failures, failures


# ---------------------------------------------------------------- light: noisy engines

TRAJ_STATS = dict(trajectories=0, jumps=0, leaks=0, segments=0, matvecs=0, jump_norm_dev=0.0, max_growth=0.0)


@light
@pytest.mark.parametrize("case", sc.noisy_cases("light"), ids=_ids)
def test_noisy_engines(case):
    """reference = dense quantum jumps (same random numbers); fast = turbo trajectory by trajectory; turbo's mean =
    dense Lindblad (z <= 5; 200 trajectories: 400 made the family take ~10 min, 4 of them in one case), and its
    jump_norm_dev <= 1e-13."""
    sd, fr = sc.sequence_data(case), sc.fractions(case)
    model = noisy_cheb._Model(sd, torch.device("cpu"))
    out_times = model.output_times(fr)
    failures, worst, stats = [], 0.0, dict(TRAJ_STATS)
    try:
        for seed in range(2):
            P, _ = model.trajectory(out_times, np.random.default_rng(seed), stats)
            dense = noisy_cheb._dense_trajectory(model, out_times, np.random.default_rng(seed))
            worst = max(worst, float(np.abs(P.cpu().numpy() - dense).max()))
        failures += check("noisy_reference_vs_dense_jumps", case, worst, 1e-8, jumps=stats["jumps"])
    except Exception as e:
        # engine errors must reach the results file, not only the test log
        failures += check("noisy_reference_vs_dense_jumps", case, float("inf"), 1e-8,
                          exception=f"{type(e).__name__}: {e}"[:300])

    try:
        a = noisy_cheb_fast.run_sequence_data([sd] * 8, fr, seed=3, device=DEVICE)
        b = noisy_cheb_turbo.run_sequence_data([sd] * 8, fr, seed=3, device=DEVICE)
        failures += check("noisy_fast_vs_turbo", case, (a.occupations.cpu() - b.occupations.cpu()).abs().max(), 1e-8,
                          jumps=b.stats["jumps"])
    except Exception as e:
        failures += check("noisy_fast_vs_turbo", case, float("inf"), 1e-8, exception=f"{type(e).__name__}: {e}"[:300])

    n_traj = 200
    try:
        t0 = time.perf_counter()
        res = noisy_cheb_turbo.run_sequence_data([sd] * n_traj, fr, seed=1, device=DEVICE)
        seconds = time.perf_counter() - t0
        exact = torch.as_tensor(noisy_cheb._dense_lindblad(model, out_times))
        occ_exact = exact @ ryd.moments(torch.eye(2 ** case.n, dtype=torch.float64), case.n)[0]
        occ = res.occupations.cpu()
        z = ((occ.mean(0) - occ_exact).abs() / (occ.std(0) / n_traj ** 0.5).clamp(min=1e-3)).max()
        failures += check("noisy_turbo_vs_lindblad", case, z, 5.0, n_traj=n_traj, seconds=seconds,
                          jumps=res.stats["jumps"])
        # |N(tau) - r| at the located jumps: the probe count's Bessel margin (noisy_cheb._probe_count) under turbo's
        # tight Lanczos bounds (a margin of 16 gave 1.6e-10)
        failures += check("noisy_turbo_jump_norm", case, res.stats["jump_norm_dev"], 1e-13, jumps=res.stats["jumps"])
    except Exception as e:
        failures += check("noisy_turbo_vs_lindblad", case, float("inf"), 5.0, n_traj=n_traj,
                          exception=f"{type(e).__name__}: {e}"[:300])
    assert not failures, failures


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


# ---------------------------------------------------------------- backends: ChebBackend vs emu-sv / emu-mps


def _stack(results, tag):
    return torch.stack([torch.as_tensor(v) for v in getattr(results, tag)]).cpu()


def compare_noiseless(case, tol, reference):
    """Occupations, correlations (absolute) and energy (relative to max(1, |E|)) of ChebBackend against emu-sv
    (krylov_tolerance 1e-12) or emu-mps (bond dimension 2^(n/2): exact up to TDVP's step error)."""
    name = f"backend_vs_{reference}"
    try:
        seq, extra = sc.pulser_sequence(case)
        kw = dict(initial_state=sc.initial_state(case), gpu=DEVICE == "cuda", log_level=logging.WARN, **extra)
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
        extras = dict(engine=backend.raw.stats["optimization"], seconds=t_cheb, ref_seconds=t_ref)
    except Exception as e:
        # backend / reference errors must reach the results file, not only the test log
        return check(name, case, float("inf"), tol, exception=f"{type(e).__name__}: {e}"[:300])
    return check(name, case, error, tol, **extras)


@light
@pytest.mark.parametrize("case", sc.backend_cases("light") + sc.random_cases("light", "backend", DRAWS, SEED), ids=_ids)
def test_backend_vs_emu_sv(case):
    failures = compare_noiseless(case, 1e-8, "emu-sv")
    assert not failures, failures
