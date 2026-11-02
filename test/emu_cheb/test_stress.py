"""Stress tests of emu_cheb over register shapes (1D, 2D, 3D), drive regimes, durations and noise (stress_cases.py).

Opt-in, as the self-checks: EMU_CHEB_STRESS=light (N <= 5: raw solvers against dense references, ChebBackend against
emu-sv; CPU, ~15 min, one family with -k quench / noisy / backend) or heavy (N <= 16: ChebBackend against emu-sv /
emu-mps, and cuda against cpu; pasqal-dgx, cluster/run_stress_{gpu,cpu}.sh). EMU_CHEB_DEVICE=cpu|cuda. Every check
appends one JSON line to EMU_CHEB_STRESS_OUT (default emu_cheb/notebooks/stress_results/<tier>_<device>.jsonl), shown
by emu_cheb/notebooks/stress_tests.ipynb. Tables: docs/superpowers/specs/2026-11-02-emu-cheb-stress-tests-design.md.
One case alone: pytest test/emu_cheb/test_stress.py -k "rydberg-square4-big_omega-long"."""
import json
import os
import pathlib
import sys
import time

import numpy as np
import pytest
import torch

from emu_cheb.solvers import heisenberg_cheb_fast as hcf
from emu_cheb.solvers import rydberg_cheb_fast as ryd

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
