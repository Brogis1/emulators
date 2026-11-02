# emu_cheb stress tests Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A two-tier stress suite for emu_cheb (light: N <= 5 against dense references and emu-sv; heavy: N <= 16 on
pasqal-dgx against emu-sv / emu-mps and CPU vs GPU) over 1D / 2D / 3D register shapes, drive regimes, durations and
noise, every check written to a JSON-lines file and shown in a notebook.

**Architecture:** One case generator (`test/emu_cheb/stress_cases.py`) describes each physical case once and converts
it into raw solver inputs or pulser sequences. One pytest module (`test/emu_cheb/test_stress.py`), gated by
environment variables like the existing `EMU_CHEB_SELF_CHECKS`, runs the checks and appends a JSON line per check.
`emu_cheb/notebooks/stress_tests.ipynb` reads those lines. A series-length guard in `rydberg_cheb_fast._plan` (shared by
both quench solvers) turns a hopeless series into an immediate `ValueError`.

**Tech Stack:** Python 3.12, torch, numpy, scipy, pulser (MockDevice, Register / Register3D), emu_sv, emu_mps, pytest,
matplotlib, nbformat / nbconvert (all already in `.venv`; no pandas, no new dependency).

**Spec:** `docs/superpowers/specs/2026-11-02-emu-cheb-stress-tests-design.md` (tables of shapes, drives, durations,
noise, checks).

## Global Constraints

- Local runs stay small: light tier N <= 5 (user rule: dense locally only up to n ~ 10; larger on the cluster).
- No code-hosting service names or URLs in the repo, notes or notebook.
- FRESNEL noise values never written into the repo: read from `FRESNEL_SPECS` at run time only.
- Commit only with the user's go-ahead; the working tree has unrelated uncommitted changes (`output=None` in
  `rydberg_cheb_fast.py` / `heisenberg_cheb_fast.py`, `test_engine_hook.py`): never stage them by accident — ask the
  user to commit them first (Task 1 touches `rydberg_cheb_fast.py`).
- No ssh / sbatch on pasqal-dgx without the user's explicit confirmation (Task 9).
- Code style: match the solvers (dense comments explaining why, `ponytail:` for deliberate shortcuts), English.
- Python: `.venv/bin/python`, pytest `.venv/bin/python -m pytest`; notebooks run with kernel `emulators-venv`.

---

### Task 1: Series-length guard in the quench solvers

**Files:**
- Modify: `emu_cheb/solvers/rydberg_cheb_fast.py` (constants near line 154; `_plan` near line 631; `evolve` docstring
  "Raises:" near line 232)
- Create: `test/emu_cheb/test_stress.py` (module skeleton + the always-on guard test)

**Interfaces:**
- Produces: `rydberg_cheb_fast.MAX_SERIES_TERMS: int`; `_plan` raises `ValueError` whose message contains
  `"MAX_SERIES_TERMS"`. `heisenberg_cheb_fast.evolve` inherits it (it calls `ryd._plan`).
- Produces (test module): `TIER`, `DEVICE`, `DRAWS`, `SEED`, `OUT`, markers `light`, `heavy`, helper
  `check(name, case, error, tol, **extra) -> list[str]` used by every later task.

- [ ] **Step 0: Clean tree for the solver file**

Run: `git status --short emu_cheb/solvers/rydberg_cheb_fast.py`
If it shows ` M`, stop and ask the user to commit (or stash) their pending `output=None` change first.

- [ ] **Step 1: Write the test module skeleton and the failing guard test**

`test/emu_cheb/test_stress.py`:

```python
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
import time

import numpy as np
import pytest

from emu_cheb.solvers import heisenberg_cheb_fast as hcf
from emu_cheb.solvers import rydberg_cheb_fast as ryd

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
```

- [ ] **Step 2: Run it to verify it fails**

Run: `.venv/bin/python -m pytest test/emu_cheb/test_stress.py::test_series_length_guard -x -q`
Expected: FAIL `DID NOT RAISE` after the 5.5e6-term series has run (a minute or two at 2 atoms).
(The 40 us Heisenberg call is never reached on this red run: `-x` stops at the first failure.)

- [ ] **Step 3: Implement the guard**

In `emu_cheb/solvers/rydberg_cheb_fast.py`, after `BESSEL_TOL = 1e-16 ...` (line 154):

```python
MAX_SERIES_TERMS = 2_000_000  # one series' length cap (w t_max): beyond it the Bessel table (K x 2T float64) and K
# matvecs make a run of hours that is almost always a mistake (atoms far too close, wrong units); raise it to force.
```

At the top of `_plan`, before `T = len(times)`:

```python
    # Every segment's series runs to its last time: the longest is the one ending at t_max. Refuse it here, before the
    # Bessel table and the matvecs (both proportional to K) are spent; K estimated as below.
    alpha_max = half_width * float(times[-1])
    if alpha_max + 11 * np.cbrt(alpha_max) + 2 > MAX_SERIES_TERMS:
        raise ValueError(
            f"w t_max = {alpha_max:.3g} (half-width {half_width:.3g} rad/us x t_max {times[-1]:.3g} us) needs about "
            f"{alpha_max:.3g} Chebyshev terms, above MAX_SERIES_TERMS = {MAX_SERIES_TERMS}: check the couplings "
            "(atoms too close?) or shorten the evolution; raise rydberg_cheb_fast.MAX_SERIES_TERMS to force")
```

In the `evolve` docstring "Raises:" add `; ValueError if one series would need more than MAX_SERIES_TERMS terms` to
the first ValueError sentence.

- [ ] **Step 4: Run the guard test and the existing suites**

Run: `.venv/bin/python -m pytest test/emu_cheb/test_stress.py::test_series_length_guard -q`
Expected: PASS in well under 10 s.
Run: `.venv/bin/python -m pytest test/emu_cheb -q`
Expected: all pass (stress tests other than the guard: none yet).
Run: `.venv/bin/python -W ignore -m emu_cheb.solvers.rydberg_cheb_fast | tail -1` and the same for
`heisenberg_cheb_fast`
Expected: `self-check OK` (each).

- [ ] **Step 5: Commit (with the user's go-ahead)**

```bash
git add emu_cheb/solvers/rydberg_cheb_fast.py test/emu_cheb/test_stress.py
git commit -m "emu-cheb: refuse quench series longer than MAX_SERIES_TERMS; stress test module"
```

---

### Task 2: Case generator

**Files:**
- Create: `test/emu_cheb/stress_cases.py`
- Modify: `test/emu_cheb/test_stress.py` (append the always-on well-formedness test)

**Interfaces:**
- Consumes: `noisy_cheb._fake_sequence_data(n, omega, delta, phi, matrix, lindblad_ops, kind, steps, dt, bad_atoms)`,
  `rydberg_cheb_fast.couplings(positions, c6)`.
- Produces:
  - `Case` (fields `id, model, shape, positions, drive, omega, delta, duration, times, noise, initial`; property `n`;
    method `summary() -> dict`)
  - dicts `SHAPES` (name -> (builder(n), light sizes, heavy sizes)), `DRIVES`, `DURATIONS`, `PULSER_DURATIONS`,
    `NOISE` (name -> (raw Lindblad ops, pulser NoiseModel kwargs or None)); tuples `SYMMETRIC`, `RAW_NOISE`,
    `STOCHASTIC`, `QUENCH_DRIVES`, `BACKEND_DRIVES`
  - `make_case(model, shape, n, drive, duration, noise="none", initial="ground", durations=DURATIONS) -> Case`
  - `quench_cases(tier) -> list[Case]`, `noisy_cases(tier)`, `backend_cases(tier)`, `noisy_backend_cases()`,
    `random_cases(tier, kind, k, base) -> list[Case]` (kind in "quench", "backend")
  - `couplings(case) -> np.ndarray` ((n, n) rydberg, (3, n, n) otherwise)
  - `quench_inputs(case) -> (module, J (1, ...), omega (1, n), delta (1, n), times)`
  - `sequence_data(case, seed=0) -> SequenceData`, `fractions(case) -> np.ndarray`
  - `pulser_sequence(case) -> (pulser.Sequence, dict)` (dict: extra config kwargs, `{"heisenberg": XYZ}` for xyz)
  - `observables(case, diagonal_only=False) -> list`, `initial_state(case) -> StateVector | None`,
    `noise_model(case) -> pulser.NoiseModel | None`

- [ ] **Step 1: Write the failing well-formedness test (append to test_stress.py)**

```python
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
```

`test/emu_cheb` has an `__init__.py`; pytest's rootdir-relative import of a sibling module needs the directory on
`sys.path`. Add at the top of test_stress.py, after the imports:

```python
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))  # stress_cases, next to this file
```

- [ ] **Step 2: Run it to verify it fails**

Run: `.venv/bin/python -m pytest test/emu_cheb/test_stress.py::test_cases_are_well_formed -q`
Expected: FAIL `ModuleNotFoundError: No module named 'stress_cases'`.

- [ ] **Step 3: Write `test/emu_cheb/stress_cases.py`**

```python
"""Stress cases of emu_cheb (test_stress.py): register shapes (1D, 2D, 3D) x drive regimes x durations x noise.

A named grid that always runs plus seeded random draws; tables and pass criteria in
docs/superpowers/specs/2026-11-02-emu-cheb-stress-tests-design.md. A Case describes the physics once; quench_inputs
feeds the quench solvers, sequence_data the noisy engines, pulser_sequence / observables / initial_state / noise_model
ChebBackend, emu-sv and emu-mps."""
from __future__ import annotations

import dataclasses
import itertools
import os

import numpy as np
import pulser
from pulser.devices import MockDevice

from emu_cheb import CorrelationMatrix, Energy, Occupation, StateVector
from emu_cheb.solvers import heisenberg_cheb_fast as hcf
from emu_cheb.solvers import noisy_cheb
from emu_cheb.solvers import rydberg_cheb_fast as ryd

S = 7.0  # um, default spacing
C6, C3 = MockDevice.interaction_coeff, MockDevice.interaction_coeff_xy  # pulser's values: raw and backend cases agree
XYZ = (1.0, 0.5, -0.3)  # model "xyz": (Jxx, Jyy, Jzz) = XYZ x C3 / r^3 (ChebConfig / SVConfig heisenberg=XYZ)


# ---------------------------------------------------------------- registers


def _line(n, s=S):
    return np.column_stack([s * np.arange(n), np.zeros(n)])


def _polygon(n, side=S):
    r = side / (2 * np.sin(np.pi / n))
    a = 2 * np.pi * np.arange(n) / n
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def _lattice(nx, ny, nz=1, s=S):
    pts = s * np.array(list(itertools.product(range(nx), range(ny), range(nz))), float)
    return pts if nz > 1 else pts[:, :2]


def _triangular(n, s=S):
    """The n sites of a triangular lattice nearest the origin (a compact patch; ties broken by x, then y)."""
    pts = np.array([(s * (i + 0.5 * j), s * j * 3 ** 0.5 / 2) for j in range(-4, 5) for i in range(-4, 5)])
    r = np.round(np.linalg.norm(pts, axis=1), 9)
    return pts[np.lexsort((pts[:, 1], pts[:, 0], r))[:n]]


def random_positions(n, dim, seed, dmin=4.0):
    """n points uniform in a box of side S n^(1/dim), pairwise >= dmin apart (rejection sampling)."""
    rng, box, pts = np.random.default_rng(seed), S * n ** (1 / dim), []
    while len(pts) < n:
        p = rng.uniform(0, box, dim)
        if all(np.linalg.norm(p - q) >= dmin for q in pts):
            pts.append(p)
    return np.array(pts)


TETRAHEDRON = S / 8 ** 0.5 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.0]])
BIPYRAMID = np.array([[0, 0, 0], [S, 0, 0], [S / 2, S * 3 ** 0.5 / 2, 0],
                      [S / 2, S / (2 * 3 ** 0.5), S * (2 / 3) ** 0.5], [S / 2, S / (2 * 3 ** 0.5), -S * (2 / 3) ** 0.5]])

SHAPES = {  # name: (positions(n) in um, light sizes, heavy sizes)
    "single": (lambda n: np.zeros((1, 2)), (1,), ()),
    "pair_close": (lambda n: np.array([[0, 0], [4.0, 0]]), (2,), ()),
    "pair_far": (lambda n: np.array([[0, 0], [50.0, 0]]), (2,), ()),
    "chain": (_line, (4,), (10, 12, 16)),
    "ring": (_polygon, (5,), (10,)),
    "square": (lambda n: _lattice(*{4: (2, 2), 9: (3, 3), 12: (3, 4), 16: (4, 4)}[n]), (4,), (9, 12, 16)),
    "triangular": (_triangular, (3,), (10,)),
    "cluster_isolated": (lambda n: np.vstack([_triangular(n - 1, 4.5), [[80.0, 0]]]), (4,), (10,)),
    "close_dense": (lambda n: np.array([[0, 0], [2.5, 0], [1.25, 1.25 * 3 ** 0.5]]), (3,), ()),
    "tetrahedron": (lambda n: TETRAHEDRON, (4,), ()),
    "bipyramid": (lambda n: BIPYRAMID, (5,), ()),
    "stacked_lines": (lambda n: np.vstack([np.column_stack([_line(n // 2), np.full(n // 2, z)]) for z in (0, S)]),
                      (4,), (12,)),
    "cube": (lambda n: _lattice(*{8: (2, 2, 2), 12: (2, 2, 3)}[n]), (), (8, 12)),
}
SYMMETRIC = ("pair_close", "pair_far", "ring", "tetrahedron")  # every atom equivalent: equal <n_i> under a uniform drive

# ---------------------------------------------------------------- drives, durations (rad/us, us)

DRIVES = {"typical": (3.0, 2.0), "omega_zero": (0.0, 2.0), "delta_zero": (3.0, 0.0), "tiny_omega": (1e-6, 1.0),
          "big_omega": (200.0, 5.0), "big_delta": (1.0, -300.0), "local": (3.0, 2.0), "phase": (3.0, 2.0),
          "shaped": (0.0, 0.0), "piecewise": (0.0, 0.0)}  # (Omega, delta); shaped / piecewise: built per use
QUENCH_DRIVES = ("typical", "omega_zero", "delta_zero", "tiny_omega", "big_omega", "big_delta", "local")
BACKEND_DRIVES = ("typical", "omega_zero", "big_omega", "big_delta", "shaped", "phase")
DURATIONS = {"t0_only": (0.0,), "short": (0.0, 1e-4, 1e-3), "typical": (0.0, 0.5, 0.5, 2.0), "long": (0.0, 3.0, 6.0)}
PULSER_DURATIONS = {"short": (0.0, 0.02, 0.05), "typical": (0.0, 0.5, 1.0, 2.0), "long": (0.0, 3.0, 6.0)}

# ---------------------------------------------------------------- noise

_X, _Y, _Z = np.array([[0, 1], [1, 0.0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])
_LOWER = np.array([[0, 1], [0, 0.0]])  # |g><r| in the emu basis (index 0 = ground)
GENERAL = 1.5 * np.array([[0.3, 0.5 + 0.2j], [0.1j, -0.2]])  # non-Hermitian, not unitary: off-diagonal L^dag L


def _deph(g):
    return [np.sqrt(g / 2) * _Z]


def _depol(g):
    return [np.sqrt(g / 4) * P for P in (_X, _Y, _Z)]


def _relax(g):
    return [np.sqrt(g) * _LOWER]


NOISE = {  # name: (Lindblad operators in the emu basis for the raw engines, pulser NoiseModel kwargs or None)
    "none": ([], None),
    "zero_rate": (_deph(0.0) + _relax(0.0), dict(dephasing_rate=0.0, relaxation_rate=0.0)),
    "dephasing": (_deph(0.5), dict(dephasing_rate=0.5)),
    "depolarizing": (_depol(0.5), dict(depolarizing_rate=0.5)),
    "relaxation": (_relax(0.5), dict(relaxation_rate=0.5)),
    # pulser's basis is (r, g): the same operator with both axes reversed
    "eff_noise": ([GENERAL], dict(eff_noise_rates=(1.0,), eff_noise_opers=(GENERAL[::-1, ::-1],))),
    "high_rate": (_deph(20.0) + _relax(20.0), dict(dephasing_rate=20.0, relaxation_rate=20.0)),
    "bad_atoms": (_relax(0.5), dict(relaxation_rate=0.5, state_prep_error=0.3)),  # raw: atom 1 bad
    "spam_extreme": (_relax(0.5), dict(relaxation_rate=0.5, p_false_pos=0.3, p_false_neg=0.2)),
    "shot_to_shot": ([], dict(amp_sigma=0.2, detuning_sigma=2.0)),
    "fresnel": ([], None),  # FRESNEL's default_noise_model, read from FRESNEL_SPECS (noise_model)
}
RAW_NOISE = ("zero_rate", "dephasing", "depolarizing", "relaxation", "eff_noise", "high_rate", "bad_atoms")
STOCHASTIC = ("bad_atoms", "shot_to_shot", "fresnel")  # sampled per run: the Lindblad reference averages samples too
FRESNEL_SPECS = os.environ.get("FRESNEL_SPECS", os.path.expanduser("~/.cache/pasqal/fresnel_specs.json"))


# ---------------------------------------------------------------- cases


@dataclasses.dataclass
class Case:
    id: str
    model: str  # "rydberg" | "xy" (pulser XY channel) | "xyz" (Heisenberg XYZ x C3 / r^3)
    shape: str
    positions: np.ndarray  # (n, 2) or (n, 3), um
    drive: str
    omega: np.ndarray  # (n,) rad/us
    delta: np.ndarray  # (n,) rad/us
    duration: str
    times: np.ndarray  # output times, us, non-decreasing, times[0] = 0
    noise: str = "none"
    initial: str = "ground"  # "ground" | "neel"

    @property
    def n(self) -> int:
        return len(self.positions)

    def summary(self) -> dict:
        return dict(case=self.id, model=self.model, shape=self.shape, n=self.n, dim=int(self.positions.shape[1]),
                    drive=self.drive, duration=self.duration, t_max=float(self.times[-1]), noise=self.noise,
                    initial=self.initial)


def make_case(model, shape, n, drive, duration, noise="none", initial="ground", durations=DURATIONS) -> Case:
    positions = SHAPES[shape][0](n)
    n = len(positions)
    omega0, delta0 = DRIVES[drive]
    omega, delta = np.full(n, omega0), np.full(n, delta0)
    if drive == "local":  # per-atom amplitude and detuning, reproducible
        rng = np.random.default_rng(n)
        omega, delta = omega * rng.uniform(0.5, 1.5, n), delta * rng.uniform(0.5, 1.5, n)
    return Case(f"{model}-{shape}{n}-{drive}-{duration}-{noise}-{initial}", model, shape, positions, drive, omega, delta,
                duration, np.array(durations[duration], float), noise, initial)


def _sizes(shape, tier):
    return SHAPES[shape][1] if tier == "light" else SHAPES[shape][2]


def quench_cases(tier) -> list[Case]:
    """Quench solvers: every shape at its tier sizes x QUENCH_DRIVES x DURATIONS x models rydberg, xyz."""
    return [make_case(model, shape, n, drive, duration)
            for shape in SHAPES for n in _sizes(shape, tier)
            for model, drive, duration in itertools.product(("rydberg", "xyz"), QUENCH_DRIVES, DURATIONS)]


NOISY_SHAPES = ("single", "pair_close", "chain", "square", "triangular", "cluster_isolated", "tetrahedron")
NOISY_COMBOS = (("typical", "typical"), ("piecewise", "long"), ("big_omega", "short"))


def noisy_cases(tier) -> list[Case]:
    """Noisy engines: NOISY_SHAPES x RAW_NOISE; model and (drive, duration) rotate with the index so every noise meets
    both models and every combination somewhere (49 cases). Heavy: the first heavy size (light size if none)."""
    out = []
    for i, (shape, noise) in enumerate(itertools.product(NOISY_SHAPES, RAW_NOISE)):
        n = (_sizes(shape, tier) or SHAPES[shape][1])[0]
        drive, duration = NOISY_COMBOS[i % 3]
        out.append(make_case(("rydberg", "xyz")[i % 2], shape, n, drive, duration, noise, durations=PULSER_DURATIONS))
    return out


def backend_cases(tier) -> list[Case]:
    """ChebBackend noiseless: every (shape, size) x models x drives; duration and initial state rotate."""
    drives = BACKEND_DRIVES if tier == "light" else ("typical", "big_omega", "shaped", "phase")
    shapes = [(shape, n) for shape in SHAPES for n in _sizes(shape, tier)]
    out = []
    for i, ((shape, n), model, drive) in enumerate(itertools.product(shapes, ("rydberg", "xy", "xyz"), drives)):
        out.append(make_case(model, shape, n, drive, ("short", "typical", "long")[i % 3],
                             initial=("ground", "neel")[(i // 3) % 2], durations=PULSER_DURATIONS))
    return out


def noisy_backend_cases() -> list[Case]:
    """ChebBackend noisy (heavy tier), N <= 9 (emu-sv Lindblad): every noise on rydberg, the Lindblad channels on xy."""
    out = []
    for i, ((shape, n), noise) in enumerate(itertools.product(
            (("tetrahedron", 4), ("ring", 7), ("cube", 8), ("square", 9)), [k for k in NOISE if k != "none"])):
        drive = ("typical", "shaped")[i % 2]
        out.append(make_case("rydberg", shape, n, drive, "typical", noise, durations=PULSER_DURATIONS))
        if noise in ("dephasing", "depolarizing", "relaxation"):
            out.append(make_case("xy", shape, n, drive, "typical", noise, durations=PULSER_DURATIONS))
    return out


def random_cases(tier, kind, k, base) -> list[Case]:
    """k seeded draws (seeds base .. base + k - 1): random 2D / 3D register, model, Omega log-uniform 1e-3 .. 1e2,
    delta +- log-uniform 1e-2 .. 3e2, t_max log-uniform (quench: 1e-3 .. 6 us; backend: 0.05 .. 6 us on a 10 ns grid)."""
    out = []
    for s in range(base, base + k):
        rng = np.random.default_rng(s)
        dim = int(rng.choice([2, 3]))
        n = int(rng.integers(3, 6) if tier == "light" else rng.integers(8, 13))
        model = str(rng.choice(["rydberg", "xyz"] if kind == "quench" else ["rydberg", "xy", "xyz"]))
        omega = np.full(n, 10 ** rng.uniform(-3, 2))
        delta = np.full(n, rng.choice([-1.0, 1.0]) * 10 ** rng.uniform(-2, 2.5))
        if kind == "quench":
            t_max = 10 ** rng.uniform(-3, np.log10(6))
            times = np.concatenate([[0.0], np.sort(rng.uniform(0, t_max, 2)), [t_max]])
        else:  # pulser: integer ns, output times on the 10 ns grid
            t_max = max(0.05, round(10 ** rng.uniform(np.log10(0.05), np.log10(6)), 2))
            times = np.unique(np.round(np.concatenate([[0.0], rng.uniform(0, t_max, 2), [t_max]]), 2))
        out.append(Case(f"rand-{kind}{s}", model, f"random_{dim}d", random_positions(n, dim, s), "random", omega, delta,
                        "random", times))
    return out


# ---------------------------------------------------------------- converters


def couplings(case) -> np.ndarray:
    """J (n, n) = C6 / r^6 for "rydberg"; else the Heisenberg stack (3, n, n): "xyz" XYZ x C3 / r^3, "xy" pulser's
    XY C3 / r^3 (XX + YY) / 2."""
    if case.model == "rydberg":
        return ryd.couplings(case.positions, C6)
    r = np.linalg.norm(case.positions[:, None] - case.positions[None], axis=-1)
    with np.errstate(divide="ignore"):
        J = np.where(r > 0, C3 / r ** 3, 0.0)
    return np.stack([w * J for w in (XYZ if case.model == "xyz" else (0.5, 0.5, 0.0))])


def quench_inputs(case):
    """(module, J (1, ...), omega (1, n), delta (1, n), times) for rydberg_cheb_fast / heisenberg_cheb_fast.evolve."""
    module = ryd if case.model == "rydberg" else hcf
    return module, couplings(case)[None], case.omega[None], case.delta[None], case.times


def sequence_data(case, seed=0):
    """A SequenceData of the case for the noisy engines (noisy_cheb._fake_sequence_data): 10 ns steps below 0.25 us,
    250 ns above; "piecewise": U(1, 4) amplitude and U(-2, 2) detuning per step and atom; t0_only runs 2 us."""
    from emu_base import HamiltonianType
    t_max = case.times[-1] if case.times[-1] > 0 else 2.0
    dt = 10 if t_max < 0.25 else 250
    steps = max(1, int(round(t_max * 1000 / dt)))
    omega, delta = case.omega, case.delta
    if case.drive == "piecewise":
        rng = np.random.default_rng(seed)
        omega, delta = rng.uniform(1, 4, (steps, case.n)), rng.uniform(-2, 2, (steps, case.n))
    J = couplings(case)
    matrix, kind = (J[None], HamiltonianType.Rydberg) if case.model == "rydberg" else (J, HamiltonianType.XY)
    bad = tuple(i == 1 for i in range(case.n)) if case.noise == "bad_atoms" and case.n > 1 else None
    return noisy_cheb._fake_sequence_data(case.n, omega, delta, 0.0, matrix, NOISE[case.noise][0], kind,
                                          steps=steps, dt=dt, bad_atoms=bad)


def fractions(case) -> np.ndarray:
    return np.array([0.0]) if case.times[-1] == 0 else case.times / case.times[-1]


def pulser_sequence(case):
    """(Sequence on MockDevice, extra config kwargs): rydberg_global for "rydberg", mw_global for "xy" / "xyz"."""
    coords = {f"q{i}": p for i, p in enumerate(case.positions)}
    reg = pulser.Register3D(coords) if case.positions.shape[1] == 3 else pulser.Register(coords)
    seq = pulser.Sequence(reg, MockDevice)
    seq.declare_channel("ch", "rydberg_global" if case.model == "rydberg" else "mw_global")
    duration = int(round(case.times[-1] * 1000))
    if case.drive == "shaped":
        pulse = pulser.Pulse(pulser.BlackmanWaveform(duration, np.pi), pulser.RampWaveform(duration, -5.0, 5.0), 0.0)
    else:
        pulse = pulser.Pulse.ConstantPulse(duration, float(case.omega[0]), float(case.delta[0]),
                                           0.7 if case.drive == "phase" else 0.0)
    seq.add(pulse, "ch")
    return seq, ({"heisenberg": XYZ} if case.model == "xyz" else {})


def observables(case, diagonal_only=False):
    times = sorted({round(float(f), 6) for f in fractions(case)})  # repeated output times collapse
    if diagonal_only:
        return [Occupation(evaluation_times=times)]
    return [Occupation(evaluation_times=times), CorrelationMatrix(evaluation_times=times),
            Energy(evaluation_times=times)]


def initial_state(case):
    """None (ground state) or the Neel basis state in the model's eigenstates."""
    if case.initial == "ground":
        return None
    up, down = ("r", "g") if case.model == "rydberg" else ("u", "d")
    bits = "".join(up if i % 2 == 0 else down for i in range(case.n))
    return StateVector.from_state_amplitudes(eigenstates=(up, down), amplitudes={bits: 1.0})


def noise_model(case):
    if case.noise == "fresnel":
        return pulser.devices.Device.from_abstract_repr(open(FRESNEL_SPECS).read()).default_noise_model
    kwargs = NOISE[case.noise][1]
    return None if kwargs is None else pulser.NoiseModel(**kwargs)
```

- [ ] **Step 4: Run the test**

Run: `.venv/bin/python -m pytest test/emu_cheb/test_stress.py -q`
Expected: 2 passed (guard, well-formed).
Also print the family sizes (expected roughly: quench light 672, noisy 49, backend light 216):
`.venv/bin/python -c "import sys; sys.path.insert(0,'test/emu_cheb'); import stress_cases as sc; print({t: (len(sc.quench_cases(t)), len(sc.noisy_cases(t)), len(sc.backend_cases(t))) for t in ('light','heavy')}, len(sc.noisy_backend_cases()))"`

- [ ] **Step 5: Commit (with the user's go-ahead)**

```bash
git add test/emu_cheb/stress_cases.py test/emu_cheb/test_stress.py
git commit -m "emu-cheb stress tests: case generator (1D/2D/3D registers, drives, durations, noise)"
```

---

### Task 3: Light tier — quench solvers against dense expm

**Files:**
- Modify: `test/emu_cheb/test_stress.py` (append)

**Interfaces:**
- Consumes: `sc.quench_cases`, `sc.random_cases`, `sc.quench_inputs`, `sc.SYMMETRIC`; `module._dense_reference(J, omega,
  delta, times) -> (T, 2^n) complex`; `module.evolve(..., output="state", bounds=, stats=) -> (T, R, 2^n)`;
  `ryd.moments(P, n) -> (occupations (..., n), correlations)`.

- [ ] **Step 1: Append the test**

```python
# ---------------------------------------------------------------- light: quench solvers vs dense expm

import torch  # noqa: E402  (kept next to the tests that need it)

import stress_cases as sc  # noqa: E402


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
        psi = module.evolve(J, omega, delta, times, device=DEVICE, output="state", bounds=bounds, stats=stats)
        psi = psi.cpu().numpy()[:, 0]
        failures += check("quench_vs_dense", case, np.abs(psi - reference).max(), 1e-10, bounds=bounds,
                          seconds=time.perf_counter() - t0, matvecs=stats["matvecs"], segments=stats["segments"],
                          half_width=stats["half_width"], bounds_used=stats["bounds_used"])
        if case.shape in sc.SYMMETRIC and case.drive != "local":
            occ = ryd.moments(torch.as_tensor(np.abs(psi) ** 2), case.n)[0]
            failures += check("quench_symmetry", case, (occ - occ[:, :1]).abs().max(), 1e-10, bounds=bounds)
    assert not failures, failures
```

Move `import torch` and `import stress_cases as sc` up into the import block (after the `sys.path.insert`) if ruff
complains; they are shown here for locality.

- [ ] **Step 2: Run one case, then the family**

Run: `EMU_CHEB_STRESS=light .venv/bin/python -m pytest test/emu_cheb/test_stress.py -q -k "quench and rydberg-square4-big_omega-long"`
Expected: 1 passed; a line appended to `emu_cheb/notebooks/stress_results/light_cpu.jsonl`.
Run: `EMU_CHEB_STRESS=light .venv/bin/python -m pytest test/emu_cheb/test_stress.py -q -k quench --durations=10`
Expected: 692 passed (672 grid + 20 random) in a few minutes. A failure: follow superpowers:systematic-debugging on
that case id (rerun alone with `-k <id>`); do not loosen 1e-10 without understanding the error.

- [ ] **Step 3: Commit (with the user's go-ahead)**

```bash
git add test/emu_cheb/test_stress.py
git commit -m "emu-cheb stress tests: light quench tier against dense expm"
```

---

### Task 4: Light tier — noisy engines against dense quantum jumps and Lindblad

**Files:**
- Modify: `test/emu_cheb/test_stress.py` (append)

**Interfaces:**
- Consumes: `sc.noisy_cases("light")`, `sc.sequence_data`, `sc.fractions`, `sc.make_case`, `sc.PULSER_DURATIONS`;
  `noisy_cheb._Model(sd, device)`, `.output_times(fractions)`, `.trajectory(out_times, rng, stats) -> (P, leaked)`;
  `noisy_cheb._dense_trajectory(model, out_times, rng) -> np (T, 2^n)`; `noisy_cheb._dense_lindblad(model, out_times)
  -> np (T, 2^n)`; `noisy_cheb_fast / noisy_cheb_turbo.run_sequence_data(sds, fractions, seed=, device=, bounds=)` ->
  `.occupations (n_traj, T, n)`, `.stats`.

- [ ] **Step 1: Append the tests**

```python
# ---------------------------------------------------------------- light: noisy engines

import dataclasses  # noqa: E402

from emu_cheb.solvers import noisy_cheb, noisy_cheb_fast, noisy_cheb_turbo  # noqa: E402

TRAJ_STATS = dict(trajectories=0, jumps=0, leaks=0, segments=0, matvecs=0, jump_norm_dev=0.0, max_growth=0.0)


@light
@pytest.mark.parametrize("case", sc.noisy_cases("light"), ids=_ids)
def test_noisy_engines(case):
    """reference = dense quantum jumps (same random numbers); fast = turbo trajectory by trajectory; turbo's mean =
    dense Lindblad (z <= 5)."""
    sd, fr = sc.sequence_data(case), sc.fractions(case)
    model = noisy_cheb._Model(sd, torch.device("cpu"))
    out_times = model.output_times(fr)
    failures, worst, stats = [], 0.0, dict(TRAJ_STATS)
    for seed in range(2):
        P, _ = model.trajectory(out_times, np.random.default_rng(seed), stats)
        dense = noisy_cheb._dense_trajectory(model, out_times, np.random.default_rng(seed))
        worst = max(worst, float(np.abs(P.cpu().numpy() - dense).max()))
    failures += check("noisy_reference_vs_dense_jumps", case, worst, 1e-8, jumps=stats["jumps"])

    a = noisy_cheb_fast.run_sequence_data([sd] * 8, fr, seed=3, device=DEVICE)
    b = noisy_cheb_turbo.run_sequence_data([sd] * 8, fr, seed=3, device=DEVICE)
    failures += check("noisy_fast_vs_turbo", case, (a.occupations.cpu() - b.occupations.cpu()).abs().max(), 1e-8,
                      jumps=b.stats["jumps"])

    n_traj = 400
    t0 = time.perf_counter()
    res = noisy_cheb_turbo.run_sequence_data([sd] * n_traj, fr, seed=1, device=DEVICE)
    seconds = time.perf_counter() - t0
    exact = torch.as_tensor(noisy_cheb._dense_lindblad(model, out_times))
    occ_exact = exact @ ryd.moments(torch.eye(2 ** case.n, dtype=torch.float64), case.n)[0]
    occ = res.occupations.cpu()
    z = ((occ.mean(0) - occ_exact).abs() / (occ.std(0) / n_traj ** 0.5).clamp(min=1e-3)).max()
    failures += check("noisy_turbo_vs_lindblad", case, z, 5.0, n_traj=n_traj, seconds=seconds,
                      jumps=res.stats["jumps"])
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
    a = noisy_cheb_fast.run_sequence_data(sds, fr, seed=4, device=DEVICE)
    failures = []
    for bounds in ("gershgorin", "lanczos"):
        b = noisy_cheb_turbo.run_sequence_data(sds, fr, seed=4, device=DEVICE, bounds=bounds)
        failures += check("noisy_turbo_mixed_widths", case, (a.occupations.cpu() - b.occupations.cpu()).abs().max(),
                          1e-8, bounds=bounds, batches=b.stats["batches"], lanczos_rejected=b.stats["lanczos_rejected"])
    assert not failures, failures
```

- [ ] **Step 2: Run one case, then the family**

Run: `EMU_CHEB_STRESS=light .venv/bin/python -m pytest test/emu_cheb/test_stress.py -q -k "noisy and chain4"`
Expected: passes (or a real finding).
Run: `EMU_CHEB_STRESS=light .venv/bin/python -m pytest test/emu_cheb/test_stress.py -q -k noisy --durations=10`
Expected: 50 passed. Candidate weak spots, debug with superpowers:systematic-debugging if they fail: `zero_rate`
(L = 0 operators), `high_rate` (many jumps per step), `bad_atoms` (state preparation), `single` (n = 1).
If the family takes more than ~5 minutes, lower `n_traj` to 200 (z test keeps its meaning) and note it in the docstring.

- [ ] **Step 3: Commit (with the user's go-ahead)**

```bash
git add test/emu_cheb/test_stress.py
git commit -m "emu-cheb stress tests: light noisy tier (dense jumps, fast = turbo, Lindblad, mixed widths)"
```

---

### Task 5: Light tier — ChebBackend against emu-sv

**Files:**
- Modify: `test/emu_cheb/test_stress.py` (append)

**Interfaces:**
- Consumes: `sc.backend_cases`, `sc.random_cases(tier, "backend", ...)`, `sc.pulser_sequence`, `sc.observables`,
  `sc.initial_state`; `ChebBackend(seq, config=ChebConfig(...)).run()`, `backend.raw.stats["optimization"]`;
  `SVBackend`, `SVConfig(krylov_tolerance=, heisenberg=, initial_state=, gpu=)`.
- Produces: `compare_noiseless(case, tol, reference) -> list[str]` (reference "emu-sv" or "emu-mps"), reused by Task 7.

- [ ] **Step 1: Append the comparison helper and the light test**

```python
# ---------------------------------------------------------------- backends: ChebBackend vs emu-sv / emu-mps

import logging  # noqa: E402

from emu_cheb import ChebBackend, ChebConfig  # noqa: E402
from emu_sv import SVBackend, SVConfig  # noqa: E402


def _stack(results, tag):
    return torch.stack([torch.as_tensor(v) for v in getattr(results, tag)]).cpu()


def compare_noiseless(case, tol, reference):
    """Occupations, correlations (absolute) and energy (relative to max(1, |E|)) of ChebBackend against emu-sv
    (krylov_tolerance 1e-12) or emu-mps (bond dimension 2^(n/2): exact up to TDVP's step error)."""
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
    error = max(float((_stack(cheb, t) - _stack(ref, t)).abs().max()) for t in ("occupation", "correlation_matrix"))
    energy = _stack(ref, "energy")
    error = max(error, float((_stack(cheb, "energy") - energy).abs().max()) / max(1.0, float(energy.abs().max())))
    return check(f"backend_vs_{reference}", case, error, tol, engine=backend.raw.stats["optimization"],
                 seconds=t_cheb, ref_seconds=t_ref)


@light
@pytest.mark.parametrize("case", sc.backend_cases("light") + sc.random_cases("light", "backend", DRAWS, SEED), ids=_ids)
def test_backend_vs_emu_sv(case):
    failures = compare_noiseless(case, 1e-8, "emu-sv")
    assert not failures, failures
```

- [ ] **Step 2: Run one case, then the family**

Run: `EMU_CHEB_STRESS=light .venv/bin/python -m pytest test/emu_cheb/test_stress.py -q -k "backend and xyz-tetrahedron4"`
Expected: passes.
Run: `EMU_CHEB_STRESS=light .venv/bin/python -m pytest test/emu_cheb/test_stress.py -q -k backend --durations=10`
Expected: ~236 passed in a few minutes. Likely weak spots: `single` on mw_global, `phase` with xyz, `neel` with `xy`,
`short` durations (2-5 dt steps).

- [ ] **Step 3: Commit (with the user's go-ahead)**

```bash
git add test/emu_cheb/test_stress.py
git commit -m "emu-cheb stress tests: light backend tier against emu-sv"
```

---

### Task 6: Full light run, triage, results file

**Files:**
- Create: `emu_cheb/notebooks/stress_results/light_cpu.jsonl` (written by the run)
- Modify: whatever a confirmed bug needs (separate commit per fix, each with a regression check already in the suite)

- [ ] **Step 1: Fresh full run**

```bash
rm -f emu_cheb/notebooks/stress_results/light_cpu.jsonl
EMU_CHEB_STRESS=light .venv/bin/python -m pytest test/emu_cheb/test_stress.py -q --durations=15 2>&1 | tail -30
```

Expected: all pass, ~15 minutes. Record the wall time.

- [ ] **Step 2: Triage every failure**

For each failing id: superpowers:systematic-debugging. Classify as (a) solver bug -> fix in the solver at the shared
root (grep every caller first), rerun that id, then the family; (b) reference limitation (e.g. emu-sv tolerance) ->
tolerance justified in a comment with the measured value; (c) case outside a documented limit -> expect the documented
error in the test. If the same failure resists 3 attempts, stop and ask the user.

- [ ] **Step 3: Existing suites still pass**

Run: `.venv/bin/python -m pytest test/emu_cheb -q`
Expected: all pass, stress tests skipped except the two always-on ones.

- [ ] **Step 4: Commit (with the user's go-ahead)**

```bash
git add emu_cheb/notebooks/stress_results/light_cpu.jsonl
git commit -m "emu-cheb stress tests: light tier results (CPU)"
```

---

### Task 7: Heavy tier tests and Slurm templates

**Files:**
- Modify: `test/emu_cheb/test_stress.py` (append)
- Create: `test/emu_cheb/cluster/run_stress_gpu.sh`, `test/emu_cheb/cluster/run_stress_cpu.sh`

**Interfaces:**
- Consumes: `compare_noiseless` (Task 5), `sc.noisy_backend_cases`, `sc.noise_model`, `sc.STOCHASTIC`,
  `sc.FRESNEL_SPECS`, `noisy_cheb.readout(P, p_false_pos, p_false_neg)`, `Solver.LINDBLAD`, `BitStrings`,
  `StateResult`.

- [ ] **Step 1: Append the heavy tests**

```python
# ---------------------------------------------------------------- heavy (pasqal-dgx)

from emu_cheb import BitStrings, StateResult  # noqa: E402
from emu_sv import Solver  # noqa: E402

MPS_DRIVES = ("typical", "shaped")


def _mps_ok(case):
    """emu-mps reference: N >= 10, no Heisenberg option and no StateVector initial state there, two drives (cost)."""
    return case.n >= 10 and case.model != "xyz" and case.initial == "ground" and case.drive in MPS_DRIVES + ("random",)


@heavy
@pytest.mark.parametrize("case", sc.backend_cases("heavy") + sc.random_cases("heavy", "backend", DRAWS, SEED), ids=_ids)
def test_backend_heavy(case):
    failures = compare_noiseless(case, 1e-7, "emu-sv")
    if _mps_ok(case):
        failures += compare_noiseless(case, 1e-6, "emu-mps")
    assert not failures, failures


def compare_noisy(case, reference, n_traj=2000, n_ref=200):
    """Trajectory mean of <n_i>(t) against emu-sv Lindblad (sampled noise: n_ref samples) or emu-mps (n_ref
    trajectories): |difference| <= 5 s sqrt(1/n_traj + 1/n_ref), s the largest per-trajectory spread (floor 0.05).
    spam_extreme: bitstring frequencies against readout(diag rho) too."""
    if case.noise == "fresnel" and not os.path.exists(sc.FRESNEL_SPECS):
        pytest.skip("FRESNEL_SPECS missing")
    seq, extra = sc.pulser_sequence(case)
    noise, fr = sc.noise_model(case), sorted({round(float(f), 6) for f in sc.fractions(case)})
    kw = dict(gpu=DEVICE == "cuda", log_level=logging.WARN, **extra)
    spam = case.noise == "spam_extreme"
    shots = 20
    cheb_obs = sc.observables(case, diagonal_only=True) + ([BitStrings(evaluation_times=[1.0], num_shots=shots)]
                                                           if spam else [])
    t0 = time.perf_counter()
    backend = ChebBackend(seq, config=ChebConfig(observables=cheb_obs, noise_model=noise, n_trajectories=n_traj, seed=1,
                                                 **kw))
    cheb = backend.run()
    seconds = time.perf_counter() - t0
    if reference == "emu-sv":
        n_ref = n_ref if case.noise in sc.STOCHASTIC else float("inf")  # pure Lindblad: exact
        ref_obs = sc.observables(case, diagonal_only=True) + ([StateResult(evaluation_times=[1.0])] if spam else [])
        ref = SVBackend(seq, config=SVConfig(observables=ref_obs, noise_model=noise, solver=Solver.LINDBLAD,
                                             n_trajectories=1 if n_ref == float("inf") else n_ref, **kw)).run()
    else:
        from emu_mps import MPSBackend, MPSConfig
        ref = MPSBackend(seq, config=MPSConfig(observables=sc.observables(case, diagonal_only=True), noise_model=noise,
                                               n_trajectories=n_ref, precision=1e-10, optimize_qubit_ordering=False,
                                               **kw)).run()
    spread = max(float(backend.raw.occupations.cpu().std(0).max()), 0.05)
    bound = 5 * spread * (1 / n_traj + 1 / n_ref) ** 0.5
    failures = check(f"noisy_backend_vs_{reference}", case, (_stack(cheb, "occupation") - _stack(ref, "occupation"))
                     .abs().max(), bound, n_traj=n_traj, n_ref=n_ref, seconds=seconds,
                     engine=backend.raw.stats["optimization"])
    if spam:
        rho = ref.state[-1].data.cpu()
        exact = noisy_cheb.readout(rho.diagonal().real.double(), 0.3, 0.2)
        counts = cheb.final_bitstrings
        freq = torch.tensor([counts.get(format(x, f"0{case.n}b"), 0) for x in range(2 ** case.n)],
                            dtype=torch.float64) / (n_traj * shots)
        failures += check("noisy_backend_bitstrings", case, (freq - exact).abs().max(),
                          5 * 0.5 / n_traj ** 0.5 + 5 * 0.5 / (n_traj * shots) ** 0.5)
    return failures


@heavy
@pytest.mark.parametrize("case", sc.noisy_backend_cases(), ids=_ids)
def test_noisy_backend_vs_emu_sv(case):
    failures = compare_noisy(case, "emu-sv")
    assert not failures, failures


@heavy
@pytest.mark.parametrize("noise", ["dephasing", "relaxation"])
def test_noisy_backend_vs_emu_mps(noise):
    case = sc.make_case("rydberg", "chain", 10, "typical", "typical", noise, durations=sc.PULSER_DURATIONS)
    failures = compare_noisy(case, "emu-mps")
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
        t0 = time.perf_counter()
        a = module.evolve(J, omega, delta, times, device="cpu", output="state", bounds=bounds)
        t_cpu, t0 = time.perf_counter() - t0, time.perf_counter()
        stats: dict = {}
        b = module.evolve(J, omega, delta, times, device="cuda", output="state", bounds=bounds, stats=stats).cpu()
        failures += check("quench_cuda_vs_cpu", case, (a - b).abs().max(), 1e-10, bounds=bounds, cpu_seconds=t_cpu,
                          seconds=time.perf_counter() - t0, matvecs=stats["matvecs"], half_width=stats["half_width"])
    assert not failures, failures


@heavy
@cuda_only
@pytest.mark.parametrize("case", sc.noisy_cases("heavy"), ids=_ids)
def test_noisy_cuda_vs_cpu(case):
    sd, fr = sc.sequence_data(case), sc.fractions(case)
    failures = []
    for name, engine in (("fast", noisy_cheb_fast), ("turbo", noisy_cheb_turbo)):
        a = engine.run_sequence_data([sd] * 16, fr, seed=2, device="cpu")
        b = engine.run_sequence_data([sd] * 16, fr, seed=2, device="cuda")
        failures += check(f"noisy_{name}_cuda_vs_cpu", case, (a.occupations.cpu() - b.occupations.cpu()).abs().max(),
                          1e-8)
    assert not failures, failures
```

- [ ] **Step 2: Smoke-test the heavy code paths locally on a tiny selection (CPU, small N only)**

Heavy cases are N >= 8: do not run them locally. Check that the module still imports and collects:
Run: `EMU_CHEB_STRESS=heavy .venv/bin/python -m pytest test/emu_cheb/test_stress.py --collect-only -q | tail -3`
Expected: several hundred tests collected, no errors.
Run the noisy-backend code path on its smallest case (tetrahedron, N = 4):
`EMU_CHEB_STRESS=heavy EMU_CHEB_STRESS_OUT=/tmp/emu_probe/heavy_smoke.jsonl .venv/bin/python -m pytest test/emu_cheb/test_stress.py -q -k "test_noisy_backend_vs_emu_sv and tetrahedron4 and (dephasing or spam_extreme or fresnel)"`
Expected: pass (fresnel: pass, or skipped if the spec file is missing).

- [ ] **Step 3: Slurm templates (same layout as `run_cheb_vs_mps.sh`)**

`test/emu_cheb/cluster/run_stress_gpu.sh`:

```bash
#!/bin/bash
# Template for pasqal-dgx (Slurm): adapt the /work/isokolov paths (venv, repo copy, FRESNEL spec).
# Heavy stress tier on one GPU: ChebBackend vs emu-sv / emu-mps (gpu=True) and cuda vs cpu. Light tier first (minutes):
# TIER=light sbatch test/emu_cheb/cluster/run_stress_gpu.sh
#SBATCH --job-name=cheb_stress_gpu
#SBATCH --partition=internal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_%x_%j.log
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader
module purge; module load devel/python/3.12.11
source /work/isokolov/heisenberg_cheb/.venv/bin/activate
cd /work/isokolov/emu_cheb_bench/emulators  # repo root (emu_cheb installed: pip install -e ci/emu_cheb)
export FRESNEL_SPECS=/work/isokolov/heisenberg_cheb/fresnel_specs.json OMP_NUM_THREADS=8
export EMU_CHEB_STRESS=${TIER:-heavy} EMU_CHEB_DEVICE=cuda
python -m pytest test/emu_cheb/test_stress.py -q --durations=30 ${K:+-k "$K"}  # K="quench" sbatch ... for one family
date
```

`test/emu_cheb/cluster/run_stress_cpu.sh`: identical except the header lines

```bash
#SBATCH --job-name=cheb_stress_cpu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
```

no `--gpus`, no `nvidia-smi`, and `EMU_CHEB_DEVICE=cpu`.

- [ ] **Step 4: Commit (with the user's go-ahead)**

```bash
git add test/emu_cheb/test_stress.py test/emu_cheb/cluster/run_stress_gpu.sh test/emu_cheb/cluster/run_stress_cpu.sh
git commit -m "emu-cheb stress tests: heavy tier (emu-sv, emu-mps, cuda vs cpu) and Slurm templates"
```

---

### Task 8: Results notebook

**Files:**
- Create: `emu_cheb/notebooks/stress_tests.ipynb` (built by a throwaway generator in `/tmp/emu_probe/`, then executed)
- Modify: `ci/emu_cheb/pyproject.toml` (`exclude` += `"emu_cheb/notebooks"`)

**Interfaces:**
- Consumes: `emu_cheb/notebooks/stress_results/*.jsonl` rows (keys from `check()` + `Case.summary()`), and
  `stress_cases` dicts for the coverage tables.

- [ ] **Step 0: Load the dataviz skill** (required before any chart code) and use its palette / mark rules in the cells
  below (replace the default colors; keep the chart types).

- [ ] **Step 1: Generator `/tmp/emu_probe/make_notebook.py`** writing the notebook with nbformat. Cells:

1. Markdown: title "emu_cheb stress tests"; what the suite is (two tiers, links to the spec and
   `test/emu_cheb/test_stress.py` as relative paths); how to produce results:
   `EMU_CHEB_STRESS=light python -m pytest test/emu_cheb/test_stress.py` locally, `sbatch
   test/emu_cheb/cluster/run_stress_{gpu,cpu}.sh` for heavy; results land in `stress_results/` next to this notebook.
2. Code: load.

```python
import json, pathlib, sys
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

HERE = pathlib.Path.cwd()
sys.path.insert(0, str(HERE.parents[1] / "test" / "emu_cheb"))
import stress_cases as sc

latest = {}
for f in sorted((HERE / "stress_results").glob("*.jsonl")):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        latest[(r["tier"], r["device"], r["check"], r.get("case"), r.get("bounds"))] = r  # last run of a check wins
rows = list(latest.values())
print(len(rows), "checks from", sorted({(r["tier"], r["device"]) for r in rows}))
```

3. Markdown + code: coverage tables, built from `sc.SHAPES`, `sc.DRIVES`, `sc.DURATIONS`, `sc.PULSER_DURATIONS`,
   `sc.NOISE` as markdown tables (`display(Markdown(...))`), with a "checks run" column counted from `rows` per
   shape / drive / duration / noise.
4. Code: register gallery: one small panel per shape at its light size (2D: scatter; 3D: `projection="3d"`), plus
   two random draws (`sc.random_positions`), title = shape id and N.
5. Code: summary table per (tier, device, check): checks, passed, worst error / tol, total seconds.
6. Code: error / tol per check, strip plot on a log axis, jittered points, a line at 1 (pass threshold), failures
   highlighted.
7. Code: quench heatmap, shape (rows) x drive (columns), cell = worst log10(error) over models, durations, bounds,
   annotated.
8. Code: series length: `matvecs` against `half_width * t_max` for `quench_vs_dense` rows, log-log, with the planner's
   estimate K = a + 11 a^(1/3) + 2 drawn as a line; MAX_SERIES_TERMS as a horizontal reference line.
9. Code: noisy z-scores (`noisy_turbo_vs_lindblad`) per noise channel, strip plot with the z = 5 line.
10. Code (runs only if heavy rows exist, else prints "no heavy results yet"): error against N per reference
    (`backend_vs_emu-sv`, `backend_vs_emu-mps`, noisy), and seconds of ChebBackend vs the reference against N; CPU vs
    GPU seconds for `quench_cuda_vs_cpu` against N.
11. Markdown: findings (series-length guard; any bug found in Task 6, with case id), limits (leakage elsewhere, GPU
    numbers pending until Task 9).

- [ ] **Step 2: Build and execute**

```bash
.venv/bin/python /tmp/emu_probe/make_notebook.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=emulators-venv \
    emu_cheb/notebooks/stress_tests.ipynb
```

Expected: executes without error; open it and look at every figure (Read the PNGs exported with
`jupyter nbconvert --to html` if needed): labels readable, threshold lines visible, no empty panels except the
heavy section before Task 9.

- [ ] **Step 3: Exclude the notebooks folder from the wheel**

In `ci/emu_cheb/pyproject.toml`: `exclude = ["emu_cheb/**/__pycache__", "emu_cheb/notebooks"]`.
Check: `cd ci/emu_cheb && ../../.venv/bin/python -m pip wheel . --no-deps -w /tmp/emu_probe/wheel -q && unzip -l /tmp/emu_probe/wheel/*.whl | grep -c notebooks`
Expected: `0`. (`uv`-managed venv: if pip is missing use `uv build --wheel -o /tmp/emu_probe/wheel ci/emu_cheb`.)

- [ ] **Step 4: Commit (with the user's go-ahead)**

```bash
git add emu_cheb/notebooks/stress_tests.ipynb ci/emu_cheb/pyproject.toml
git commit -m "emu-cheb: stress test results notebook"
```

---

### Task 9: Cluster run (pasqal-dgx) — needs the user's explicit go-ahead for ssh / sbatch

**Files:**
- Create: `emu_cheb/notebooks/stress_results/{light,heavy}_{cuda,cpu}.jsonl` (copied back from the cluster)

- [ ] **Step 1: Ask the user** to confirm the remote steps (repo sync to `/work/isokolov/emu_cheb_bench/emulators`,
  `pip install -e ci/emu_cheb` there, sbatch). Use the `pasqal-tools:cluster` skill for the commands.
- [ ] **Step 2: Light tier on GPU first** (`TIER=light sbatch test/emu_cheb/cluster/run_stress_gpu.sh`): minutes; fix
  anything GPU-only before the long jobs.
- [ ] **Step 3: Heavy tier** on GPU and CPU (`sbatch run_stress_gpu.sh`, `sbatch run_stress_cpu.sh`); monitor with
  `squeue` / `sacct`; triage failures as Task 6 Step 2.
- [ ] **Step 4: Copy the `.jsonl` files back**, re-execute the notebook (Task 8 Step 2), review the heavy section.
- [ ] **Step 5: Commit (with the user's go-ahead)**

```bash
git add emu_cheb/notebooks/stress_results emu_cheb/notebooks/stress_tests.ipynb
git commit -m "emu-cheb stress tests: heavy tier results (pasqal-dgx, CPU and GPU)"
```

---

### Task 10: Docs

**Files:**
- Modify: `emu_cheb/solvers/README.md` (validation section: one paragraph + the run commands), `test/emu_cheb`'s
  module docstrings already describe themselves.

- [ ] **Step 1:** In `emu_cheb/solvers/README.md`, under the validation section, add: the stress suite (two tiers, what
  each compares against, the commands, where results and the notebook live) and `MAX_SERIES_TERMS` in the list of
  errors `evolve` raises.
- [ ] **Step 2:** Update the project memory note (emu_cheb project) with the suite's location and status.
- [ ] **Step 3: Commit (with the user's go-ahead)**

```bash
git add emu_cheb/solvers/README.md
git commit -m "emu-cheb: document the stress suite and the series-length guard"
```
