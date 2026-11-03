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


def _lattice3d(n, s=S, nz=2):
    """The n sites of a 3 x 3 x nz lattice nearest the origin (ties in lattice order): the origin and its 3 axis
    neighbours first, so the register is 3D (not coplanar) from n = 4."""
    pts = _lattice(3, 3, nz, s)
    return pts[np.argsort(np.linalg.norm(pts, axis=1), kind="stable")][:n]


TETRAHEDRON = S / 8 ** 0.5 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.0]])
BIPYRAMID = np.array([[0, 0, 0], [S, 0, 0], [S / 2, S * 3 ** 0.5 / 2, 0],
                      [S / 2, S / (2 * 3 ** 0.5), S * (2 / 3) ** 0.5], [S / 2, S / (2 * 3 ** 0.5), -S * (2 / 3) ** 0.5]])

SHAPES = {  # name: (positions(n) in um, light sizes, heavy sizes)
    "single": (lambda n: np.zeros((1, 2)), (1,), ()),
    "pair_close": (lambda n: np.array([[0, 0], [4.0, 0]]), (2,), ()),
    "pair_far": (lambda n: np.array([[0, 0], [50.0, 0]]), (2,), ()),
    "chain": (_line, (4,), (10, 12, 16)),
    "ring": (_polygon, (5,), (10,)),
    "square": (lambda n: _lattice(*{4: (2, 2), 9: (3, 3), 12: (3, 4), 14: (2, 7), 16: (4, 4), 18: (3, 6),
                                  20: (4, 5)}[n]), (4,), (9, 12, 16)),
    "triangular": (_triangular, (3,), (10,)),
    "cluster_isolated": (lambda n: np.vstack([_triangular(n - 1, 4.5), [[80.0, 0]]]), (4,), (10,)),
    "close_dense": (lambda n: np.array([[0, 0], [2.5, 0], [1.25, 1.25 * 3 ** 0.5]]), (3,), ()),
    "tetrahedron": (lambda n: TETRAHEDRON, (4,), ()),
    "bipyramid": (lambda n: BIPYRAMID, (5,), ()),
    "stacked_lines": (lambda n: np.vstack([np.column_stack([_line(n // 2), np.full(n // 2, z)]) for z in (0, S)]),
                      (4,), (12,)),
    "cube": (lambda n: _lattice(*{8: (2, 2, 2), 12: (2, 2, 3)}[n]), (), (8, 12)),
    "lattice3d": (_lattice3d, (), ()),  # any n <= 18: the dense families' 3D register
    "stack3d": (lambda n: _lattice3d(n, nz=3), (), ()),  # n <= 27: the large-register family's 3D stack
    "random3d": (lambda n: random_positions(n, 3, seed=n), (), ()),  # seeded by n, atoms >= 4 um apart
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
# the raw engines' operators; "deph_relax" (the cost curve's noise) is raw only, so no pulser family iterates it
RAW_OPS = {**{k: ops for k, (ops, _) in NOISE.items()}, "deph_relax": _deph(0.5) + _relax(0.5)}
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
    """ChebBackend noisy (heavy tier), N <= 9 (emu-sv Lindblad): every noise on rydberg; dephasing and depolarizing on
    xy (emu-sv's XY mode refuses relaxation: NotImplementedError)."""
    out = []
    for i, ((shape, n), noise) in enumerate(itertools.product(
            (("tetrahedron", 4), ("ring", 7), ("cube", 8), ("square", 9)), [k for k in NOISE if k != "none"])):
        drive = ("typical", "shaped")[i % 2]
        out.append(make_case("rydberg", shape, n, drive, "typical", noise, durations=PULSER_DURATIONS))
        if noise in ("dephasing", "depolarizing"):
            out.append(make_case("xy", shape, n, drive, "typical", noise, durations=PULSER_DURATIONS))
    return out


# ---------------------------------------------------------------- dense families: exact references across size switches
# emu_cheb's size-dependent switches, each straddled by the dense families below: the Triton step kernels of the quench
# solvers on GPU for 2^n >= TILE = 256 (n 7 -> 8); turbo's single-launch small kernel for 32 <= 2^n <= SMALL_DIM = 4096
# (n 4 -> 5, 12 -> 13) and its SMALL_ELEMS path (outputs x 2^n); turbo's dense occupation matrix for n <= 16.

DENSE_SIZES = {"cpu": (4, 5, 7, 8, 10), "cuda": (4, 5, 7, 8, 12)}  # + two n = 13 cases on cuda
DENSE_DRIVES = ("typical", "shaped", "local", "phase", "piecewise")
DENSE_SHAPES = ("chain", "triangular", "lattice3d")  # 1D, 2D, 3D


def dense_backend_cases(device) -> list[Case]:
    """ChebBackend noiseless against piecewise-exact dense evolution (test_backend_vs_dense): DENSE_SIZES[device] x
    models x DENSE_DRIVES ("local": rydberg only, pulser's local channels), shape, duration and initial state rotating
    (ground + constant drive runs the quench solvers, the rest turbo). cuda: also n = 13 (8192 x 8192 expm, one per
    distinct H: constant pieces only), one quench-path and one turbo-path case."""
    combos = [(m, d) for m in ("rydberg", "xy", "xyz") for d in DENSE_DRIVES if d != "local" or m == "rydberg"]
    out = [make_case(model, DENSE_SHAPES[i % 3], n, drive, ("short", "typical", "long")[(i // 3) % 3],
                     initial=("ground", "neel")[(i // 2) % 2], durations=PULSER_DURATIONS)
           for i, (n, (model, drive)) in enumerate(itertools.product(DENSE_SIZES[device], combos))]
    if device == "cuda":
        out += [make_case("rydberg", "chain", 13, "typical", "typical", durations=PULSER_DURATIONS),
                make_case("xyz", "lattice3d", 13, "piecewise", "typical", initial="neel", durations=PULSER_DURATIONS)]
    return out


def quench_dense_cases() -> list[Case]:
    """Quench solvers against dense expm (heavy): every heavy quench case with n <= 10, chain 7 (n = 7 -> 8 straddles
    TILE) and cube 12 at the "typical" duration only (scipy expm of 4096 x 4096 per output time: ~10-40 s each)."""
    heavy = quench_cases("heavy")
    return ([make_case(model, "chain", 7, drive, duration)
             for model, drive, duration in itertools.product(("rydberg", "xyz"), QUENCH_DRIVES, DURATIONS)]
            + [c for c in heavy if c.n <= 10]
            + [c for c in heavy if c.shape == "cube" and c.n == 12 and c.duration == "typical"])


def noisy_heavy_cases(device) -> list[Case]:
    """Noisy engines (heavy): n in DENSE_SIZES["cpu"] (+ 12, 13 on cuda) x RAW_NOISE; model, shape and (drive,
    duration) rotate as in noisy_cases."""
    sizes = DENSE_SIZES["cpu"] + ((12, 13) if device == "cuda" else ())
    out = []
    for i, (n, noise) in enumerate(itertools.product(sizes, RAW_NOISE)):
        drive, duration = NOISY_COMBOS[i % 3]
        out.append(make_case(("rydberg", "xyz")[i % 2], DENSE_SHAPES[(i // 3) % 3], n, drive, duration, noise,
                             durations=PULSER_DURATIONS))
    return out


def noisy_dense_cases(tier) -> list[Case]:
    """Noisy ChebBackend against the exact Lindblad equation: every noise of fixed operators (not STOCHASTIC;
    spam_extreme from the ground state, its bitstrings against readout(diag rho)) on rydberg, dephasing and
    depolarizing on xy. light: chain 2, triangular 3, tetrahedron 4, bipyramid 5 (3D); heavy: tetrahedron 4,
    triangular 6."""
    registers = ((("chain", 2), ("triangular", 3), ("tetrahedron", 4), ("bipyramid", 5)) if tier == "light"
                 else (("tetrahedron", 4), ("triangular", 6)))
    noises = [k for k, (_, kwargs) in NOISE.items() if kwargs and k not in STOCHASTIC]
    out = []
    for i, ((shape, n), noise) in enumerate(itertools.product(registers, noises)):
        initial = "ground" if noise == "spam_extreme" else ("ground", "neel")[(i // 2) % 2]
        drive = ("typical", "shaped")[i % 2]
        out.append(make_case("rydberg", shape, n, drive, "typical", noise, initial, durations=PULSER_DURATIONS))
        if noise in ("dephasing", "depolarizing"):
            out.append(make_case("xy", shape, n, drive, "typical", noise, initial, durations=PULSER_DURATIONS))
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


# ---------------------------------------------------------------- large registers: beyond the dense range
# No exact reference above n ~ 13: each hyperparameter of the engines is moved once against its default (the answer
# must not depend on it), invariants are checked, and the cost is recorded from n = 8 to 24 (test_stress.py,
# test_large_*, test_cost_curve).

LARGE_SIZES = {"cpu": (14,), "cuda": (14, 16, 18, 20)}
LARGE_SHAPES = ("chain", "ring", "square", "stack3d", "random3d")  # 1D, symmetric ring and lattice, 3D, random 3D
# noise: (drive, duration). Relaxation and eff_noise (rho > 1: the SERIES_GROWTH cap binds on the long outputs) run
# 6 us; high_rate (~40 jumps / us / atom) 50 ns; dephasing (rho = 1) carries the shaped (piecewise) drive.
LARGE_NOISE = {"dephasing": ("piecewise", "typical"), "relaxation": ("typical", "long"),
               "high_rate": ("typical", "short"), "eff_noise": ("typical", "long")}
COST_SIZES = tuple(range(8, 25, 2))


def large_quench_cases(device) -> list[Case]:
    """Quench solvers beyond the dense range: LARGE_SIZES[device] x LARGE_SHAPES x models, constant global drive from
    the ground state; duration typical / long alternating (15 combinations per size: each gets both over the sizes)."""
    return [make_case(model, shape, n, "typical", ("typical", "long")[i % 2], durations=PULSER_DURATIONS)
            for i, (n, shape, model) in enumerate(itertools.product(LARGE_SIZES[device], LARGE_SHAPES,
                                                                    ("rydberg", "xy", "xyz")))]


def large_noisy_cases(device) -> list[Case]:
    """Noisy engines beyond the dense range: LARGE_SIZES[device] x LARGE_NOISE; model and shape rotate with the index.
    "xy" starts from the Neel state: from the ground state the uniform drive misses the XY-shifted magnon (<n> ~ 1e-3,
    no jump in 6 us at n = 8), so no jump-location knob would be exercised."""
    out = []
    for i, (n, noise) in enumerate(itertools.product(LARGE_SIZES[device], LARGE_NOISE)):
        model = ("rydberg", "xy", "xyz")[i % 3]
        out.append(make_case(model, LARGE_SHAPES[i % 5], n, *LARGE_NOISE[noise], noise,
                             "neel" if model == "xy" else "ground", durations=PULSER_DURATIONS))
    return out


def cost_cases() -> list[Case]:
    """Cost curve (cuda): rydberg chain, constant drive, 2 us, n in COST_SIZES; noiseless and dephasing + relaxation."""
    # cheap sizes first, n = 22, 24 last (time budget; an out-of-memory run at n = 24 becomes an exception row)
    return [make_case("rydberg", "chain", n, "typical", "typical", noise, durations=PULSER_DURATIONS)
            for n in sorted(COST_SIZES) for noise in ("none", "deph_relax")]


def symmetry_orbits(positions, tol=1e-6) -> list[list[int]]:
    """Orbits of the atoms under the register's point symmetries: the 48 signed axis permutations about the centroid
    (lattices, chains) and the rotation by 2 pi / n about z (rings), each kept only if it maps the register onto itself.
    Atoms of one orbit have equal <n_i> under a uniform drive and uniform noise from the ground state, as long as the
    couplings depend on distances only (the raw engines' J here)."""
    p = positions - positions.mean(0)
    p = np.pad(p, ((0, 0), (0, 3 - p.shape[1])))
    n = len(p)
    c, s = np.cos(2 * np.pi / n), np.sin(2 * np.pi / n)
    maps = [np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])]
    maps += [np.eye(3)[list(perm)] * np.array(signs)[:, None]
             for perm in itertools.permutations(range(3)) for signs in itertools.product((1, -1), repeat=3)]
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for M in maps:
        d = np.linalg.norm((p @ M.T)[:, None] - p[None], axis=-1)
        if d.min(1).max() < tol:  # an isometry of the register: atom i -> atom argmin
            for i, j in enumerate(d.argmin(1)):
                parent[root(i)] = root(int(j))
    orbits: dict = {}
    for i in range(n):
        orbits.setdefault(root(i), []).append(i)
    return list(orbits.values())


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
    return noisy_cheb._fake_sequence_data(case.n, omega, delta, 0.0, matrix, RAW_OPS[case.noise], kind,
                                          steps=steps, dt=dt, bad_atoms=bad)


def fractions(case) -> np.ndarray:
    return np.array([0.0]) if case.times[-1] == 0 else case.times / case.times[-1]


def pulser_sequence(case):
    """(Sequence on MockDevice, extra config kwargs): rydberg_global for "rydberg", mw_global for "xy" / "xyz";
    "local" (rydberg only): one rydberg_local channel per atom (MockDevice reuses channels) with the case's per-atom
    Omega_i, delta_i; "piecewise": four constant pulses on the 10 ns grid, U(1, 4) amplitude and U(-2, 2) detuning."""
    coords = {f"q{i}": p for i, p in enumerate(case.positions)}
    reg = pulser.Register3D(coords) if case.positions.shape[1] == 3 else pulser.Register(coords)
    seq = pulser.Sequence(reg, MockDevice)
    extra = {"heisenberg": XYZ} if case.model == "xyz" else {}
    duration = int(round(case.times[-1] * 1000))
    if case.drive == "local":
        if case.model != "rydberg":
            raise ValueError("local drives need the rydberg model (MockDevice has no local microwave channel)")
        for i, q in enumerate(coords):
            seq.declare_channel(f"ch{i}", "rydberg_local", initial_target=q)
            seq.add(pulser.Pulse.ConstantPulse(duration, float(case.omega[i]), float(case.delta[i]), 0.0), f"ch{i}")
        return seq, extra
    seq.declare_channel("ch", "rydberg_global" if case.model == "rydberg" else "mw_global")
    if case.drive == "shaped":
        seq.add(pulser.Pulse(pulser.BlackmanWaveform(duration, np.pi), pulser.RampWaveform(duration, -5.0, 5.0), 0.0),
                "ch")
    elif case.drive == "piecewise":
        rng = np.random.default_rng(case.n)
        for d in np.diff(np.round(np.linspace(0, duration, 5), -1)).astype(int):
            seq.add(pulser.Pulse.ConstantPulse(int(d), rng.uniform(1, 4), rng.uniform(-2, 2), 0.0), "ch")
    else:
        seq.add(pulser.Pulse.ConstantPulse(duration, float(case.omega[0]), float(case.delta[0]),
                                           0.7 if case.drive == "phase" else 0.0), "ch")
    return seq, extra


def observables(case, diagonal_only=False):
    # integer ns / duration: the same float as emu-base's grid point i dt / duration, so no extra target time lands
    # 1e-4 ns off the grid (rounding to 6 digits did: 0.3 / 0.84 -> 0.357143); repeated output times collapse
    duration = round(case.times[-1] * 1000)
    times = sorted({round(t * 1000) / duration for t in case.times})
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


def raw_initial_state(case):
    """initial_state of the raw noisy engines (bitstring, atom 0 first, 0 = eigenstates[0]: "g" / "u"): the basis
    state of initial_state(case), None for the ground state."""
    if case.initial == "ground":
        return None
    up = "1" if case.model == "rydberg" else "0"  # the Neel state's even atoms: "r" (bit 1) or "u" (bit 0)
    return "".join(up if i % 2 == 0 else str(1 - int(up)) for i in range(case.n))


def noise_model(case):
    if case.noise == "fresnel":
        return pulser.devices.Device.from_abstract_repr(open(FRESNEL_SPECS).read()).default_noise_model
    kwargs = NOISE[case.noise][1]
    return None if kwargs is None else pulser.NoiseModel(**kwargs)
