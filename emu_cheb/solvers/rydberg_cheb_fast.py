"""rydberg_cheb_fast: exact, batched quench dynamics of Rydberg-atom arrays on GPU, fast Chebyshev propagation.

Replacement for rydberg_cheb.evolve: same arguments, conventions and results to round-off (differences listed below),
faster on one A100-40GB (quench to 4 us, 19 output times, probabilities, R = 1): N = 12, 5x; N = 20, 10x (0.19 s);
N = 24, 9x (3.6 s); N = 26, 8x (21 s; 27 s for states); the 185 MUTAG graphs with N <= 27, 8.6x (335 s against
2891 s; bounds="lanczos": 11x, 262 s). N = 27: 4.5x (106 s, 3 series, output waiting on the host) against
rydberg_cheb called twice, PROVIDED the job has ~26 GB of free host memory (cgroup included) for the 20 GB output.
Without it the output stays on the GPU, with one series per output time (a warning is raised above 3 series), and one
call is SLOWER than rydberg_cheb (601 s against 483 s, N = 27 FM); split the times into two calls instead, as for
rydberg_cheb (10 + 9 times: 89 s, measured with no host memory). On Slurm, request it explicitly (e.g. --mem=48G for
N <= 27): the default job allocation is usually far smaller. Entry point: `evolve(J, omega, delta, times_us)`.
It evolves R independent Hamiltonians at once (each with its own J, Omega, delta: noise batches, parameter scans) of

    H = sum_i Omega_i / 2 X_i  -  sum_i delta_i n_i  +  sum_{i<j} J_ij n_i n_j        (rad/us; times in us)

from |0...0> (all atoms in the ground state) and returns the exact probabilities |psi(t)|^2 of the 2^n basis states
(atom 0 = most significant bit), or with output="state" the complex amplitudes psi(t) (global phase included).
`moments` turns probabilities into <n_i> and <n_i n_j>; `couplings` builds J = C6 / r^6 from positions.
J, Omega and delta must be real (complex inputs raise ValueError): the method below needs a real H. A laser phase phi_i
(term Omega_i / 2 (e^{i phi_i} |1><0|_i + h.c.)) is a diagonal gauge here: with U = exp(i sum_i phi_i n_i),
H_phi = U H U^dagger and U|0...0> = |0...0>, so psi_phi(t)[x] = e^{i sum_i phi_i x_i} psi(t)[x]; the caller applies that
factor to the amplitudes (probabilities are unchanged).

Matrix form. Basis |x>, x in [0, 2^n), x_i = bit n - 1 - i of x = 1 if atom i is excited (n_i |x> = x_i |x>, X_i flips
that bit: X_i |x> = |x XOR 2^(n-1-i)>). Then H = D + sum_i (Omega_i / 2) X_i with D = diag E(x),
E(x) = sum_{i<j} J_ij x_i x_j - sum_i delta_i x_i: every row has the diagonal E(x) and exactly n off-diagonal entries
Omega_i / 2, in the columns x XOR 2^(n-1-i). No matrix is stored: a matvec needs E (one vector per realization), the n
values Omega_i / 2 and n + 1 reads of the input per entry; the cost unit below ("matvec") is one such product.

Method (every change is exact in exact arithmetic; the Hamiltonian is CONSTANT, no pulse shape, no decoherence):
1. One real Chebyshev series for all output times. With H~ = (H - c) / w (spectrum mapped into [-1, 1]), H~ is real
   symmetric and |0...0> is real, so the vectors T_k = T_k(H~)|0...0> are real (float64) and
       psi(t) = e^{-i c t} sum_k c_k(t) T_k,    c_k(t) = (2 - [k = 0]) (-i)^k J_k(w t)    (Jacobi-Anger),
   where only the coefficients depend on t. The T_k pass through a ring buffer; every `block` steps one matrix product
   adds them to 2T real accumulators (Re, Im of every psi(t_j)). The series stops where |J_k(w t_max)| < 1e-16.
   Why: e^{-iHt} = e^{-ict} e^{-i (w t) H~}, and the Jacobi-Anger expansion e^{-i z x} = sum_k c_k T_k(x) (from
   e^{i z cos theta} = sum_k i^k J_k(z) e^{i k theta} with x = cos theta [2, sec. 9.1]) holds for every x in [-1, 1],
   hence for H~ through its eigenbasis; this is the Chebyshev propagator of Tal-Ezer and Kosloff [1] (see also [9]).
   T_k = T_k(H~)|0...0> follows from T_0 = |0...0>, T_1 = H~ T_0 and T_{k+1} = 2 H~ T_k - T_{k-1} [7]: one matvec per
   term. For k > w t, |J_k(w t)| decays faster than exponentially once k - w t exceeds a few (w t)^{1/3} [2, sec. 9.3],
   so K ~ w t_max + 11 (w t_max)^{1/3} terms (measured) reach 1e-16 and the tail sum_{k>=K} |c_k| ||T_k|| (with
   ||T_k|| <= 1, see the guard) is below float64 rounding.
2. One fused GPU kernel (Triton [8]) per step: T_{k+1} = 2 (d T_k + sum_i w_i X_i T_k) - T_{k-1}, one pass over memory.
   Without Triton (not installed, or failing at its first launch: a warning is raised), on CPU, or for n < 8, a torch
   implementation does the same arithmetic; on GPU it runs at ~0.6x the speed of rydberg_cheb (N = 12-16, measured).
3. Spectral interval: Gershgorin bounds by default (rigorous: diagonal -/+ sum_i |Omega_i| / 2, shared by the batch).
   bounds="lanczos" (opt-in) takes the extreme Ritz values of 60 Lanczos steps widened by 1 % of the half-width, which
   cuts the number of terms by 11-31 % (FM ~30 %, AFM ~12 %, measured N = 12-27), under the guard described below.
   H~ is then rebuilt from the raw diagonal with the final (c, w), so it is rounded once, as with Gershgorin.
   Gershgorin [4]: every eigenvalue lies in a disc centred on some E(x) of radius sum_{y != x} |H_xy| =
   sum_i |Omega_i| / 2 (the same for every row), hence in [min_x E - rad, max_x E + rad]; this costs one pass over E.
   Lanczos [5, 6]: the Ritz values (eigenvalues of the m x m tridiagonal matrix) are Rayleigh quotients of H~, so they
   lie inside [lambda_min, lambda_max] and the extreme ones converge first; they can only UNDER-estimate the interval,
   hence the margin and the guard. Cost: LANCZOS_STEPS matvecs (vs ~w t of the series) and three vectors (v, v_prev,
   u) plus temporaries. Since K ~ w t_max, the series' matvecs scale with w: a tighter interval saves in proportion.
The Bessel values J_k come from Miller's backward recurrence in long double (scipy.special.jv errs by up to 4e-14 at the
arguments w t ~ 1000-3000 of a long series); the global phase e^{-i c t} is also evaluated in long double.
Miller [2, sec. 9.12; 3]: J_k is the minimal solution of J_{k-1} + J_{k+1} = (2k / z) J_k [2, sec. 9.1], so the
recurrence run downwards from an arbitrary start far beyond k ~ z converges to a multiple of J_k (minimal upwards, hence
dominant downwards: the Y_k part of the start dies out), and the sum rule J_0 + 2 sum_{k>=1} J_2k = 1 [2, sec. 9.1]
fixes the multiple.

Guard of the Lanczos interval. For |x| <= 1, |T_k(x)| <= 1 [7], hence ||T_k|0...0>|| <= 1 for every k when the interval
contains every eigenvalue that |0...0> overlaps. An eigenvalue outside it (x = +/- cosh s) gives a component a cosh(k s)
(T_k(cosh s) = cosh(k s) [7], times (+/-1)^k) that grows with k; round-off seeds such components even when a = 0. Such a
component is not wrong in itself: the Jacobi-Anger series converges to e^{-i w t x} for every real x. Its errors are (i)
the truncated tail, of order |J_K| ||T_K|| ~ 1e-16 ||T_K||, (ii) the floating-point summation, of order eps sum_k |c_k|
||T_k|| with sum_k |c_k| = O(sqrt(w t)) ~ 1e2, and (iii) the propagation of the recurrence's own round-off: an error
seeded at step m is carried as U_{k-m-1}(x), amplified by up to ~1/sin(theta) inside the interval (x = cos theta) and
~1/sinh(s) just outside it, a term a valid interval shares near its edges. All three are those of a valid interval as
long as the computed ||T_k|| stay O(1). The guard measures ||T_k||^2 of every realization at the end of every block and
of the series, and rejects the interval if it exceeds 1 + GROWTH_TOL (1e-9). With a valid interval that cannot happen
(round-off <= 1e-13), so a rejection proves that the interval misses part of the spectrum reached by the computed
vectors, round-off included (possibly only sectors |0...0> does not overlap: the cost is a needless restart); the run
then restarts with Gershgorin bounds (stats["lanczos_rejected"]). When the guard is silent, the outside components grow
(essentially) monotonically in k, so the final check bounds them at every k: max_k ||T_k||^2 <= 2 + GROWTH_TOL and the
error stays that of a valid interval within a factor ~sqrt(2). Since T_k^2 = (1 + T_2k) / 2, ||T_k||^2 ~ 1/2 inside the
interval: the guard only sees outside components of squared norm ~0.5 or more, which the argument tolerates. This is an
argument, not a proof, checked numerically: intervals made too narrow on purpose (n = 8 in the tests; N = 12 with
weights 1e-5 and 1e-36 at the edge; N = 20-22 with |0...0> near the ground state, delta < 0, where every margin from -5
% to -0.01 % was rejected). The guard does not check that the interval contains the whole spectrum (it does not need
to). The 1 % margin is a choice, not a bound; it makes rejections rare and keeps term (iii) small: in the N = 20-22,
delta < 0 runs, probabilities moved by up to 2e-13 from the Gershgorin run with margins 0 and 0.1 % (guard silent), by
<= 6e-14 with 1 %. Do not lower LANCZOS_MARGIN.

Memory: float64 vectors of R 2^n entries ("vectors" below): the diagonal (1), 2T accumulators, a ring of 8-64 vectors,
the output (T vectors, 2T with output="state") and a few temporaries. The ring length trades memory for traffic: the
accumulators (2T vectors) are read and written once per flush, i.e. every block - 2 matvecs, instead of every matvec.
When the single series does not fit in the
budget (default MEMORY_FRACTION of the free GPU memory, on CPU HOST_FRACTION of the free host / cgroup memory, or
`memory_bytes`), the output times are split into segments,
each a series restarted from |0...0>, and, when the GPU cannot hold the output beside the series, the finished
segments wait in host memory (checked against the free host / cgroup memory) and the output is copied back at the end.
A cost model picks the split. The returned tensor always lives on `device` and must fit there on its own: N = 27 at 19
times fits for probabilities (20 GB) on a 40 GB A100, not for states (41 GB). stats reports the plan.

Accuracy (measured; t <= 4 us; dense checks at n <= 8 and t <= 2 us; one MUTAG graph per size, FM and AFM recipes,
R > 1 only at N <= 16; probabilities also on all 185 MUTAG graphs N <= 27, FM, R = 1): probabilities within 5e-15 of
dense matrix exponentials and within 8e-14 of rydberg_cheb.evolve (whose own |sum P - 1| reaches 3e-13 there, against
9e-15 here); amplitudes within 2e-14 of dense exponentials, within 2e-13 of rydberg_cheb raw and
6e-14 once the global phase of every (t, r) is aligned. The global phase is accurate to ~eps |c| t (~1e-13 rad at
|c t| ~ 1e3: rounded center, rescaling; raw gaps up to 1e-12 between the two bounds at N = 22, delta < 0, where |c| is
larger), as in rydberg_cheb, not better in general: against an extended-precision
reference (N = 12 and 16, FM) this code is at 7e-14 and 4e-14, rydberg_cheb at 5e-14 and 9e-14.
The run stops if max |sum_x P(x) - 1| exceeds norm_tol(K) = max(1e-12, eps K) (FloatingPointError); measured
<= 9e-15 at K ~ 1e3.

Differences from rydberg_cheb.evolve: keyword arguments bounds and memory_bytes; group_size accepted and ignored;
norm_tol(K) = max(1e-12, eps K) instead of 1e-10 (tighter for K < ~4.5e5: can raise where rydberg_cheb passes; looser
for K > ~4.5e5); MemoryError (output too large for the device) instead of torch.OutOfMemoryError; ValueError on
complex, non-finite or malformed inputs and on H proportional to the identity; more stats keys, and with
bounds="lanczos" or several segments "half_width" and "matvecs" describe the final interval and all segments; the result
is always contiguous on `device`.

Requires numpy, scipy, torch; triton (shipped with CUDA builds of torch) for the fast kernel. x86-64 Linux long double
(80-bit) or better is expected for the Bessel values and the global phase; with a float64 long double a warning is
raised (amplitudes then accurate to ~1e-13 only; stats["longdouble_eps"] records the precision used).
Author: Mathieu Garrigues (Pasqal). Self-check: python -m emu_cheb.solvers.rydberg_cheb_fast (dense matrix exponentials, 7 atoms, CPU).

References
[1] H. Tal-Ezer and R. Kosloff, "An accurate and efficient scheme for propagating the time dependent Schroedinger
    equation", J. Chem. Phys. 81, 3967 (1984).
[2] M. Abramowitz and I. A. Stegun (eds.), Handbook of Mathematical Functions, NBS Applied Mathematics Series 55 (1964),
    ch. 9: sec. 9.1 (recurrence, generating function and Jacobi-Anger expansions, sum rule), sec. 9.3 (large orders),
    sec. 9.12 (numerical methods: backward recurrence).
[3] W. Gautschi, "Computational aspects of three-term recurrence relations", SIAM Rev. 9, 24 (1967).
[4] R. A. Horn and C. R. Johnson, Matrix Analysis, 2nd ed., Cambridge University Press (2013), Thm 6.1.1 (Gershgorin).
[5] C. Lanczos, "An iteration method for the solution of the eigenvalue problem of linear differential and integral
    operators", J. Res. Natl. Bur. Stand. 45, 255 (1950).
[6] B. N. Parlett, The Symmetric Eigenvalue Problem, SIAM, Philadelphia (1998) (Lanczos in finite precision).
[7] L. N. Trefethen, Approximation Theory and Approximation Practice, SIAM, Philadelphia (2013) (Chebyshev polynomials,
    recurrence, |T_k| <= 1 on [-1, 1], growth outside).
[8] P. Tillet, H. T. Kung and D. Cox, "Triton: an intermediate language and compiler for tiled neural network
    computations", Proc. 3rd ACM SIGPLAN Int. Workshop on Machine Learning and Programming Languages (MAPL 2019), p. 10.
[9] A. Weisse, G. Wellein, A. Alvermann and H. Fehske, "The kernel polynomial method", Rev. Mod. Phys. 78, 275 (2006).
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import torch
from scipy.linalg import eigh_tridiagonal

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: torch implementation of the step
    triton = None

C6_RYD60 = 865723.02  # rad um^6 / us, Rydberg level 60 (public pulser AnalogDevice value)
# ~eps / 2: the dropped tail is below the rounding of a float64 amplitude of modulus <= 1.
BESSEL_TOL = 1e-16  # Chebyshev series truncated where |J_k(w t_max)| < BESSEL_TOL
MAX_SERIES_TERMS = 2_000_000  # one series' length cap (w t_max): beyond it the Bessel table (K x 2T float64) and K
# matvecs make a run of hours that is almost always a mistake (atoms far too close, wrong units); raise it to force.
NORM_TOL = 1e-12  # the run stops if max |sum_x P(x) - 1| exceeds norm_tol(K), at least this
# Valid interval: ||T_k||^2 <= 1 up to round-off (<= 1e-13), so 1e-9 never fires on round-off alone.
GROWTH_TOL = 1e-9  # guard: max ||T_k||^2 above 1 + GROWTH_TOL means the interval misses part of the spectrum
LANCZOS_STEPS, LANCZOS_MARGIN = 60, 0.01  # Lanczos steps; margin added on each side, relative to the Ritz half-width
MEMORY_FRACTION = 0.9  # share of the free GPU memory used by default
HOST_FRACTION = 0.8  # share of the free host memory the output may occupy while it waits there
USE_TRITON = triton is not None  # set to False to force the torch step (tests, or a broken Triton install)
# TILE divides dim = 2^n for n >= 8 (smaller registers use the torch step).
TILE, WARPS = 256, 8  # Triton: basis states and warps per program (within 2-7 % of the best setting, N = 14-26)
# Ring of `block` vectors: block - 2 new terms per flush (2 slots carry T_{k-1}, T_k over), so the accumulator traffic
# per step, 32 T_seg / (block - 2) bytes per amplitude (planner model), falls as 1 / block; the bounds cap its memory.
BLOCK_MIN, BLOCK_MAX = 8, 64  # ring-buffer length bounds
TEMP_VECTORS = 3  # temporaries: torch step (2), output conversion (<= 3)
# ~ HBM bandwidth (~1.5 TB/s, A100) over pageable host <-> device copies (~10 GB/s).
HOST_COPY_FACTOR = 150  # cost of one byte through PCIe (pageable) in bytes of GPU memory traffic (planner model)

if triton is not None:
    @triton.jit
    def _step_kernel(cur_ptr, prev_ptr, diag_ptr, w_ptr, out_ptr, dim, N_BITS: tl.constexpr,
                     RECURSION: tl.constexpr, BLOCK: tl.constexpr, TILES: tl.constexpr):
        """out = 2 H~ cur - prev (RECURSION) or H~ cur, for BLOCK basis states of one realization. H~ = diag +
        sum_i w_i X_i, atom i <-> bit N_BITS - 1 - i. Flat grid of R * TILES programs (TILES = dim / BLOCK): CUDA caps
        the second and third grid axes at 65535, which R or TILES alone may exceed."""
        # Program pid handles realization r = pid // TILES and the basis states offs of tile pid % TILES; the xor
        # partners offs ^ 2^b stay in [0, dim), i.e. inside realization r (partners of the low log2(BLOCK) bits lie in
        # the tile, the others in other tiles, read through the cache). Each out entry is written once: no atomics.
        pid = tl.program_id(0)
        r = pid // TILES
        offs = (pid % TILES) * BLOCK + tl.arange(0, BLOCK)
        # int64: r * dim exceeds 2^31 once R 2^n > 2^31 entries (offs < dim stays in int32).
        base = r.to(tl.int64) * dim
        # (H~ cur)[x] = d[x] cur[x] + sum_i w_i cur[x XOR 2^(N_BITS-1-i)], w_i = Omega_i / (2 w) (module docstring):
        # one read of d, n + 1 reads of cur, all in registers; the loop is unrolled at compile time (N_BITS constexpr).
        acc = tl.load(diag_ptr + base + offs) * tl.load(cur_ptr + base + offs)
        for i in tl.static_range(N_BITS):
            acc += tl.load(w_ptr + r * N_BITS + i) * tl.load(cur_ptr + base + (offs ^ (1 << (N_BITS - 1 - i))))
        # Chebyshev recurrence fused into the same pass: T_{k+1} = 2 H~ T_k - T_{k-1}, no temporary vector for H~ T_k.
        if RECURSION:
            acc = 2.0 * acc - tl.load(prev_ptr + base + offs)
        tl.store(out_ptr + base + offs, acc)


def norm_tol(n_terms: int) -> float:
    """Norm-check threshold of a K-term series: NORM_TOL, or eps K once that is larger (K > ~4500). Round-off of the
    float64 recurrence grows with K: with atoms 2.5 um apart and Omega ~ 1e-6 (K = 6.7e4, 2e5) the state is right to
    1e-12, but the second-order leak out of |0...0> is below eps per term and rounded away (|sum P - 1| = 1.7e-12,
    2.3e-12); measured <= 0.21 eps K over r = 2.5-6 um, delta = 0.1-10, Omega = 1e-8-1e-3 (n = 3)."""
    return max(NORM_TOL, float(np.finfo(np.float64).eps) * n_terms)


def evolve(J: np.ndarray, omega: np.ndarray, delta: np.ndarray, times_us: Sequence[float],
           device: str | torch.device = "cuda", group_size: int = 6, stats: dict | None = None,
           output: Literal["probabilities", "state"] | None = "probabilities",
           bounds: Literal["gershgorin", "lanczos"] = "gershgorin", memory_bytes: float | None = None,
           on_state=None) -> torch.Tensor:
    """Probabilities |psi_r(t)|^2 (or amplitudes psi_r(t)) of R quenches from |0...0>, at increasing times.

    Args:
        J: (R, n, n) couplings in rad/us, symmetric with zero diagonal (only the upper triangle is read).
        omega: (R, n) Rabi frequencies Omega_i in rad/us (any sign).
        delta: (R, n) detunings delta_i in rad/us.
        times_us: non-negative, non-decreasing output times in us (repeats and t = 0 allowed).
        device: "cuda" or "cpu".
        group_size: accepted for compatibility with rydberg_cheb.evolve and ignored (no dense blocks here).
        stats: optional dict, filled with "matvecs" (H applications of the series, all segments), "lanczos_matvecs",
            "half_width" and "center" (rad/us), "norm_dev" (max |sum P - 1|), "max_norm2" (max ||T_k||^2 checked),
            "bounds_used", "segments" (number of series), "block" (ring length), "output_on_host" (bool), "budget_bytes"
            (device memory the plan could use), "longdouble_eps", and, after a rejected Lanczos interval,
            "lanczos_rejected" (max ||T_k||^2 seen) and "rejected_matvecs" (work discarded).
        output: "probabilities" (default), "state", or None: nothing is stored or returned, only `on_state` sees psi(t_j)
            (observables reduced on the fly: memory for the series alone, no (T, R, 2^n) output).
        bounds: "gershgorin" (default, rigorous) or "lanczos" (tighter, guarded; see the module docstring).
        memory_bytes: bytes the solver may use on `device` beyond the Hamiltonian diagonal (default on GPU:
            MEMORY_FRACTION of the free memory; on CPU: HOST_FRACTION of the free host / cgroup memory, no limit if
            unknown).
        on_state: optional hook on_state(j, psi), called for every output index j with psi(t_j) (R, 2^n) complex128
            (exact global phase, read-only) while the series still holds it, whatever `output`: observables that
            need the amplitudes at a few times without returning them all (experimental/emu_cheb). After a rejected
            Lanczos interval it is called again for the rerun's times. None (default): the code path is unchanged.

    Returns:
        Tensor (T, R, 2^n) on `device`, contiguous, basis index with atom 0 as the most significant bit: float64
        probabilities |psi|^2, or complex128 amplitudes psi (exact global phase) with output="state"; None with
        output=None.

    Raises:
        ValueError on malformed, complex or non-finite inputs, on H proportional to the identity, and if one series
            would need more than MAX_SERIES_TERMS terms; MemoryError if
            the output alone does not fit in the budget (split the times);
        FloatingPointError if max |sum P - 1| > norm_tol(K) or the Chebyshev vectors grow with Gershgorin bounds.
    """
    times = np.asarray(times_us, float)
    if not (times.ndim == 1 and times.size and times[0] >= 0 and np.all(np.diff(times) >= 0)):
        raise ValueError("times_us must be non-negative and non-decreasing")
    if any(np.iscomplexobj(x) for x in (J, omega, delta)):
        raise ValueError("J, omega and delta must be real (laser phases: see the module docstring)")
    J, omega, delta = (np.asarray(x, float) for x in (J, omega, delta))
    if omega.ndim != 2 or delta.shape != omega.shape or J.shape != omega.shape + omega.shape[-1:]:
        raise ValueError("expected J (R, n, n), omega (R, n), delta (R, n)")
    if not (np.isfinite(J).all() and np.isfinite(omega).all() and np.isfinite(delta).all()):
        raise ValueError("J, omega and delta must be finite")
    if not np.allclose(J, np.swapaxes(J, -1, -2)):
        raise ValueError("J must be symmetric")
    if output not in ("probabilities", "state", None) or bounds not in ("gershgorin", "lanczos"):
        raise ValueError('output must be "probabilities", "state" or None, bounds "gershgorin" or "lanczos"')
    if output is None and on_state is None:
        raise ValueError("output=None returns nothing: pass on_state to read psi(t_j)")
    device = torch.device(device)
    if device.type == "cuda" and device.index is not None and device.index != torch.cuda.current_device():
        with torch.cuda.device(device):  # Triton launches on the current device, not on the tensors' device
            return evolve(J, omega, delta, times, device, group_size, stats, output, bounds, memory_bytes, on_state)
    n_real, n = omega.shape
    # dim: basis states per realization; rows: entries of a batched vector (R, 2^n), the planner's unit (x 8 bytes).
    dim, rows = 2 ** n, n_real * 2 ** n

    # Diagonal E(x) (same construction as rydberg_cheb) and Gershgorin bounds.
    J_t, omega_t, delta_t = (torch.as_tensor(x, device=device) for x in (J, omega, delta))
    diagonal = torch.empty(n_real, dim, dtype=torch.float64, device=device)
    _fill_diagonal(diagonal, J_t, delta_t)
    # Gershgorin [4]: row x of H_r has diagonal E_r(x) and off-diagonal entries Omega_i / 2 (one per atom), so every
    # eigenvalue of H_r lies in [min_x E_r - radius_r, max_x E_r + radius_r]. One interval for the whole batch (min and
    # max over r): one set of coefficients c_k(t) serves every realization, at the price of the widest w.
    radius = (0.5 * omega_t).abs().sum(1)
    e_min = float((diagonal.min(1).values - radius).min())
    e_max = float((diagonal.max(1).values + radius).max())
    center, half_width = 0.5 * (e_max + e_min), 0.5 * (e_max - e_min)
    # H~ = (H - c) / w maps [e_min, e_max] onto [-1, 1]: diagonal (E - c) / w, off-diagonal (Omega_i / 2) / w.
    if half_width == 0:
        raise ValueError("H is proportional to the identity (Omega = 0, constant diagonal): psi(t) = e^{-i c t}|0...0>")
    diagonal.sub_(center).div_(half_width)  # in place from here on: the scaled diagonal of H~
    scaled_omega = (0.5 * omega_t / half_width).contiguous()
    step = _make_step(diagonal, scaled_omega, n)

    lanczos_matvecs = 0
    if bounds == "lanczos":
        lo, hi, lanczos_matvecs = _lanczos_interval(step, n_real, dim, device)
        # [lo, hi] are in units of the Gershgorin H~. Ritz values lie inside the spectrum [6], so the interval is
        # widened (see LANCZOS_MARGIN in the module docstring) and the series guard checks it.
        margin = LANCZOS_MARGIN * 0.5 * (hi - lo)
        lo, hi = max(lo - margin, -1.0), min(hi + margin, 1.0)  # never wider than Gershgorin
        # Back to H units: [lo, hi] of H~ is [c + w lo, c + w hi] of H; its midpoint and half-length are the new (c, w).
        center, half_width = center + half_width * 0.5 * (hi + lo), half_width * 0.5 * (hi - lo)
        _fill_diagonal(diagonal, J_t, delta_t)  # rebuilt, in place (`step` keeps its pointers): H~ rounded once
        diagonal.sub_(center).div_(half_width)
        scaled_omega.copy_(0.5 * omega_t / half_width)

    # Output size in float64 vectors of R 2^n entries: complex128 amplitudes count twice.
    out_vectors = 0 if output is None else len(times) * (1 if output == "probabilities" else 2)
    if device.type == "cuda":
        one = torch.ones(1, 1, dtype=torch.float64, device=device)
        one.mm(one)  # creates the cuBLAS handle and workspace now: cublasCreate fails once the budget is taken
        del one
        torch.cuda.empty_cache()  # the construction's cached blocks (fragments) go back to the driver
    host_free = _host_free_bytes()  # None if unknown
    budget = memory_bytes
    if budget is None:
        if device.type == "cuda":
            budget = MEMORY_FRACTION * torch.cuda.mem_get_info(device)[0]
        else:
            budget = HOST_FRACTION * host_free if host_free is not None else float("inf")
    # Budgets in vectors (8 rows bytes each). The output may wait on the host only for a GPU run.
    host_vectors = HOST_FRACTION * host_free / (8 * rows) if device.type == "cuda" and host_free is not None else 0.0
    segments, block, on_host = _plan(times, half_width, budget / (8 * rows), out_vectors, host_vectors)
    if len(segments) > 3:
        warnings.warn(f"{len(segments)} series restarted from |0...0> (memory short: device budget {budget / 1e9:.3g} GB,"
                      f" output on host {on_host}): several times slower than one series; give the job more host "
                      "memory or split the output times", stacklevel=2)

    dtype = torch.float64 if output == "probabilities" else torch.complex128
    result, matvecs, max_norm2, norm_dev, max_terms = None, 0, 0.0, 0.0, 0
    for j0, j1 in segments:
        # Each segment is its own series from |0...0> at t = 0, with Bessel arguments alpha_j = w t_j.
        acc, n_terms, norm2 = _series(step, n_real, dim, half_width * times[j0:j1], block, device)
        # T_1 ... T_{K-1}: K - 1 applications of H~ (T_0 is the initial state).
        matvecs += n_terms - 1
        max_terms = max(max_terms, n_terms)
        if norm2 != norm2:  # NaN counts as growth
            max_norm2 = float("nan")
        else:
            max_norm2 = max(max_norm2, norm2)
        # Guard (module docstring): the interval misses part of the spectrum; the remaining segments are skipped.
        if not max_norm2 <= 1 + GROWTH_TOL:
            del acc
            break
        if result is None and output is not None:  # allocated after the first series (its ring is free by now)
            result = torch.empty(len(times), n_real, dim, dtype=dtype, device="cpu" if on_host else device)
        # acc columns are (Re, Im) interleaved per time, so (rows, T_seg, 2) is a zero-copy view and view_as_complex
        # reinterprets each (Re, Im) pair as one complex128 amplitude (the T_k are real: Re and Im are two real sums).
        z = acc.view(rows, j1 - j0, 2)  # (Re, Im) of sum_k c_k(t_j) T_k, without the phase e^{-i c t_j}
        psi = torch.view_as_complex(z)
        phases = _phases(center, times[j0:j1])
        for j in range(j1 - j0):
            # |e^{-i c t} z|^2 = |z|^2: probabilities do not need the global phase.
            p = z[:, j, 0].square().addcmul_(z[:, j, 1], z[:, j, 1])  # |psi|^2 as rydberg_cheb: re^2 + im^2
            # Unitarity check per realization: the exact psi(t) has norm 1, so |sum_x P(x) - 1| measures the accumulated
            # error of the series (truncation and round-off); NaN is mapped to inf so that the norm test fails.
            dev = float((p.view(n_real, dim).sum(1) - 1).abs().max())
            norm_dev = max(norm_dev, dev if dev == dev else float("inf"))
            if output is not None:
                target = result[j0 + j].view(rows)
                if output == "probabilities":
                    target.copy_(p)
                elif on_host:
                    target.copy_(psi[:, j] * phases[j])
                else:
                    torch.mul(psi[:, j], phases[j], out=target)
            del p
            if on_state is not None:  # opt-in hook: psi(t_j) of every realization, only while it is in `acc`
                on_state(j0 + j, (psi[:, j] * phases[j]).view(n_real, dim))
        del acc, z, psi

    # Rejected interval: with Gershgorin bounds growth cannot come from the interval (rigorous), so it is an error; with
    # Lanczos bounds, rerun everything with Gershgorin bounds (the work done so far is reported, not reused).
    if not max_norm2 <= 1 + GROWTH_TOL:
        if bounds == "gershgorin":
            raise FloatingPointError(f"Chebyshev vectors grew (max ||T_k||^2 = {max_norm2:.3e}) with Gershgorin bounds")
        del result, diagonal, scaled_omega, step
        rejected = {"lanczos_rejected": max_norm2, "rejected_matvecs": lanczos_matvecs + matvecs}
        out = evolve(J, omega, delta, times, device, group_size, stats, output, "gershgorin", memory_bytes, on_state)
        if stats is not None:
            stats.update(rejected)
        return out
    if on_host and result is not None:
        result = result.to(device)
    if stats is not None:
        stats.update(matvecs=matvecs, lanczos_matvecs=lanczos_matvecs, half_width=half_width, center=center,
                     norm_dev=norm_dev, max_norm2=max_norm2, bounds_used=bounds, segments=len(segments), block=block,
                     output_on_host=on_host, budget_bytes=budget, longdouble_eps=float(np.finfo(np.longdouble).eps))
    if norm_dev > norm_tol(max_terms):
        raise FloatingPointError(f"max |sum P - 1| = {norm_dev:.1e} > {norm_tol(max_terms):.1e}")
    return result


def moments(probabilities: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(<n_i> (..., n), <n_i n_j> (..., n, n)) from probabilities (..., 2^n) of `evolve` (one read of P, by GEMMs over
    slices of basis states; temporary of 2^min(n, 17) x n^2 values of P's dtype, 0.76 GB at n = 27 in float64)."""
    lead = probabilities.shape[:-1]
    P = probabilities.reshape(-1, 2 ** n)
    second = torch.zeros(P.shape[0], n * n, dtype=P.dtype, device=P.device)
    # <n_i n_j> = sum_x P(x) x_i x_j and x_i^2 = x_i, so <n_i> is the diagonal of the same matrix. With occ[x, i] = x_i
    # (bit n - 1 - i of x), sum over x of P[:, x] occ[x, i] occ[x, j] is one GEMM per slice of 2^17 basis states.
    shifts = n - 1 - torch.arange(n, device=P.device)
    chunk = 2 ** min(n, 17)
    for x0 in range(0, 2 ** n, chunk):
        occ = ((torch.arange(x0, x0 + chunk, device=P.device)[:, None] >> shifts) & 1).to(P.dtype)
        second.addmm_(P[:, x0:x0 + chunk], (occ[:, :, None] * occ[:, None, :]).view(chunk, n * n))
    second = second.view(*lead, n, n)
    return torch.diagonal(second, dim1=-2, dim2=-1).clone(), second


def couplings(positions: np.ndarray, c6: float = C6_RYD60) -> np.ndarray:
    """J_ij = C6 / r_ij^6 (rad/us) from positions (n, 2) or (n, 3) in um; zero diagonal."""
    positions = np.asarray(positions, float)
    r = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    with np.errstate(divide="ignore"):
        return np.where(r > 0, c6 / r ** 6, 0.0)


# ---------------------------------------------------------------- helpers of evolve

def _occupations(n: int, device: torch.device) -> list[torch.Tensor]:
    """n boolean vectors (2^n,): occupation of atom i in each basis state (atom 0 = most significant bit)."""
    index = torch.arange(2 ** n, device=device)
    # x_i = (x >> (n - 1 - i)) & 1: atom 0 is the most significant bit, so |0...0> is index 0 and |1...1> is 2^n - 1.
    return [((index >> (n - 1 - i)) & 1).bool() for i in range(n)]


def _fill_diagonal(diagonal: torch.Tensor, J: torch.Tensor, delta: torch.Tensor) -> None:
    """diagonal (R, 2^n) <- E(x) = sum_{i<j} J_ij x_i x_j - sum_i delta_i x_i, in place (same order as rydberg_cheb)."""
    n = delta.shape[1]
    occupied = _occupations(n, diagonal.device)
    diagonal.zero_()
    for i in range(n):
        # i:i + 1 keeps an (R, 1) column that broadcasts over the 2^n basis states; J[:, j, i] with j < i reads only the
        # upper triangle. The pair term J_ij x_i x_j is non-zero only where both bits are set.
        diagonal -= delta[:, i:i + 1] * occupied[i]
        for j in range(i):
            diagonal += J[:, j, i:i + 1] * (occupied[i] & occupied[j])


def _make_step(scaled_diagonal: torch.Tensor, scaled_omega: torch.Tensor, n: int):
    """step(cur, prev, out): out = 2 H~ cur - prev, or out = H~ cur if prev is None. Batches (R, 2^n), contiguous.
    The returned function reads scaled_diagonal and scaled_omega at call time (they may be rescaled in place)."""
    n_real, dim = scaled_diagonal.shape

    # Bit trick of torch_step: x = a 2^(n-i) + b 2^(n-1-i) + c, with a < 2^i (atoms 0..i-1), b = x_i, c < 2^(n-1-i), is
    # the index of shape (2^i, 2, 2^(n-1-i)); flipping the middle axis maps b to 1 - b, i.e. (X_i cur)[x] = cur[x XOR
    # 2^(n-1-i)]. y accumulates d cur + sum_i w_i X_i cur; y and the flipped copy are the step's 2 TEMP_VECTORS.
    def torch_step(cur, prev, out):  # X_i flips the axis of bit n - 1 - i
        y = scaled_diagonal * cur
        for i in range(n):
            y.addcmul_(scaled_omega[:, i:i + 1], cur.view(n_real, 2 ** i, 2, -1).flip(2).reshape(n_real, dim))
        if prev is None:
            out.copy_(y)
        else:
            torch.sub(y.mul_(2), prev, out=out)

    # The Triton grid needs dim to be a multiple of TILE (n >= 8); the kernel compiles per (n, RECURSION) at first use.
    if not (scaled_diagonal.is_cuda and dim >= TILE and USE_TRITON):
        return torch_step
    if triton is None:
        warnings.warn("triton unavailable: torch step on GPU, ~0.6x the speed of rydberg_cheb", stacklevel=3)
        return torch_step
    failed = False

    def step(cur, prev, out):
        nonlocal failed
        if not failed:
            try:
                # One program per (realization, tile). prev is a dummy pointer (never read) when RECURSION is False.
                _step_kernel[(n_real * (dim // TILE),)](cur, cur if prev is None else prev, scaled_diagonal,
                                                        scaled_omega, out, dim, N_BITS=n, RECURSION=prev is not None,
                                                        BLOCK=TILE, TILES=dim // TILE, num_warps=WARPS)
                return
            except Exception as error:  # first launches compile (C compiler, cache directory): fall back, do not crash
                warnings.warn(f"Triton kernel failed ({error!r}): torch step instead, ~0.6x the speed of rydberg_cheb",
                              stacklevel=2)
                failed = True
        torch_step(cur, prev, out)
    return step


def _lanczos_interval(step, n_real: int, dim: int, device: torch.device) -> tuple[float, float, int]:
    """[min, max] over r of the extreme Ritz values of H~_r (random start, LANCZOS_STEPS steps, no reorthogonalisation)
    and the number of H applications. Ritz values lie inside the spectrum: the caller widens the interval and the series
    guard rejects it if it misses part of the spectrum seen by |0...0>."""
    # Random start (fixed seed: reproducible bounds): it overlaps every eigenvector almost surely, so the extreme Ritz
    # values approach the extreme eigenvalues of all of H~, not only of the sector |0...0> reaches.
    gen = torch.Generator(device=device).manual_seed(0)
    v = torch.randn(n_real, dim, dtype=torch.float64, device=device, generator=gen)
    v /= v.norm(dim=1, keepdim=True)
    v_prev, u = torch.zeros_like(v), torch.empty_like(v)
    beta = torch.zeros(n_real, 1, dtype=torch.float64, device=device)
    alphas, betas = [], []
    # Lanczos [5]: beta_j v_{j+1} = H~ v_j - alpha_j v_j - beta_{j-1} v_{j-1}, alpha_j = <v_j, H~ v_j>, batched over r.
    # alpha is taken after subtracting beta v_prev (the modified Gram-Schmidt form, the stable variant [6]). No
    # reorthogonalisation: lost orthogonality duplicates converged Ritz values, which stay inside the spectrum up to
    # round-off; only the extremes are used here.
    for _ in range(min(LANCZOS_STEPS, dim)):
        step(v, None, u)
        u -= beta * v_prev
        a = torch.linalg.vecdot(u, v).unsqueeze(1)
        u -= a * v
        beta = u.norm(dim=1, keepdim=True)
        alphas.append(a)
        betas.append(beta)
        # beta_j = 0: span(v_1..v_j) is invariant under H~, the Ritz values are exact eigenvalues (1e-12 is relative:
        # ||H~|| <= 1). The test uses the smallest beta of the batch, so every realization stops at that step.
        if float(beta.min()) < 1e-12:  # invariant subspace: the Ritz values are eigenvalues
            break
        v_prev, v = v, u / beta
    a = torch.cat(alphas, 1).cpu().numpy()
    b = torch.cat(betas, 1).cpu().numpy()
    # The m x m tridiagonal T_m has diagonal alpha_1..alpha_m and off-diagonal beta_1..beta_{m-1} (beta_m couples to
    # v_{m+1}, outside the Krylov space); its eigenvalues, sorted ascending, are the Ritz values.
    ritz = [eigh_tridiagonal(a[r], b[r, :-1], eigvals_only=True) for r in range(n_real)]
    return min(e[0] for e in ritz), max(e[-1] for e in ritz), len(alphas)


def _bessel(alphas: np.ndarray, rho: float = 1.0) -> np.ndarray:
    """(K, T) J_k(alpha_j), k < K, cut where max_j |J_k(alpha_j)| rho^k < BESSEL_TOL (K >= 2), by Miller's backward
    recurrence in long double normalised by J_0 + 2 sum_k J_2k = 1. rho > 1: Chebyshev series of a non-Hermitian
    matrix whose numerical range lies in the ellipse of foci +/-1 and parameter rho (|T_k| <= rho^k there)."""
    a_max = float(np.max(alphas))
    # J_k(a) ~ (2 / a)^{1/3} Ai((2 / a)^{1/3} (k - a)) near k ~ a [2, sec. 9.3]: past the turning point k = a it decays
    # like an Airy tail on the scale a^{1/3}: k - a = 40 (a^{1/3} + 1) is far below 1e-16 (the cut is at ~11 a^{1/3}).
    k_max = int(a_max + 40 * (a_max ** (1 / 3) + 1)) + 10  # beyond the cut (rydberg_cheb's search range)
    while True:
        out = _bessel_upto(alphas, k_max)
        weight = rho ** np.arange(k_max + 1.0)
        if rho == 1 or (np.abs(out[-1]) * weight[-1]).max() < BESSEL_TOL:
            break
        k_max = int(1.3 * k_max) + 10  # rho > 1: the weighted tail decays later
    # Cut after the LAST k above the tolerance for any time: for k < a, J_k(a) oscillates and has zeros, so the first
    # small value is not the start of the tail. K >= 2 because _series always forms T_0 and T_1.
    above = np.nonzero(np.abs(out).max(1) * weight > BESSEL_TOL)[0]
    return out[:max(int(above[-1]) + 1 if above.size else 0, 2)]


def _bessel_upto(alphas: np.ndarray, k_max: int) -> np.ndarray:
    """(k_max + 1, T) J_k(alpha_j) for k <= k_max (Miller's backward recurrence, see _bessel)."""
    a_all = np.asarray(alphas, np.longdouble)
    a_max = float(a_all.max())
    out = np.zeros((k_max + 1, len(a_all)))
    # The recurrence below divides by a, so a = 0 (t = 0) is set directly.
    out[0, a_all == 0] = 1.0  # J_k(0) = [k = 0]
    a = a_all[a_all > 0]
    if a.size:
        info = np.finfo(np.longdouble)
        if info.eps > 1e-18:
            warnings.warn("long double is float64 here: Bessel coefficients accurate to ~4e-14 and global phase to "
                          "~1e-13 only (amplitudes ~1e-13)", stacklevel=3)
        # The backward recurrence grows by ~2k / a per step for k > a: values are rescaled at sqrt(max), leaving
        # room for one more step before overflow.
        big = np.sqrt(info.max)
        # Miller [2, sec. 9.12; 3]: start far above k_max with (j_{start+1}, j_start) = (0, 1). The result is
        # proportional to J_k Y_{start+1} - Y_k J_{start+1}, so J_k has relative error (J_{start+1} / Y_{start+1})
        # (Y_k / J_k): negligible for k <= k_max, since J_{start+1} / Y_{start+1} is deep in the Airy tail.
        start = k_max + 60 + int(20 * (a_max ** (1 / 3) + 1))
        j = np.zeros((start + 2, a.size), np.longdouble)
        j[start] = 1
        for k in range(start, 0, -1):
            # J_{k-1}(a) = (2k / a) J_k(a) - J_{k+1}(a) [2, sec. 9.1], run downwards (stable for the minimal J_k).
            j[k - 1] = (2 * k / a) * j[k] - j[k + 1]
            over = np.abs(j[k - 1]) > big
            # The recurrence is linear and homogeneous: scaling all values of a column already computed (rows k - 1 and
            # above) by 1 / big leaves the final normalised J_k unchanged; tiny high-k values may underflow, harmlessly.
            if over.any():  # rescale before overflow
                j[k - 1:, over] /= big
        # Normalisation by the sum rule 1 = J_0(a) + 2 sum_{k>=1} J_2k(a) [2, sec. 9.1]; then rounded once to float64.
        j /= j[0] + 2 * j[2::2].sum(0)
        out[:, a_all > 0] = j[:k_max + 1].astype(float)
    return out


def _coefficients(alphas: np.ndarray, rho: float = 1.0) -> np.ndarray:
    """(K, 2T): columns (Re, Im) of c_k(t_j) = (2 - [k = 0]) (-i)^k J_k(alpha_j) (rho: see _bessel)."""
    bessel = _bessel(alphas, rho)
    k = np.arange(len(bessel))
    # (-i)^k by table lookup on k mod 4 (1, -i, -1, i): exact, unlike a complex power. Each c_k is then purely real or
    # purely imaginary, and the (Re, Im) columns interleaved per time match the accumulator layout read by evolve.
    c = np.where(k == 0, 1.0, 2.0)[:, None] * np.array([1, -1j, -1, 1j])[k % 4][:, None] * bessel
    return np.stack([c.real, c.imag], -1).reshape(len(bessel), 2 * len(alphas))


def _phases(center: float, times: np.ndarray) -> list[complex]:
    """e^{-i c t} with c t evaluated in long double (|c t| reaches ~1e3 rad: float64 would lose ~1e-13)."""
    # c t is formed and reduced in long double, then cos and sin rounded once to float64.
    angle = np.longdouble(center) * np.asarray(times, np.longdouble)
    return [complex(float(np.cos(x)), -float(np.sin(x))) for x in angle]


def _series(step, n_real: int, dim: int, alphas: np.ndarray, block: int,
            device: torch.device, start: torch.Tensor | None = None) -> tuple[torch.Tensor, int, float]:
    """Accumulators (R 2^n, 2T) of sum_k c_k(t_j) T_k (Re, Im interleaved), number of terms K, and the largest
    ||T_k||^2 checked (end of every block and last vector; stops early above 1 + GROWTH_TOL). T_0 = start (real,
    (R, 2^n), norm <= 1 for the guard), default |0...0>."""
    # Cost: K - 1 matvecs (K ~ w t_max + 11 (w t_max)^{1/3}) and ceil((K - 2) / (block - 2)) GEMM flushes; memory: the
    # ring (block vectors) and acc (2T vectors), plus K x 2T coefficients on the device.
    coef = torch.as_tensor(_coefficients(alphas), device=device)
    n_terms = coef.shape[0]
    acc = torch.zeros(n_real * dim, coef.shape[1], dtype=torch.float64, device=device)
    block = min(block, n_terms)  # short series: smaller ring
    # Ring layout: slot i holds T_{k0 + i}; slots < done are already in acc. A flush adds slots [done, upto) with
    # coefficient rows [k0 + done, k0 + upto), then the last two slots (needed by the three-term recurrence) move to
    # slots 0 and 1, k0 advances by block - 2 and done = 2, so each T_k enters acc exactly once.
    ring = torch.empty(block, n_real, dim, dtype=torch.float64, device=device)  # ring[i] = T_{k0 + i}
    if start is None:
        ring[0].zero_()
        # Basis index 0 is |0...0> (every bit 0): T_0 = e_0 in each realization, real and of norm 1.
        ring[0, :, 0] = 1.0  # T_0 = |0...0>
    else:
        ring[0].copy_(start)
    step(ring[0], None, ring[1])  # T_1 = H~ T_0
    k0, done, i, norm2 = 0, 0, 2, 0.0

    def flush(upto):
        nonlocal norm2
        # acc[x, (j, Re/Im)] += sum_k T_k[x] c_k(t_j): one GEMM of inner dimension upto - done, which reads and writes
        # acc once per flush instead of once per term. T_k and the (Re, Im) coefficient columns are real: one real GEMM.
        acc.addmm_(ring[done:upto].view(upto - done, -1).T, coef[k0 + done:k0 + upto])
        # Guard: ||T_k||^2 of the last vector of the flush, per realization (max over r); NaN propagates as growth.
        g = float(torch.linalg.vector_norm(ring[upto - 1], dim=-1).square().max())
        norm2 = max(norm2, g) if g == g else float("nan")

    while k0 + i < n_terms:
        if i == block:
            flush(block)
            if not norm2 <= 1 + GROWTH_TOL:
                break
            # Keep T_{k-1}, T_k for the recurrence (2 vector copies per flush, the price of a contiguous ring).
            ring[0].copy_(ring[block - 2])
            ring[1].copy_(ring[block - 1])
            k0, done, i = k0 + block - 2, 2, 2
            continue
        # T_{k0+i} = 2 H~ T_{k0+i-1} - T_{k0+i-2}: one fused matvec.
        step(ring[i - 1], ring[i - 2], ring[i])
        i += 1
    # while ... else: the else branch runs only if the loop ended without `break` (series complete, guard silent); it
    # adds the partial last block (slots [done, n_terms - k0)) and checks the last vector T_{K-1}.
    else:
        flush(min(i, n_terms - k0))
    del ring
    return acc, n_terms, norm2


def _plan(times: np.ndarray, half_width: float, budget: float, out_vectors: int,
          host_vectors: float) -> tuple[list[tuple[int, int]], int, bool]:
    """(segments [(j0, j1)], ring length, output waits on the host) minimising a memory-traffic model.

    Units: float64 vectors of R 2^n entries (budget: on the device, beyond the diagonal; host_vectors: on the host).
    A segment of the times [j0, j1) is one series from |0...0> to t_{j1 - 1} with 2 (j1 - j0) accumulators. Model of the
    traffic per amplitude: steps x (40 + 32 T_seg / (block - 2)) bytes (step kernel and diagonal; accumulator update
    every block - 2 steps), plus the round trip of the output through PCIe if it waits on the host.
    ponytail: equal-count segments, restarted from |0...0>; restarting from the complex state needs two real series.
    """
    # Every segment's series runs to its last time: the longest is the one ending at t_max. Refuse it here, before the
    # Bessel table and the matvecs (both proportional to K) are spent; K estimated as below.
    alpha_max = half_width * float(times[-1])
    if alpha_max + 11 * np.cbrt(alpha_max) + 2 > MAX_SERIES_TERMS:
        raise ValueError(
            f"w t_max = {alpha_max:.3g} (half-width {half_width:.3g} rad/us x t_max {times[-1]:.3g} us) needs about "
            f"{alpha_max:.3g} Chebyshev terms, above MAX_SERIES_TERMS = {MAX_SERIES_TERMS}: check the couplings "
            "(atoms too close?) or shorten the evolution; raise rydberg_cheb_fast.MAX_SERIES_TERMS to force")
    T = len(times)
    best = None
    for n_seg in range(1, T + 1):
        segments = [(int(s[0]), int(s[-1]) + 1) for s in np.array_split(np.arange(T), n_seg)]
        t_seg = max(j1 - j0 for j0, j1 in segments)
        # Each segment restarts from |0...0> at t = 0, so its series length is set by its LAST time; K per segment is
        # estimated as alpha + 11 alpha^{1/3} + 2, the measured length of the BESSEL_TOL cut.
        alphas = half_width * times[[j1 - 1 for _, j1 in segments]]
        steps = float(np.sum(alphas + 11 * np.cbrt(alphas) + 2))
        for on_host in (False, True):
            if on_host and out_vectors > host_vectors:
                continue
            # Memory while a series runs: ring + 2 t_seg accumulators + temporaries, plus the device output once a
            # previous segment has filled part of it (n_seg > 1; with one segment the output is allocated after the ring
            # is freed). The ring gets what is left, up to BLOCK_MAX.
            work = budget - TEMP_VECTORS - (out_vectors if n_seg > 1 and not on_host else 0)
            block = int(min(BLOCK_MAX, work - 2 * t_seg))
            # When acc is converted, acc, temporaries and the device output coexist (the ring is freed); the output must
            # also fit on its own, since it is returned on the device.
            final = 2 * t_seg + TEMP_VECTORS + (out_vectors if not on_host else 0)  # conversion of the last segment
            if block < BLOCK_MIN or final > budget or out_vectors > budget:
                continue
            # Bytes per amplitude: 40 per step (step kernel: cur, prev, diagonal, out, plus partner reads), 32 t_seg per
            # flush (read + write of 2 t_seg float64 accumulators) every block - 2 steps, and 8 + 8 bytes per output
            # vector entry through PCIe (down and up) weighted by HOST_COPY_FACTOR.
            cost = steps * (40 + 32 * t_seg / (block - 2)) + (16 * HOST_COPY_FACTOR * out_vectors if on_host else 0)
            if best is None or cost < best[0]:
                best = (cost, segments, block, on_host)
    if best is None:
        raise MemoryError(f"{out_vectors} output vectors and the series do not fit in {budget:.1f} vectors of the "
                          "device budget: split the output times")
    return best[1], best[2], best[3]


def _host_free_bytes() -> float | None:
    """Free host memory: MemAvailable, capped by the memory cgroup (v1 or v2, every ancestor) of this process; None if
    unknown (no /proc/meminfo)."""
    try:
        meminfo = Path("/proc/meminfo").read_text().split()
        free = float(meminfo[meminfo.index("MemAvailable:") + 1]) * 1024
    except (OSError, ValueError):
        return None
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return free
    for line in lines:
        # /proc/self/cgroup lines: "0::/path" (cgroup v2, unified) or "N:memory,...:/path" (v1, memory controller).
        _, controllers, path = line.split(":", 2)
        if controllers == "":
            root, limit_file, usage_file = Path("/sys/fs/cgroup"), "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            root = Path("/sys/fs/cgroup/memory")
            limit_file, usage_file = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        parts = [p for p in path.split("/") if p]
        # A limit may be set on any ancestor (Slurm sets it on the job or step cgroup): take the tightest one.
        for depth in range(len(parts), -1, -1):
            folder = root.joinpath(*parts[:depth])
            try:
                limit = (folder / limit_file).read_text().strip()
                usage = float((folder / usage_file).read_text())
            except (OSError, ValueError):
                continue
            # "max" (v2) and ~2^63 rounded to pages (v1) both mean no limit.
            if limit != "max" and float(limit) < 2 ** 60:
                free = min(free, float(limit) - usage)
    return max(free, 0.0)


# ---------------------------------------------------------------- self-check

def _dense_reference(J: np.ndarray, omega: np.ndarray, delta: np.ndarray, times_us: Sequence[float]) -> np.ndarray:
    """psi(t) by dense matrix exponentials of the full 2^n x 2^n Hamiltonian (independent check, small n only)."""
    from scipy.linalg import expm
    n = len(omega)
    index = np.arange(2 ** n)
    occ = (index[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    # occ[x, i] = x_i; E(x) = occ^T triu(J) occ - occ . delta, and X_a couples x to x XOR 2^(n-1-a): the same matrix as
    # in the module docstring, built explicitly and exponentiated densely (independent of the series and the bit trick).
    H = np.diag(np.einsum("ki,ij,kj->k", occ, np.triu(J, 1), occ) - occ @ delta).astype(complex)
    for a in range(n):
        H[index, index ^ (1 << (n - 1 - a))] += omega[a] / 2
    psi0 = np.zeros(2 ** n, complex)
    psi0[0] = 1
    return np.array([expm(-1j * H * t) @ psi0 for t in times_us])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, n_real, times = 7, 3, np.array([0.0, 0.2, 0.715, 0.715, 1.536])
    positions = np.column_stack([np.arange(n) * 6.0, rng.normal(0, 0.5, n)])
    J0 = couplings(positions)
    J = np.stack([couplings(positions + rng.normal(0, 0.1, positions.shape)) for _ in range(n_real)])
    omega, delta = rng.uniform(-1, 1, (n_real, n)) * 0.3 * J0.max(), rng.uniform(-5, 5, (n_real, n))
    reference = np.stack([_dense_reference(J[r], omega[r], delta[r], times) for r in range(n_real)], 1)
    for kwargs in ({}, {"bounds": "lanczos"}, {"memory_bytes": 8 * n_real * 2 ** n * 19}):  # 19 vectors: 5 segments
        stats: dict = {}
        P = evolve(J, omega, delta, times, device="cpu", stats=stats, **kwargs).numpy()
        psi = evolve(J, omega, delta, times, device="cpu", output="state", bounds=kwargs.get("bounds", "gershgorin"))
        psi = psi.numpy()
        error, error_state = np.abs(P - np.abs(reference) ** 2).max(), np.abs(psi - reference).max()
        print(kwargs, f"max |P - dense expm| = {error:.1e}; max |psi - dense expm| = {error_state:.1e};",
              {k: stats[k] for k in ("matvecs", "segments", "norm_dev", "bounds_used")})
        assert error < 1e-12 and error_state < 1e-12, (kwargs, error, error_state)
    print("self-check OK")
