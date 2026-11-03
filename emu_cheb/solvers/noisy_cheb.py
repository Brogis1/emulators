"""noisy_cheb: exact quantum-trajectory emulation of pulser sequences with emu-mps' noise models, Chebyshev propagation.

It consumes the SequenceData that emu-base's PulserData produces for emu-mps (one per trajectory: drive samples,
interaction matrix, bad atoms, Lindblad operators), so every pulser noise channel arrives exactly as in emu-mps:
shot-to-shot noise (amplitude, laser waist, detuning, high-frequency detuning, Doppler, register, SPAM state
preparation) is already sampled into each SequenceData; Lindblad noise (dephasing, depolarizing, relaxation, eff_noise,
leakage) comes as local operators L_k; readout errors (SPAM p_false_pos / p_false_neg) are a classical channel on the
probabilities (`readout`), as emu-mps applies them when sampling bitstrings.

Hamiltonian (emu-mps conventions, local basis index 0 = ground / "u", atom 0 = most significant bit):
    H = sum_i Omega_i / 2 (cos phi_i X_i + sin phi_i Y_i) - sum_i delta_i n_i + sum_k sum_{i<j} M_k[i,j] O_k(i) O_k(j)
with (M, O) = (J, n) for Rydberg, (C3, sqrt(2) X/2), (C3, sqrt(2) Y/2), (C6, |0><0|) for XY, and (Jxx, X), (Jyy, Y),
(Jzz, Z) for a 3 x n x n Heisenberg stack. Omega, delta, phi are piecewise constant on the SequenceData time grid.
Units: rad/us for Omega, delta, M; ns for sequence times, us inside the series (w t is then dimensionless).

Method (Monte Carlo wave function, as emu-mps, without time step or truncation error):
1. Between jumps psi evolves under H_eff = H - i G, G = 1/2 sum_i sum_k L_k(i)^dag L_k(i), and jumps when
   ||psi(t)||^2 reaches a uniform random threshold r; the jump (qubit i, operator k) is drawn with weight
   ||L_k(i) psi||^2, then psi is normalised and a new r drawn.
   Why this is exact: d||psi||^2/dt = -2 <psi|G|psi> = -sum_{i,k} ||L_k(i) psi||^2 (the total jump rate), so for psi
   normalised at t0, N(t) = ||e^{-i H_eff (t - t0)} psi||^2 is the probability that no jump happened in [t0, t]; the
   first jump time t* is distributed as -dN/dt, and N(t*) = r with r ~ U(0, 1) samples it exactly (inverse transform:
   the "waiting-time" or integrated form of the method [2], [3], [4]; [1] is the first-order, fixed-step variant).
   Given a jump at t*, channel (i, k) has rate ||L_k(i) psi(t*)||^2, hence the weights. Averaged over trajectories,
   rho(t) = E[|psi><psi| / ||psi||^2] obeys the Lindblad equation [9]
       d rho/dt = -i [H, rho] + sum_{i,k} (L_k(i) rho L_k(i)^dag - 1/2 {L_k(i)^dag L_k(i), rho}),
   whose right-hand side splits into the no-jump part -i (H_eff rho - rho H_eff^dag) and the jump part
   sum L rho L^dag ([3], [4], [5]). Each L_k acts on every atom i (pulser's noise is the same local model per atom).
2. H_eff is not Hermitian, but with H~ = (H_eff - c) / w the Jacobi-Anger series
       e^{-i H_eff t} psi = e^{-i c t} sum_k (2 - [k = 0]) (-i)^k J_k(w t) T_k(H~) psi
   still holds (it is an identity of entire functions). The numerical range of H~ lies in the rectangle
   [-1, 1] x i[-beta, beta] (Gershgorin interval of the Hermitian part; G's local spectrum, centred: the constant part
   of G is the decay e^{Im(c) t} = e^{-n g_mid t}, exact), hence in the ellipse of foci +/-1 and parameter rho(beta),
   where ||T_k(H~)|| <= (1 + sqrt 2) rho^k (Crouzeix). The series is cut where |J_k(w t)| rho^k < 1e-16 and the computed
   ||T_k psi|| are checked against that bound. For Pauli noise (L^dag L proportional to 1) beta = 0 and rho = 1.
   Details. W(A) = {<x|A|x> : ||x|| = 1} (numerical range); W(H - iG) is contained in W(H) - i W(G), i.e. in
   [e_min, e_max] - i [n lam0, n lam1] with lam0 <= lam1 the eigenvalues of the 2 x 2 local G. The Bernstein ellipse
   E_rho (foci +/-1, semi-axes a = (rho + 1/rho) / 2, b = (rho - 1/rho) / 2, a^2 = 1 + b^2) contains the rectangle
   when its corner (1, beta) satisfies 1 / a^2 + beta^2 / b^2 = 1, i.e. s = b^2 solves s^2 - beta^2 s - beta^2 = 0,
   and rho = a + b (_build). With z = (u + 1/u) / 2, T_k(z) = (u^k + u^-k) / 2, so |T_k| <= rho^k on E_rho and
   inside it (maximum principle) [8]; the numerical range is a (1 + sqrt 2)-spectral set [10], which gives the
   operator bound. Convergence: |J_k(x)| <= (x / 2)^k / k! decays faster than any rho^-k, so the series converges
   for every rho and its tail after the cut K is at most (1 + sqrt 2) sum_{k >= K} 2 |J_k(w t)| rho^k ||psi||.
   This is the Chebyshev propagator of Tal-Ezer and Kosloff [6] applied to a non-Hermitian generator, as in
   polynomial propagators for open systems [7]; the noiseless machinery (Bessel coefficients, ring of vectors,
   step kernel) is rydberg_cheb_fast's and is documented there.
3. One series per segment gives psi at all its probe times (the coefficients alone depend on t): the segment
   [t0, t1] (t1 = next output time or piece boundary, at most _probe_window(PROBES_MAX) / w long, and when rho > 1
   at most ln(SERIES_GROWTH) / (w ln rho): the round-off cap shared with noisy_cheb_fast, see SERIES_GROWTH) is
   probed at M + 1 Chebyshev-Lobatto times, M = _probe_count(w (t1 - t0)). The norm is non-increasing and smooth; if
   it falls below r, the jump time is the root of its polynomial interpolant (bracketed by the probes), and psi at
   that time is one short series from the probe before it. stats["jump_norm_dev"] = max |N(t_jump) - r| (measured
   ~1e-13).
   Why M ~ w (t1 - t0): N(s) = e^{2 Im(c) s} ||e^{-i w s H~} psi||^2; the second factor is entire in s, of exponential
   type about 2 w (eigenvalue differences of w H~), and interpolation at Chebyshev points of an interval of half-length
   (t1 - t0) / 2 converges geometrically once the degree exceeds about type x half-length = x = w (t1 - t0) [8]: the
   degree-m coefficient of a frequency-2w component is J_m(x), whose tail starts at m ~ x + O(x^(1/3)) (Airy
   transition region), hence M = x + PROBES_AIRY x^(1/3) + PROBES_MIN (_probe_count), and jump_norm_dev checks the
   result a posteriori. The first factor, the uniform decay of rate 2 n g_mid = -2 Im(c), is not counted in M: it is
   harmless while n g_mid (t1 - t0) is small against M, but a decay much faster than w (strong Pauli noise, weak
   drive) degrades the jump times (see jump_norm_dev). The interpolant is evaluated by the barycentric formula [11]
   and its root found by bisection between the two bracketing probes, down to one ulp.
4. Leakage (qutrit basis g, r, x): an operator into x makes the atom dark (nothing drives, couples to or leaves x);
   the trajectory continues with that atom removed and reported as leaked. Operators must either stay in {g, r} or
   map {g, r} into x, and none may leave x (NotImplementedError otherwise).
   Why exact: after the jump psi = |x>_i (x) phi. H and the interaction operators act on {g, r} only (zero on x), and
   every L^dag L vanishes on x, so H_eff (|x> (x) phi) = |x> (x) H_eff' phi with H_eff' that of the other atoms.
   Before the jump the leakage operators still drain the norm: G includes their {g, r} -> x blocks.
5. Bad atoms (SPAM state preparation, eta): PulserData samples them per SequenceData; as emu-mps
   (well_prepared_qubits_filter) they are removed from H and G and reported in the ground state (bit 0 of P).
6. Readout errors (SPAM epsilon, epsilon'): a classical channel on the measured distribution, P' = (C (x) ... (x) C) P
   with the column-stochastic C = [[1 - p_fp, p_fn], [p_fp, 1 - p_fn]] per atom (`readout`): exact, no sampling.
7. Drives: SequenceData holds Omega, delta, phi per step of the emu-mps grid (dt, sampled at mid-step), the
   interaction at mid-step too (it changes, e.g., when an SLM mask ends). Steps with identical values merge into
   "pieces" of constant H, so a constant pulse is one piece and one series per segment.
8. Random numbers: one numpy Generator (seed) for all trajectories of run_sequence_data, consumed in a fixed order
   (threshold; then per jump: channel, next threshold), which _dense_trajectory reproduces in the self-check.
   Shot-to-shot noise is sampled by PulserData (pulser's RNG), not by this seed.

Usage (same arguments as emu-mps where they exist; see emu_cheb/solvers/README.md for the faster engines):
    from emu_cheb.solvers import noisy_cheb
    res = noisy_cheb.simulate(seq, pulser.NoiseModel(relaxation_rate=0.1, dephasing_rate=0.2), n_trajectories=500,
                              eval_fractions=np.linspace(0, 1, 21), initial_state="0101", device="cuda")
    res.occupations.mean(0)            # <n_i>(t), trajectory average, (T, n); error bars: .std(0) / sqrt(500)
    res.correlations                   # <n_i n_j>(t) (T, n, n); connected: minus the outer product of <n_i>
    noisy_cheb.readout(res.probabilities[-1], p_false_pos, p_false_neg)  # measured bitstring distribution

This is the reference engine: one trajectory at a time, written for clarity. noisy_cheb_fast (batched) and
noisy_cheb_turbo (batched, per-row Hamiltonians, single-launch kernels) produce the same trajectories, faster.
Requires emu-base (PulserData) for `simulate`; the engine itself only needs torch and numpy.
Self-check: python -m emu_cheb.solvers.noisy_cheb (single trajectories against dense quantum jumps with the same random numbers,
trajectory averages against the dense Lindblad equation; 2-3 atoms, CPU).

References
[1] J. Dalibard, Y. Castin and K. Moelmer, "Wave-function approach to dissipative processes in quantum optics",
    Phys. Rev. Lett. 68, 580 (1992).
[2] R. Dum, P. Zoller and H. Ritsch, "Monte Carlo simulation of the atomic master equation for spontaneous emission",
    Phys. Rev. A 45, 4879 (1992).
[3] K. Moelmer, Y. Castin and J. Dalibard, "Monte Carlo wave-function method in quantum optics", J. Opt. Soc. Am. B 10,
    524 (1993).
[4] M. B. Plenio and P. L. Knight, "The quantum-jump approach to dissipative dynamics in quantum optics", Rev. Mod.
    Phys. 70, 101 (1998).
[5] A. J. Daley, "Quantum trajectories and open many-body quantum systems", Adv. Phys. 63, 77 (2014).
[6] H. Tal-Ezer and R. Kosloff, "An accurate and efficient scheme for propagating the time dependent Schroedinger
    equation", J. Chem. Phys. 81, 3967 (1984).
[7] W. Huisinga, L. Pesce, R. Kosloff and P. Saalfrank, "Faber and Newton polynomial integrators for open-system
    density matrix dynamics", J. Chem. Phys. 110, 5538 (1999).
[8] L. N. Trefethen, Approximation Theory and Approximation Practice, SIAM, Philadelphia (2013) (Chebyshev points and
    polynomials, Bernstein ellipses, convergence for analytic and entire functions).
[9] G. Lindblad, "On the generators of quantum dynamical semigroups", Commun. Math. Phys. 48, 119 (1976).
[10] M. Crouzeix and C. Palencia, "The numerical range is a (1 + sqrt 2)-spectral set", SIAM J. Matrix Anal. Appl. 38,
    649 (2017).
[11] J.-P. Berrut and L. N. Trefethen, "Barycentric Lagrange interpolation", SIAM Rev. 46, 501 (2004).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import torch

from . import rydberg_cheb_fast as ryd

CROUZEIX = 1 + 2 ** 0.5  # ||f(A)|| <= CROUZEIX max_{W(A)} |f| for every polynomial f, W = numerical range [10]
# Probes per segment: _probe_count(x), x = w (t1 - t0), segments capped at _probe_window(probes_max). x is the degree
# a Chebyshev interpolant of the norm needs before it converges (module docstring, 3); the margin beyond it is
# PROBES_AIRY x^(1/3) + PROBES_MIN: the interpolation error of a frequency-2w component is ~|J_m(x)|, and the Bessel
# tail decays only past m ~ x + O(x^(1/3)) (|J_{x+d}(x)| <= 1e-14 needs d ~ 13 at x = 1, 27 at x = 16, 37 at x = 48).
# The former margin, a constant 16, left |J_m(x)| = 4e-8 at x = 16 and 1.2e-5 at x = 48: harmless with Gershgorin
# bounds (w ~2x the spectrum, the extreme frequencies weak), but with Lanczos bounds noisy_cheb_turbo's jump_norm_dev
# reached 9e-11 and occupations moved by 1e-8 (light stress cases xyz-square4 bad_atoms, xyz-triangular3 high_rate).
# With PROBES_AIRY = 5 the margin is 16 + 5 x^(1/3) >= 29 for x >= 16: |J_m(x)| <= 2e-14 over the whole window range
# (largest at the cap, |J_64(32.1)| = 1.9e-14).
# PROBES_MAX bounds the probe block (m + 1 vectors of 2^n) and the GEMM cost (m + 1) K 2^n per segment; it now
# allows x <= _probe_window(64) = 32.1 per segment (was 48).
PROBES_MIN, PROBES_MAX, PROBES_AIRY = 16, 64, 5


def _probe_count(x: float) -> int:
    """Probes m (m + 1 Chebyshev-Lobatto nodes) for a window of x = w * length: x + PROBES_AIRY x^(1/3) + PROBES_MIN,
    rounded up."""
    return PROBES_MIN + math.ceil(x + PROBES_AIRY * x ** (1 / 3))


def _probe_window(m: int) -> float:
    """Largest x with _probe_count(x) <= m: x = u^3, u the real root of u^3 + PROBES_AIRY u = m - PROBES_MIN
    (Cardano; one real root, the cubic is increasing), shrunk by 1e-12 against the rounding of the cube. A window
    rebuilt from float times, w ((t + x / w) - t), errs by ~ulp(t) / (t1 - t) relative, more than 1e-12 when w t is
    large (w ~ 3e4 rad/us at t ~ 60 us), and can then count m + 1: callers clamp the count to m."""
    q, s = m - PROBES_MIN, math.sqrt((m - PROBES_MIN) ** 2 / 4 + PROBES_AIRY ** 3 / 27)
    return (math.cbrt(q / 2 + s) + math.cbrt(q / 2 - s)) ** 3 * (1 - 1e-12)


# Round-off in the three-term recurrence perturbs ||T_k psi|| by ~k eps to k^2 eps relatively; wrong spectral
# bounds grow it geometrically, like (rho_true / rho)^k. 1e-6 separates the two by orders of magnitude.
GROWTH_SLACK = 1e-6  # relative slack of the check ||T_k psi|| <= CROUZEIX rho^k ||psi||
# Segment cap when rho > 1, all engines: w s <= ln(SERIES_GROWTH) / ln(rho). A series' terms reach ~rho^(w s) ||psi||
# and cancel to a norm <= ||psi||, leaving ~eps CROUZEIX rho^(w s) = 5e-12 of round-off in complex128 (derivation,
# measurements and the complex64 value: noisy_cheb_fast). The probe cap alone, w s <= 32.1, keeps rho^(w s) <= 1e4
# only for rho <= 1.33 (rho = 1.59 would allow 3e6).
SERIES_GROWTH = 1e4
BLOCK = 32  # ring length of the series (vectors): T_{k0} ... T_{k0+31}, accumulated by one GEMM when full
CACHE_BYTES = 2 ** 30  # Hamiltonian caches hold at most this many bytes of 2^n vectors (and always >= 2 entries)
GPU_FRACTION = 0.4  # share of the free GPU memory the series may use (headroom for allocator fragmentation)


def _cache_entries(entry_bytes: float) -> int:
    """How many cache entries of entry_bytes fit in CACHE_BYTES (2 to 64): small registers keep every piece of a
    time-dependent drive, large ones only the current and the next (an entry holds full 2^n vectors)."""
    return max(2, min(64, int(CACHE_BYTES // max(entry_bytes, 1))))


def _occupation(index: torch.Tensor, n: int, i: int) -> torch.Tensor:
    """float64 occupation of atom i in every basis state (atom 0 = most significant bit), computed on the fly from
    index = arange(2^n): storing all n of them would cost n float64 vectors (3 GB at n = 24).
    Basis state x = sum_i b_i 2^(n-1-i), so atom i is bit n - 1 - i of x and (x >> (n - 1 - i)) & 1 = b_i."""
    return ((index >> (n - 1 - i)) & 1).to(torch.float64)


@dataclass
class NoisyResults:
    """Trajectory results at the output times (ns). probabilities: mean over trajectories of |psi(t)|^2 / ||psi||^2
    over the 2^n basis states of all atoms (bad and leaked atoms in bit 0), on the CPU; occupations, leaked:
    per trajectory (n_traj, T, n) <n_i> and leaked flags; correlations: mean <n_i n_j> (T, n, n)."""
    times_ns: np.ndarray
    probabilities: torch.Tensor
    occupations: torch.Tensor
    correlations: torch.Tensor
    leaked: torch.Tensor
    stats: dict = field(default_factory=dict)


def simulate(sequence, noise_model=None, n_trajectories: int = 1, eval_fractions: Sequence[float] = (1.0,),
             dt: int = 10, seed: int = 0, device: str | torch.device = "cpu", prefer_device_noise_model: bool = False,
             replace_sequence_data=None, initial_state: str | None = None) -> NoisyResults:
    """Emulate a pulser sequence like MPSBackend.run: same PulserData sampling, one trajectory per SequenceData.

    Args:
        sequence: pulser Sequence. noise_model: pulser NoiseModel (None: noiseless).
        n_trajectories: as emu-mps' MPSConfig.n_trajectories. eval_fractions: output times as fractions of the duration
            (as emu-mps' evaluation_times). dt: time step of the drive samples (ns), as emu-mps' MPSConfig.dt.
        seed: seed of the trajectories' random numbers (the noise samples come from PulserData, i.e. pulser's RNG).
        prefer_device_noise_model: use the device's default noise model, as emu-mps' MPSConfig.
        replace_sequence_data: optional function SequenceData -> SequenceData applied to each sample (e.g. a
            Heisenberg 3 x n x n interaction stack, as examples/emu_mps/heisenberg.ipynb).
        initial_state: basis state as a bitstring, atom 0 first, 0 = ground ("g" / "u"); default all 0.
    """
    import logging
    import warnings

    from emu_base import PulserData
    from ..config import ChebConfig  # only its PulserData options are used

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # config without observables
        config = ChebConfig(dt=dt, noise_model=noise_model, n_trajectories=n_trajectories,
                            prefer_device_noise_model=prefer_device_noise_model, log_level=logging.WARNING)
    data = PulserData(sequence=sequence, config=config, dt=dt)
    sequences = data.get_sequences()
    if replace_sequence_data is not None:
        sequences = map(replace_sequence_data, sequences)
    return run_sequence_data(sequences, eval_fractions, seed=seed, device=device, initial_state=initial_state)


def run_sequence_data(sequences, eval_fractions: Sequence[float] = (1.0,), seed: int = 0,
                      device: str | torch.device = "cpu", initial_state: str | None = None,
                      on_state=None) -> NoisyResults:
    """One quantum trajectory per SequenceData of the iterable `sequences` (see the module docstring).

    on_state: optional hook, called at every output index j with the states themselves (for observables that need
        psi, e.g. experimental/emu_cheb): on_state(j, traj_ids, psi, active), traj_ids the indices into `sequences`
        of the rows of psi (rows, 2^n_active) (unnormalised, read-only), active the mask of the atoms simulated.
        It may be called again for the same (j, trajectory) (noisy_cheb_turbo reruns a batch when its Lanczos guard
        trips): consumers assign, never accumulate. None (default): the code path is unchanged.
    """
    device = torch.device(device)
    # One stream for all trajectories, consumed in order (module docstring, 8): trajectory k's numbers depend on how
    # many jumps the earlier ones made, so the reference agrees with fast / turbo (one stream per trajectory)
    # statistically, and exactly only when handed the same per-trajectory streams (self-check).
    rng = np.random.default_rng(seed)
    stats = dict(trajectories=0, jumps=0, leaks=0, segments=0, matvecs=0, jump_norm_dev=0.0, max_growth=0.0)
    cache: dict = {}
    mean = occ_all = leak_all = corr = None
    times_ns = None
    for sd in sequences:
        # emu-base yields each pulser sample `reps` times with the very same drive tensors and interaction (only
        # Lindblad noise differs between them, and it lives in the random numbers): the drive tensors' ids identify
        # the sample. The previous sd is still bound to `sd` while the next one is generated, so its ids cannot be
        # recycled for the next sample's tensors. The key omits interaction_matrix and lindblad_ops: a
        # replace_sequence_data that varies them per sample but keeps the drive tensors reuses the first model.
        key = (id(sd.omega), id(sd.delta), id(sd.phi), sd.bad_atoms)
        if key not in cache:  # emu-base repeats the same tensors for Lindblad-only noise: build once
            cache.clear()
            cache[key] = _Model(sd, device)
        model = cache[key]
        if times_ns is None:
            times_ns = model.output_times(eval_fractions)
        P, leaked = model.trajectory(times_ns, rng, stats, initial_state, on_state, stats["trajectories"])
        n = model.n_total
        # P rows are |psi|^2 / ||psi||^2, the diagonal of this trajectory's |psi~><psi~|: their mean over
        # trajectories estimates diag rho(t) of the Lindblad equation; <n_i>, <n_i n_j> are linear in P.
        occ, second = ryd.moments(P, n)
        if mean is None:
            mean, corr, occ_all, leak_all = torch.zeros_like(P), torch.zeros_like(second), [], []
        mean += P
        corr += second
        occ_all.append(occ.cpu())
        leak_all.append(leaked)
        stats["trajectories"] += 1
    n_traj = stats["trajectories"]
    return NoisyResults(times_ns=times_ns, probabilities=(mean / n_traj).cpu(), occupations=torch.stack(occ_all),
                        correlations=(corr / n_traj).cpu(), leaked=torch.stack(leak_all), stats=stats)


def readout(probabilities: torch.Tensor, p_false_pos: float, p_false_neg: float) -> torch.Tensor:
    """Measured bitstring distribution (..., 2^n) from P (..., 2^n): every atom independently reads 0 as 1 with
    probability p_false_pos and 1 as 0 with p_false_neg (pulser SPAM, as emu-mps' bitstring sampling).

    The errors are independent per atom, so the channel is the Kronecker product C (x) ... (x) C of the 2 x 2
    column-stochastic C[b', b] = Prob(read b' | true b) acting on P; applied axis by axis on P reshaped to (2, ..., 2)
    it costs n 2^(n+1) operations instead of 4^n. Exact: no bitstrings are sampled. Expects P on the CPU, as
    NoisyResults stores it (C is built on the CPU)."""
    n = probabilities.shape[-1].bit_length() - 1  # 2^n -> n
    confusion = torch.tensor([[1 - p_false_pos, p_false_neg], [p_false_pos, 1 - p_false_neg]], dtype=probabilities.dtype)
    out = probabilities.reshape(-1, *([2] * n))  # axis i + 1 = bit of atom i (atom 0 = most significant)
    # tensordot contracts axis i + 1 (true b) with C's columns and appends b' last; movedim puts it back at i + 1.
    for i in range(n):  # measured bit b' <- true bit b with confusion[b', b]
        out = torch.movedim(torch.tensordot(out, confusion, dims=([i + 1], [1])), -1, i + 1)
    return out.reshape(probabilities.shape)


# ---------------------------------------------------------------- the model of one SequenceData

class _Model:
    """Pieces of constant H, the noise operators and the trajectory loop of one SequenceData."""

    def __init__(self, sd, device: torch.device):
        self.device = device
        self.target_times = np.asarray(sd.target_times, float)  # ns
        self.n_total = len(sd.qubit_ids)
        # bad atoms (SPAM eta, sampled per SequenceData) leave H and G, as emu-mps' well_prepared_qubits_filter; the
        # flags are meaningful only when state_prep_error > 0
        self.good = ~np.asarray(sd.bad_atoms, bool) if sd.state_prep_error > 0 else np.ones(self.n_total, bool)
        # (steps, n) drive samples; emu-base stores them as complex tensors with zero imaginary part
        omega, delta, phi = (np.asarray(x.real if torch.is_tensor(x) else x, float) for x in (sd.omega, sd.delta, sd.phi))
        if any(torch.is_tensor(x) and x.is_complex() and float(x.imag.abs().max()) > 0 for x in (sd.omega, sd.delta, sd.phi)):
            raise ValueError("omega, delta, phi must be real")
        # interaction of step s, [t_s, t_{s+1}], taken at mid-step like the drive samples; it is time dependent when an
        # SLM mask ends during the sequence (masked atoms do not interact before)
        mats = [sd.interaction_matrix(0.5 * (a + b)) for a, b in zip(self.target_times, self.target_times[1:])]
        mats = [np.asarray(m.real if torch.is_tensor(m) else m, float) for m in mats]
        mats = [m[None] if m.ndim == 2 else m for m in mats]  # always a stack (K, n, n), one M_k per operator O_k
        self.ops = _interaction_ops(sd.hamiltonian_type, mats[0].shape[0])
        if len(self.ops) == 3 and mats[0].shape[0] == 2:  # pulser XY stack: XX and YY share C3
            mats = [np.stack([m[0], m[0], m[1]]) for m in mats]
        # pieces: maximal runs of steps with the same drive and interaction matrix. H is constant on a piece, so one
        # Chebyshev series covers a whole segment of it: a constant pulse is a single piece, a shaped one a piece
        # per dt step (the series then restarts every step, exactly as the piecewise-constant emu-mps drive).
        self.pieces = []  # (t_start, t_end (ns), omega, delta, phi, matrix)
        for s in range(len(omega)):
            same = self.pieces and all(np.array_equal(a, b) for a, b in zip(
                (omega[s], delta[s], phi[s], mats[s]), self.pieces[-1][2:]))
            if same:
                self.pieces[-1][1] = self.target_times[s + 1]
            else:
                self.pieces.append([self.target_times[s], self.target_times[s + 1], omega[s], delta[s], phi[s], mats[s]])
        # local operators L_k (2 x 2, or 3 x 3 in the basis g, r, x with leakage), rates already folded in
        # (L = sqrt(gamma) A), each acting on every atom
        self.lindblad = [np.asarray(L, complex) for L in sd.lindblad_ops]
        self.inside, self.leak = _split_lindblad(self.lindblad)
        # g_loc = 1/2 sum_k L_k^dag L_k restricted to {g, r}: (L^dag L)[b, d] = sum_a conj(L[a, b]) L[a, d] runs over
        # all rows a, so the block {g, r} -> {g, r} (rows :2) and the leakage block {g, r} -> x (row 2) both count. The x
        # row and column of L^dag L vanish (no operator leaves x), so a leaked atom has no G at all.
        g_loc = sum((L[:2, :2].conj().T @ L[:2, :2] + (L[2:, :2].conj().T @ L[2:, :2] if len(L) > 2 else 0))
                    for L in self.lindblad) if self.lindblad else np.zeros((2, 2))
        self.g_loc = 0.5 * np.asarray(g_loc, complex)  # G = sum_i g_loc(i)
        # jump rates: ||L_k(i) psi||^2 = <psi| (L_k^dag L_k)(i) |psi> = Tr((L_k^dag L_k) rho_i), rho_i the reduced 2 x 2
        # density matrix of atom i; one entry per channel, in-space channels first (the order _jump indexes)
        self.jump_ldl = [L[:2, :2].conj().T @ L[:2, :2] for L in self.inside] + \
                        [L[2:, :2].conj().T @ L[2:, :2] for L in self.leak]
        self._hams: dict = {}

    def output_times(self, fractions: Sequence[float]) -> np.ndarray:
        """Target times nearest to the fractions of the duration (emu-mps evaluates observables on that grid)."""
        total = self.target_times[-1]
        return np.array([self.target_times[np.argmin(np.abs(self.target_times - f * total))] for f in fractions])

    def ham(self, p: int, active: tuple[bool, ...]) -> SimpleNamespace:
        """H~ of piece p restricted to the active atoms (cached: trajectories of a sample revisit the same pieces, and
        a leak changes the active set). Inactive atoms are dropped by slicing the drives and the coupling matrices:
        a bad or leaked atom neither is driven nor couples, so H restricted to the others is exact."""
        key = (p, active)
        if key not in self._hams:
            # an entry is estimated at 48 bytes per basis state (complex diagonal, 16 B, with margin; the torch step's
            # lazy parity masks, 1 B per pair, are not counted); the cache is cleared, not evicted, when full
            if len(self._hams) >= _cache_entries(48 * 2 ** int(sum(active))):
                self._hams.clear()
            idx = np.nonzero(active)[0]
            _, _, omega, delta, phi, mat = self.pieces[p]
            self._hams[key] = _build(omega[idx], delta[idx], phi[idx], mat[:, idx][:, :, idx], self.ops, self.g_loc,
                                     self.device)
        return self._hams[key]

    def initial_index(self, initial_state: str | None, active: np.ndarray) -> int:
        """Index, in the active atoms' basis, of the initial basis state (bitstring over all atoms, default 0...0)."""
        if initial_state is None:
            return 0
        if len(initial_state) != self.n_total or set(initial_state) - {"0", "1"}:
            raise ValueError(f"initial_state must be a bitstring of {self.n_total} characters 0 / 1")
        # keep the characters of the active atoms, in order: atom 0 first = most significant bit, so the bitstring read
        # in base 2 is the index (the bits of bad atoms are dropped: they are reported in 0)
        return int("".join(b for b, a in zip(initial_state, active) if a) or "0", 2)

    def trajectory(self, out_times: np.ndarray, rng: np.random.Generator, stats: dict,
                   initial_state: str | None = None, on_state=None,
                   traj_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """(P (T, 2^n_total), leaked (T, n_total)) of one trajectory; on_state / traj_id: see run_sequence_data."""
        active = self.good.copy()  # atoms still in the simulation (not bad, not leaked)
        leaked = np.zeros(self.n_total, bool)
        T = len(out_times)
        P = torch.zeros(T, 2 ** self.n_total, dtype=torch.float64, device=self.device)
        leak_out = torch.zeros(T, self.n_total, dtype=torch.bool)
        psi = torch.zeros(2 ** int(active.sum()), dtype=torch.complex128, device=self.device)
        psi[self.initial_index(initial_state, active)] = 1.0
        r = rng.random()  # waiting-time threshold: the next jump happens when ||psi||^2 = r, r ~ U[0, 1)
        t, j = 0.0, 0  # current time (ns), next output index
        probes_max = self._probes_max(int(active.sum()))

        def record():
            # every output time equal to t (1e-9 ns: t is set to the output time itself, the tolerance only absorbs
            # repeated fractions and float sums); a while loop, as several fractions may map to one grid time
            nonlocal j
            while j < T and abs(out_times[j] - t) < 1e-9:
                p = psi.abs().square()
                # normalise here (psi itself is not), then scatter the active atoms' 2^n_active probabilities into
                # the full 2^n_total basis with inactive atoms in 0
                P[j, _embedding(active, self.device)] = p / p.sum()
                leak_out[j] = torch.as_tensor(leaked)
                if on_state is not None:  # opt-in hook: psi itself, while it is at out_times[j]
                    on_state(j, [traj_id], psi[None], active.copy())
                j += 1

        record()
        # psi is NOT renormalised between jumps: its norm decays under H_eff and the trajectory jumps when
        # ||psi||^2 reaches the threshold r. Time advances piece by piece (constant H), each piece segment by segment.
        for p, (ta, tb, *_) in enumerate(self.pieces):
            while t < tb - 1e-9:
                h = self.ham(p, tuple(active))  # rebuilt only when the piece or the set of active atoms changes
                # segment end: piece end, next output time, the length that probes_max probes resolve
                # (w (t1 - t) <= _probe_window(probes_max)), or the round-off cap rho^(w (t1 - t)) <= SERIES_GROWTH
                # (1000: us -> ns)
                next_out = out_times[j] if j < T else np.inf
                x_max = min(_probe_window(probes_max),
                            math.log(SERIES_GROWTH) / math.log(h.rho) if h.rho > 1 else math.inf)
                t1 = min(tb, next_out if next_out > t + 1e-9 else np.inf, t + 1000 * x_max / h.w)
                delta_us = (t1 - t) / 1000
                # enough probes to interpolate the norm (~ w delta + Bessel tail); min: float time arithmetic can
                # round w delta past the window (_probe_window)
                m = min(probes_max, _probe_count(h.w * delta_us))
                # s_j = Delta (1 - cos(pi j / m)) / 2, j = 0..m: the extrema of T_m mapped from [-1, 1] to [0, Delta]
                # (reversed so that s_0 = 0, s_m = Delta). Interpolation there is near-optimal, unlike on equispaced
                # points (Runge), and has the simple barycentric weights of _interpolated_root [8], [11].
                nodes = delta_us * (1 - np.cos(np.pi * np.arange(m + 1) / m)) / 2  # Chebyshev-Lobatto, increasing
                states = _propagate(h, psi, nodes, stats)  # (m + 1, dim): one series gives psi at every probe
                norms = states.abs().square().sum(1).cpu().numpy()  # N(s_j) = ||psi(t + s_j)||^2
                stats["segments"] += 1
                # dN/ds = -2 <psi|G|psi> <= 0 (G >= 0): N is non-increasing, so N(Delta) > r rules out a crossing
                if norms[-1] > r:  # norm non-increasing: still above r at the end => no jump in this segment
                    psi, t = states[-1].clone(), t1
                    del states
                    record()
                    continue
                # jump inside: bracket it between two probes, root of the interpolated norm, then the exact state
                # there by one short series from the probe before the root
                # (norms[0] = ||psi||^2 > r: psi is either normalised with r < 1 or ended the previous segment above r)
                k = int(np.nonzero(norms <= r)[0][0])  # first probe below the threshold (k >= 1: norms[0] > r)
                # tau in [s_{k-1}, s_k] with p(tau) = r, p the degree-m interpolant of N through all m + 1 probes
                tau = _interpolated_root(nodes, norms, r, k - 1)
                # psi(t + tau) is not interpolated: it is propagated exactly (short series of length w (tau - s_{k-1}),
                # a few terms), so only the jump TIME carries the interpolation error, and |N(tau) - r| measures it
                psi = _propagate(h, states[k - 1].clone(), np.array([tau - nodes[k - 1]]), stats)[0]
                del states
                stats["jump_norm_dev"] = max(stats["jump_norm_dev"], abs(float(psi.abs().square().sum()) - r))
                t += 1000 * tau
                psi = self._jump(psi, active, leaked, rng, stats)  # normalised; may remove a leaked atom
                probes_max = self._probes_max(int(active.sum()))  # a leak halves 2^n: more probes may fit
                # a fresh r for the normalised psi: by the Markov property the next waiting time starts afresh
                r = rng.random()  # next threshold (random-number order: threshold, then per jump choice + threshold)
                record()
        return P, leak_out

    def _probes_max(self, n_active: int) -> int:
        """Probes per segment that fit beside the ring on the GPU (PROBES_MAX if they all fit); MemoryError if not even
        a minimal segment fits (n ~ 25+ on a 40 GB GPU: use noisy_cheb_fast / noisy_cheb_turbo, which plan memory)."""
        if self.device.type != "cuda":
            return PROBES_MAX
        torch.cuda.empty_cache()  # cached free blocks are not counted by mem_get_info
        # how many 2^n complex128 vectors (16 B per amplitude) fit in GPU_FRACTION of the free memory; the probe
        # block (_propagate's acc, returned as `states`: m + 1 vectors) and the ring (BLOCK) are the large
        # allocations of one segment
        vectors = GPU_FRACTION * torch.cuda.mem_get_info(self.device)[0] / (16 * 2 ** n_active)
        m = min(PROBES_MAX, int(vectors) - BLOCK - 8)  # probe block + ring + a few temporaries (states, psi, ...)
        if m < PROBES_MIN + 4:
            raise MemoryError(f"{n_active} atoms: the reference engine's probe block does not fit on the GPU; use "
                              "noisy_cheb_fast / noisy_cheb_turbo or fewer atoms")
        return m

    def _jump(self, psi, active, leaked, rng, stats):
        """Draw (qubit, operator) with weight ||L psi||^2, apply it, normalise; leakage removes the atom."""
        n = int(active.sum())
        # ||L_k(i) psi||^2 = Tr(L_k^dag L_k rho_i) with rho_i the reduced 2 x 2 density matrix of qubit i (unnormalised
        # psi: only ratios matter). Candidates ordered (qubit, operator) row-major; the faster engines keep this order
        # and the arithmetic below so that the same random number picks the same jump.
        rho = [_reduced(psi, i, n) for i in range(n)]  # 2 x 2 per active qubit
        ops = [(i, k) for i in range(n) for k in range(len(self.jump_ldl))]
        # weights >= 0 in exact arithmetic (L^dag L >= 0); the clamp removes round-off. Their sum is 2 <psi|G|psi> > 0
        # at a jump (the norm was decreasing), so the division below is safe.
        weights = np.array([max(float(np.real(np.trace(self.jump_ldl[k] @ rho[i]))), 0.0) for i, k in ops])
        # inverse-CDF draw: with F_c = (w_0 + ... + w_c) / sum w, side="right" returns the first c with F_c > u, i.e.
        # F_{c-1} <= u < F_c, probability w_c / sum w (zero-weight channels are never picked); the clip guards u
        # against F_last rounding to just below 1
        i, k = ops[int(np.searchsorted(np.cumsum(weights) / weights.sum(), rng.random(), side="right").clip(0, len(ops) - 1))]
        stats["jumps"] += 1
        # atom i (local index) is bit n - 1 - i: x = a 2^(n-i) + b 2^(n-1-i) + c, so viewing psi as (2^i, 2, 2^(n-1-i))
        # puts b, atom i's state, on the middle axis (no copy)
        v = psi.view(2 ** i, 2, -1)
        if k < len(self.inside):
            L = torch.as_tensor(self.inside[k][:2, :2], device=psi.device)
            psi = torch.einsum("bc,acd->abd", L, v).reshape(-1)  # (L (x) 1) psi: L acts on the middle axis only
        else:  # leakage into x: the remaining atoms carry sum_b L[x, b] psi(..b..)
            # L(i) psi = |x>_i (x) phi with phi[a, c] = sum_b L[x, b] psi[a, b, c]. |x>_i is dark (module docstring,
            # 4), so the trajectory continues with phi on the n - 1 other atoms; their order, hence the index
            # a 2^(n-1-i) + c, is unchanged
            L = torch.as_tensor(self.leak[k - len(self.inside)], device=psi.device)
            psi = (L[2, 0] * v[:, 0] + L[2, 1] * v[:, 1]).reshape(-1)
            atom = np.nonzero(active)[0][i]  # local index i -> global atom index (i-th still active atom)
            active[atom], leaked[atom] = False, True  # in place: the trajectory loop sees the smaller active set
            stats["leaks"] += 1
        # psi~ = L psi / ||L psi||: the post-jump state of [1]-[5]; normalised, so N = 1 > r for the next waiting time
        return psi / psi.norm()


def _interaction_ops(kind, stack: int) -> list[np.ndarray]:
    """Local operators O_k of the interaction terms M_k[i,j] O_k(i) O_k(j) (emu-mps' interaction_ops)."""
    from emu_base import HamiltonianType
    X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]])
    if kind == HamiltonianType.Rydberg:
        return [np.diag([0.0, 1.0]).astype(complex)]
    if stack == 3:  # Heisenberg [Jxx, Jyy, Jzz]
        return [X, Y, np.diag([1.0, -1.0]).astype(complex)]
    # pulser XY [C3, C6], expanded to [C3, C3, C6] by _Model as in emu-mps:
    # (X/sqrt2)(X/sqrt2) + (Y/sqrt2)(Y/sqrt2) = (XX + YY) / 2 = s+ s- + s- s+ (flip-flop), and |0><0| (x) |0><0| the
    # C6 shift of |uu> (index 0 = "u")
    return [2 ** -0.5 * X, 2 ** -0.5 * Y, np.diag([1.0, 0.0]).astype(complex)]


def _split_lindblad(ops: list[np.ndarray]) -> tuple[list, list]:
    """(operators inside {g, r}, operators {g, r} -> x); NotImplementedError for anything else.

    These two classes are what makes leakage a dark-state removal (module docstring, 4): an inside operator keeps
    psi in {g, r}^n, a leak operator's only nonzero row is x (L[x, g], L[x, r]), and no operator has an x column, so
    a leaked atom never comes back. A mixed operator (part in {g, r}, part into x) would leave a superposition with
    and without the atom in x, which a 2^n state cannot hold."""
    inside, leak = [], []
    for L in ops:
        if len(L) == 2 or (np.allclose(L[2, :], 0) and np.allclose(L[:, 2], 0)):  # x row and column zero
            inside.append(L)
        elif np.allclose(L[:, 2], 0) and np.allclose(L[:2, :], 0):  # only L[x, g], L[x, r] nonzero
            leak.append(L)
        else:
            raise NotImplementedError("Lindblad operators must stay in {g, r} or map {g, r} into x, never leave x")
    return inside, leak


def _embedding(active: np.ndarray, device: torch.device) -> torch.Tensor:
    """Indices in the full 2^n_total basis of the active atoms' basis states (inactive atoms in bit 0)."""
    n_total = len(active)
    pos = n_total - 1 - np.nonzero(active)[0]  # bit of each active atom
    n = len(pos)
    local = np.arange(2 ** n)
    full = np.zeros(2 ** n, np.int64)
    for a, b in enumerate(pos):  # bit-deposit: local bit n - 1 - a (a-th active atom) moves to global bit b
        full |= ((local >> (n - 1 - a)) & 1) << b
    return torch.as_tensor(full, device=device)


def _reduced(psi: torch.Tensor, i: int, n: int) -> np.ndarray:
    """Reduced 2 x 2 matrix of atom i (unnormalised): rho_i[b, d] = sum_{a, c} psi[a, b, c] conj(psi[a, d, c]), with
    psi viewed as (2^i, 2, 2^(n-1-i)) (atom i = bit n - 1 - i on the middle axis), so that
    Tr(A rho_i) = <psi| A(i) |psi> for any 2 x 2 A. Cost 4 x 2^n."""
    v = psi.view(2 ** i, 2, -1)
    return torch.einsum("abc,adc->bd", v, v.conj()).cpu().numpy()


def _interpolated_root(nodes: np.ndarray, values: np.ndarray, target: float, k: int) -> float:
    """t in [nodes[k], nodes[k + 1]] where the Chebyshev-Lobatto interpolant of values equals target (bisection).

    Second (true) barycentric formula p(t) = sum_j (w_j / (t - s_j)) f_j / sum_j (w_j / (t - s_j)), exact for the
    degree-m polynomial through all m + 1 points and numerically stable [11]. For Chebyshev points of the second kind
    w_j = (-1)^j, halved at both ends [8], [11]; the affine map [-1, 1] -> [0, Delta] (and the reversal) multiplies
    every w_j by the same constant, which cancels. Bisection rather than Newton: it needs only the sign change that
    the bracket guarantees (p(s_k) > target >= p(s_{k+1})), and it costs O(m) per step, negligible next to a series."""
    m = len(nodes) - 1
    w = (-1.0) ** np.arange(m + 1)
    w[0] *= 0.5
    w[-1] *= 0.5

    def p(t):
        d = t - nodes
        hit = np.nonzero(d == 0)[0]
        if hit.size:  # at a node the formula is 0 / 0: return the value itself
            return values[hit[0]]
        q = w / d
        return float(q @ values / q.sum())

    lo, hi = nodes[k], nodes[k + 1]
    # invariant p(lo) > target >= p(hi); 200 halvings is a safe cap, the loop ends when lo and hi are adjacent
    # floats (~55 halvings), i.e. tau to one ulp
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if p(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- H~, step and series

def _build(omega, delta, phi, mat, ops, g_loc, device) -> SimpleNamespace:
    """H~ = (H_eff - c) / w for one piece: step, w, complex center c, rho (see the module docstring)."""
    n = len(omega)
    dim = 2 ** n
    index = torch.arange(dim, device=device)
    bit = lambda i: _occupation(index, n, i)  # noqa: E731  occupation of atom i in every |x>, on the fly
    # 1. Hermitian part H: a real diagonal (diagonal interaction operators, detunings), single-qubit flips (the
    #    drive) and pair flips (X X / Y Y couplings), stored as amplitudes for the step kernel.
    diag_re = torch.zeros(dim, dtype=torch.float64, device=device)
    same = np.zeros((n, n))
    differ = np.zeros((n, n))
    for M, O in zip(mat, ops):
        M = np.triu(M, 1)  # sum_{i<j}: each pair once
        if np.allclose(O, np.diag(np.diag(O))):
            # diagonal O = diag(d0, d1): <x| O(i) O(j) |x> = (d0 + (d1 - d0) b_i)(d0 + (d1 - d0) b_j), b_i bit of atom i
            d0, d1 = np.diag(O).real
            for i, j in zip(*np.nonzero(M)):
                diag_re += M[i, j] * (d0 + (d1 - d0) * bit(i)) * (d0 + (d1 - d0) * bit(j))
        else:
            # off-diagonal O: <b_i' b_j'| O (x) O |b_i b_j> = O[b_i', b_i] O[b_j', b_j], nonzero only when both bits
            # flip. Equal bits: 00 -> 11 has O[1,0]^2, 11 -> 00 has O[0,1]^2; one real amplitude serves both when
            # O[1,0]^2 = O[0,1]^2 is real (X: 1, Y: i^2 = -1). Different bits: 01 <-> 10 has O[1,0] O[0,1] = |O[1,0]|^2
            # for Hermitian O. Hence XX + YY hops only 01 <-> 10 (amplitude 2), XX - YY only 00 <-> 11.
            if not (abs(O[0, 0]) == abs(O[1, 1]) == 0 and np.isclose(O[1, 0] ** 2, O[0, 1] ** 2)
                    and abs((O[1, 0] ** 2).imag) < 1e-12):
                raise NotImplementedError("interaction operators must be diagonal or X / Y-like")
            same += M * (O[1, 0] ** 2).real  # 00 <-> 11
            differ += M * abs(O[1, 0]) ** 2  # 01 <-> 10
    for i in range(n):
        diag_re -= delta[i] * bit(i)  # - delta_i n_i
    pairs = np.argwhere(np.abs(same) + np.abs(differ) > 0)  # (P, 2), i < j (M was made upper triangular)
    hop = np.array([[same[i, j], differ[i, j]] for i, j in pairs]).reshape(-1, 2)
    # Omega/2 (cos phi X + sin phi Y) = Omega/2 [[0, e^{-i phi}], [e^{i phi}, 0]] (X: <1|X|0> = 1, Y: <1|Y|0> = i)
    up = omega / 2 * np.exp(1j * phi)  # <1| H |0>
    dn = omega / 2 * np.exp(-1j * phi)  # <0| H |1>

    # 2. Spectral interval of H (Gershgorin: every row has the same off-diagonal content, one entry per flip) and of
    #    the anti-Hermitian part -i G (G = sum_i g_loc(i): its spectrum is sum_i [lam0, lam1]). The centre of G is a
    #    pure decay e^{-n g_mid t}, applied exactly at the end; what is left spans i[-beta_w, beta_w].
    #    W(H - i G) lies in W(H) - i W(G) (for unit x, <x|H_eff|x> = <x|H|x> - i <x|G|x>), and W of a Hermitian matrix
    #    is its spectral interval: hence the rectangle, then the ellipse (module docstring, 2).
    # Gershgorin [rydberg_cheb_fast]: every eigenvalue of H lies in a disc around some diagonal entry of radius the
    # row's off-diagonal sum: |Omega_i| / 2 per atom (|up| = |dn|) and, per pair, |same| or |differ| depending on the
    # row's parity, bounded by max(|same|, |differ|). One radius for all rows: rigorous, slightly loose.
    radius = float(np.abs(omega).sum() / 2 + (np.abs(hop).max(1).sum() if len(hop) else 0.0))
    e_min, e_max = float(diag_re.min()) - radius, float(diag_re.max()) + radius
    # G = sum_i g_loc(i) is a sum of commuting local terms: spec G = {sum_i lam_{b_i}}, in [n lam0, n lam1]
    lam = np.linalg.eigvalsh(g_loc)
    g_mid, beta_w = 0.5 * (lam[0] + lam[1]), 0.5 * n * (lam[1] - lam[0])
    a_loc = g_loc - g_mid * np.eye(2)  # centred local G: spectrum +/- (lam1 - lam0) / 2
    # c = centre of the rectangle W(H_eff) is in: Re from H's interval, Im = -n g_mid (the uniform decay, removed from
    # the series and applied exactly as e^{Im(c) s} in _propagate)
    center = complex(0.5 * (e_max + e_min), -n * g_mid)
    # w: half-width of the real interval, raised to beta_w if G's spread is larger, so that beta = beta_w / w <= 1
    # and rho <= 2.89 (rho(1)): a rectangle taller than wide, scaled to width 1, would need rho ~ 2 beta, unbounded;
    # scaled to height 1 its real extent is just smaller than [-1, 1]. 1e-12 avoids 0 / 0 for H = 0 without noise.
    w = max(0.5 * (e_max - e_min), beta_w, 1e-12)
    beta = beta_w / w
    # E_rho passes through the corners (+/-1, +/-beta): 1 / (1 + s) + beta^2 / s = 1 with s = b^2, i.e.
    # s^2 - beta^2 s - beta^2 = 0; rho = a + b = sqrt(1 + s) + sqrt(s). beta = 0 (Pauli noise, or none): rho = 1.
    s = 0.5 * (beta ** 2 + math.sqrt(beta ** 4 + 4 * beta ** 2))
    rho = math.sqrt(1 + s) + math.sqrt(s)  # ellipse of foci +/-1 around [-1, 1] x i[-beta, beta]

    # 3. H~ = (H_eff - center) / w as the step kernel stores it: complex diagonal, flip amplitudes up (|1><0|) and
    #    dn (|0><1|) per qubit, real pair amplitudes (equal bits, different bits).
    # H_eff - c = (H - Re c) - i (G - n g_mid) = (H - Re c) - i sum_i a_loc(i): the diagonal of a_loc joins the
    # diagonal, its off-diagonal entries (non-zero for eff_noise operators whose L^dag L is not diagonal) join the
    # single-atom flips next to the drive.
    diag = ((diag_re - center.real) / w).to(torch.complex128)
    for i in range(n):  # -i (centred G) on the diagonal
        diag += -1j * (a_loc[0, 0] + (a_loc[1, 1] - a_loc[0, 0]) * bit(i)) / w
    t = dict(dtype=torch.complex128, device=device)
    up_s = torch.as_tensor((up - 1j * a_loc[1, 0]) / w, **t)  # <1| H~ |0> per atom (no longer conj of dn_s)
    dn_s = torch.as_tensor((dn - 1j * a_loc[0, 1]) / w, **t)
    hop_s = torch.as_tensor(hop / w, dtype=torch.float64, device=device)
    step = _make_step(diag, up_s, dn_s, hop_s, pairs, n)
    return SimpleNamespace(step=step, w=w, center=center, rho=rho, n=n,
                           diag=diag, up=up_s, dn=dn_s, hop=hop_s, pairs=pairs)  # tensors: for noisy_cheb_fast


if ryd.triton is not None:
    import triton.language as tl

    @ryd.triton.jit
    def _step_kernel(cur_ptr, prev_ptr, diag_ptr, up_ptr, dn_ptr, bits_ptr, hop_ptr, out_ptr, dim, n_pairs,
                     N_BITS: tl.constexpr, RECURSION: tl.constexpr, BLOCK: tl.constexpr):
        """Complex H~ (interleaved re, im float64): out = 2 H~ cur - prev (RECURSION) or H~ cur, BLOCK basis states.
        H~ = diag + sum_i (up_i |1><0| + dn_i |0><1|) + pair flips (bits[p], amplitude hop[p, 0] equal / hop[p, 1]
        different bits); atom i <-> bit N_BITS - 1 - i.
        Gather form: (H~ cur)[x] = diag[x] cur[x] + sum_i H~[x, x ^ 2^shift_i] cur[x ^ 2^shift_i] + sum_p ..., each
        program owning BLOCK consecutive x; the flipped partner x ^ mask is read, nothing is scattered (no atomics).
        Same structure as rydberg_cheb_fast's kernel, with complex, non-Hermitian amplitudes."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        cr = tl.load(cur_ptr + 2 * offs)
        ci = tl.load(cur_ptr + 2 * offs + 1)
        dr = tl.load(diag_ptr + 2 * offs)
        di = tl.load(diag_ptr + 2 * offs + 1)
        acc_r = dr * cr - di * ci
        acc_i = dr * ci + di * cr
        for i in tl.static_range(N_BITS):
            shift = N_BITS - 1 - i
            src = offs ^ (1 << shift)  # basis state with atom i flipped
            target_one = ((offs >> shift) & 1) == 1
            # x has atom i in 1: it receives from the source with 0 through <1|H~|0> = up, otherwise <0|H~|1> = dn
            kr = tl.where(target_one, tl.load(up_ptr + 2 * i), tl.load(dn_ptr + 2 * i))
            ki = tl.where(target_one, tl.load(up_ptr + 2 * i + 1), tl.load(dn_ptr + 2 * i + 1))
            sr = tl.load(cur_ptr + 2 * src)
            si = tl.load(cur_ptr + 2 * src + 1)
            acc_r += kr * sr - ki * si
            acc_i += kr * si + ki * sr
        for p in range(n_pairs):
            bi = tl.load(bits_ptr + 2 * p)
            bj = tl.load(bits_ptr + 2 * p + 1)
            # parity of the two bits (unchanged by flipping both, so it is also the source's): 1 -> 01 <-> 10 amplitude
            # (hop[p, 1]), 0 -> 00 <-> 11 amplitude (hop[p, 0]); real, so only re x re and im x re products
            a = tl.where(((offs >> bi) ^ (offs >> bj)) & 1 == 1, tl.load(hop_ptr + 2 * p + 1), tl.load(hop_ptr + 2 * p))
            src = offs ^ ((1 << bi) | (1 << bj))
            acc_r += a * tl.load(cur_ptr + 2 * src)
            acc_i += a * tl.load(cur_ptr + 2 * src + 1)
        if RECURSION:
            acc_r = 2.0 * acc_r - tl.load(prev_ptr + 2 * offs)
            acc_i = 2.0 * acc_i - tl.load(prev_ptr + 2 * offs + 1)
        tl.store(out_ptr + 2 * offs, acc_r)
        tl.store(out_ptr + 2 * offs + 1, acc_i)


class _parity_masks:
    """Lazy bit-parity masks of the pairs (one boolean 2^n vector per pair, for the torch fallback step only): the
    Triton kernel computes the parity itself, so a GPU run never builds them (they cost P x 2^n bytes)."""

    def __init__(self, pairs, n, device):
        self.pairs, self.n, self.device, self.masks = pairs, n, device, None

    def get(self):
        if self.masks is None:
            index = torch.arange(2 ** self.n, device=self.device)
            self.masks = [((index >> (self.n - 1 - i)) ^ (index >> (self.n - 1 - j))) & 1 == 1
                          for i, j in self.pairs.tolist()]
        return self.masks


def _make_step(diag, up, dn, hop, pairs, n):
    """step(cur, prev, out) on (2^n,) complex: out = 2 H~ cur - prev, or H~ cur if prev is None. Triton kernel on GPU
    for 2^n >= TILE (torch fallback, with a warning, if it fails to compile)."""
    dim = 2 ** n
    device = diag.device
    differ = _parity_masks(pairs, n, device)

    def torch_step(cur, prev, out):
        y = diag * cur
        for i in range(n):  # target bit 0 gets dn * (source bit 1), target bit 1 gets up * (source bit 0)
            # (2^i, 2, 2^(n-1-i)) views: the middle axis is atom i (bit n - 1 - i), as in _jump
            v, f = y.view(2 ** i, 2, -1), cur.view(2 ** i, 2, -1)
            v[:, 0].add_(f[:, 1], alpha=dn[i].item())
            v[:, 1].add_(f[:, 0], alpha=up[i].item())
        for p, (i, j) in enumerate(pairs.tolist()):
            # i < j: the view (2^i, 2, 2^(j-i-1), 2, 2^(n-1-j)) exposes atoms i and j as axes 1 and 3; reversing
            # both gives flipped[x] = cur[x ^ (2^(n-1-i) + 2^(n-1-j))], the source of the pair flip
            flipped = cur.view(2 ** i, 2, 2 ** (j - i - 1), 2, -1).flip((1, 3)).reshape(dim)
            y.addcmul_(torch.where(differ.get()[p], hop[p, 1], hop[p, 0]), flipped)
        if prev is None:
            out.copy_(y)
        else:
            torch.sub(y.mul_(2), prev, out=out)

    # Triton needs at least one full tile (dim // TILE programs, dim a power of 2 >= TILE divides evenly)
    if not (diag.is_cuda and dim >= ryd.TILE and ryd.USE_TRITON):
        return torch_step
    bits = torch.as_tensor(n - 1 - pairs, dtype=torch.int32, device=device).reshape(-1, 2).contiguous()  # atom -> bit
    hop = hop.reshape(-1, 2).contiguous()
    real = [torch.view_as_real(x.contiguous()) for x in (diag, up, dn)]
    failed = False

    def step(cur, prev, out):
        nonlocal failed
        if not failed:
            try:
                _step_kernel[(dim // ryd.TILE,)](torch.view_as_real(cur), torch.view_as_real(cur if prev is None else prev),
                                                 *real, bits, hop, torch.view_as_real(out), dim, len(pairs), N_BITS=n,
                                                 RECURSION=prev is not None, BLOCK=ryd.TILE, num_warps=ryd.WARPS)
                return
            except Exception as error:  # first launches compile: fall back, do not crash
                import warnings
                warnings.warn(f"Triton kernel failed ({error!r}): torch step instead (slow)", stacklevel=2)
                failed = True
        torch_step(cur, prev, out)
    return step


def _propagate(h: SimpleNamespace, psi: torch.Tensor, offsets_us: np.ndarray, stats: dict) -> torch.Tensor:
    """States (m, 2^n) e^{-i H_eff s} psi at the offsets s (us) of one piece."""
    # psi(s) = e^{-i c s} sum_k c_k(w s) T_k(H~) psi: only the coefficients depend on s, so every offset is one
    # column of `acc`. The T_k come from T_{k+1} = 2 H~ T_k - T_{k-1} through a ring of BLOCK vectors; each full
    # ring is added to acc by one matrix product (rydberg_cheb_fast's scheme), its last vector checked against the
    # ellipse bound (a failure means wrong spectral bounds, never silently wrong results).
    # e^{-i H_eff s} = e^{-i c s} e^{-i (w s) H~}: the Bessel argument is alpha = w s (rad/us x us)
    alphas = h.w * np.asarray(offsets_us, float)
    # c_k(alpha) = (2 - [k = 0]) (-i)^k J_k(alpha), cut at the first K with max_alpha |J_k(alpha)| rho^k < 1e-16
    # (rydberg_cheb_fast._bessel): the rho^k weight is what makes the cut valid for the non-Hermitian H~, as
    # ||T_k(H~) psi|| may reach (1 + sqrt 2) rho^k ||psi||. K grows with rho at fixed alpha.
    coef = torch.as_tensor(ryd._coefficients(alphas, h.rho), device=psi.device)
    coef = torch.view_as_complex(coef.view(len(coef), len(alphas), 2).contiguous())  # (K, m)
    n_terms, dim = coef.shape[0], psi.numel()
    acc = torch.zeros(len(alphas), dim, dtype=torch.complex128, device=psi.device)  # (m, dim), filled in place
    block = min(BLOCK, n_terms)
    ring = torch.empty(block, dim, dtype=torch.complex128, device=psi.device)
    ring[0] = psi  # T_0 psi
    norm0 = float(psi.norm())
    if n_terms > 1:
        h.step(ring[0], None, ring[1])  # T_1 psi = H~ psi
    # ring[i] holds T_{k0 + i} psi; ring[:done] is already in acc; i = next slot to fill
    k0, done, i = 0, 0, 2

    def flush(upto):
        acc.addmm_(coef[k0 + done:k0 + upto].T, ring[done:upto])  # (m, b) @ (b, dim), no temporary
        # one check per ring (every BLOCK - 2 terms) and at the end: a wrong bound shows as geometric growth, which
        # cannot hide between checks; ||T_k psi|| <= CROUZEIX rho^k ||psi|| holds for every psi [10]
        k = k0 + upto - 1  # check ||T_k psi|| <= CROUZEIX rho^k ||psi||
        growth = float(ring[upto - 1].norm()) / (CROUZEIX * h.rho ** k * norm0)
        stats["max_growth"] = max(stats["max_growth"], growth)
        if not growth <= 1 + GROWTH_SLACK:
            raise FloatingPointError(f"Chebyshev vectors exceed the ellipse bound ({growth:.3e}): spectral bounds wrong")

    while k0 + i < n_terms:
        if i == block:  # ring full: accumulate it, keep its last two vectors to continue the recurrence
            flush(block)
            ring[0].copy_(ring[block - 2])
            ring[1].copy_(ring[block - 1])
            k0, done, i = k0 + block - 2, 2, 2
            continue
        h.step(ring[i - 1], ring[i - 2], ring[i])  # T_{k+1} psi = 2 H~ T_k psi - T_{k-1} psi
        i += 1
    flush(min(i, n_terms - k0))  # the partial last ring (min(): n_terms = 1 leaves ring[1] unset)
    stats["matvecs"] += n_terms - 1
    # back from H~ to H_eff: phase of the real centre (long double: c s reaches ~1e3 rad) and the exact decay
    # e^{-i c s} = e^{-i Re(c) s} e^{Im(c) s}: a phase and the uniform decay e^{-n g_mid s} of G's centre, exact
    phase = np.exp(-1j * np.longdouble(h.center.real) * np.asarray(offsets_us, np.longdouble)).astype(complex)
    decay = np.exp(h.center.imag * np.asarray(offsets_us, float))  # center.imag = -n g_mid <= 0
    return acc.mul_(torch.as_tensor(phase * decay, device=psi.device)[:, None])


# ---------------------------------------------------------------- self-check

def _dense_ops(n: int):
    from functools import reduce

    def op(single, i):
        return reduce(np.kron, [single if k == i else np.eye(len(single)) for k in range(n)])
    return op


def _dense_hamiltonian(model: _Model, p: int, active) -> np.ndarray:
    """H of piece p for the active atoms, from Kronecker products (independent of the bit tricks)."""
    idx = np.nonzero(active)[0]
    n = len(idx)
    op = _dense_ops(n)
    _, _, omega, delta, phi, mat = model.pieces[p]
    X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]])
    N = np.diag([0.0, 1.0])
    H = sum(omega[a] / 2 * (np.cos(phi[a]) * op(X, q) + np.sin(phi[a]) * op(Y, q)) - delta[a] * op(N, q)
            for q, a in enumerate(idx))
    for M, O in zip(mat, model.ops):
        for qi, ai in enumerate(idx):
            for qj, aj in enumerate(idx):
                if qi < qj:
                    H = H + M[ai, aj] * op(O, qi) @ op(O, qj)
    return H


def _dense_trajectory(model: _Model, out_times: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One quantum-jump trajectory with dense expm and brentq jump times, consuming rng like _Model.trajectory
    (threshold, then operator choice). Leakage not supported here."""
    from scipy.linalg import expm
    from scipy.optimize import brentq
    active = model.good.copy()
    n = int(active.sum())
    op = _dense_ops(n)
    G = sum(op(model.g_loc, q) for q in range(n))
    psi = np.zeros(2 ** n, complex)
    psi[0] = 1
    r, t, j, out = rng.random(), 0.0, 0, []
    emb = _embedding(active, torch.device("cpu")).numpy()

    def record():
        nonlocal j
        while j < len(out_times) and abs(out_times[j] - t) < 1e-9:
            full = np.zeros(2 ** model.n_total)
            full[emb] = np.abs(psi) ** 2 / np.linalg.norm(psi) ** 2
            out.append(full)
            j += 1

    record()
    for p, (ta, tb, *_) in enumerate(model.pieces):
        Heff = _dense_hamiltonian(model, p, active) - 1j * G
        while t < tb - 1e-9:
            t1 = min(tb, out_times[j] if j < len(out_times) and out_times[j] > t + 1e-9 else np.inf)
            def U(s, Heff=Heff):
                return expm(-1j * Heff * s / 1000)
            end = U(t1 - t) @ psi
            if np.linalg.norm(end) ** 2 > r:
                psi, t = end, t1
                record()
                continue
            # the same waiting-time rule, by an independent root finder on the exact norm (xtol in ns)
            s = brentq(lambda s: np.linalg.norm(U(s) @ psi) ** 2 - r, 0, t1 - t, xtol=1e-13, rtol=1e-15)
            psi, t = U(s) @ psi, t + s
            rho = [np.einsum("abc,adc->bd", psi.reshape(2 ** q, 2, -1), psi.conj().reshape(2 ** q, 2, -1))
                   for q in range(n)]
            ops = [(q, k) for q in range(n) for k in range(len(model.inside))]
            weights = np.array([max(np.real(np.trace(model.jump_ldl[k] @ rho[q])), 0) for q, k in ops])
            q, k = ops[int(np.searchsorted(np.cumsum(weights) / weights.sum(), rng.random(), side="right").clip(0, len(ops) - 1))]
            psi = op(model.inside[k][:2, :2], q) @ psi
            psi /= np.linalg.norm(psi)
            r = rng.random()
            record()
    return np.array(out)


def _dense_lindblad(model: _Model, out_times: np.ndarray) -> np.ndarray:
    """Diagonal of rho(t) (T, 2^n_total) of the Lindblad equation (dense superoperators; qubits only)."""
    from scipy.linalg import expm
    active = model.good
    n = int(active.sum())
    op = _dense_ops(n)
    d = 2 ** n
    eye = np.eye(d)
    Ls = [op(L[:2, :2], q) for L in model.lindblad for q in range(n)]
    # row-major vec: vec(A rho B) = (A (x) B^T) vec(rho), so L rho L^dag -> L (x) conj(L), L^dag L rho -> L^dag L (x) 1,
    # rho L^dag L -> 1 (x) (L^dag L)^T, and -i [H, rho] -> -i (H (x) 1 - 1 (x) H^T) below [9]
    diss = sum(np.kron(L, L.conj()) - 0.5 * np.kron(L.conj().T @ L, eye) - 0.5 * np.kron(eye, (L.conj().T @ L).T)
               for L in Ls) if Ls else 0
    rho = np.zeros((d, d), complex)
    rho[0, 0] = 1
    emb = _embedding(active, torch.device("cpu")).numpy()
    t, j, out = 0.0, 0, []

    def record():
        nonlocal j
        while j < len(out_times) and abs(out_times[j] - t) < 1e-9:
            full = np.zeros(2 ** model.n_total)
            full[emb] = np.diag(rho).real
            out.append(full)
            j += 1

    record()
    for p, (ta, tb, *_) in enumerate(model.pieces):
        H = _dense_hamiltonian(model, p, active)
        gen = -1j * (np.kron(H, eye) - np.kron(eye, H.T)) + diss
        while t < tb - 1e-9:
            t1 = min(tb, out_times[j] if j < len(out_times) and out_times[j] > t + 1e-9 else np.inf)
            rho = (expm(gen * (t1 - t) / 1000) @ rho.ravel()).reshape(d, d)
            t = t1
            record()
    return np.array(out)


def _fake_sequence_data(n, omega, delta, phi, matrix, lindblad_ops, kind, steps=8, dt=250, bad_atoms=None):
    """A SequenceData by hand: piecewise-constant drive (steps, n) or constant (n,)."""
    from emu_base import HamiltonianType, SequenceData
    c128 = torch.complex128
    def expand(x):
        return torch.as_tensor(np.broadcast_to(x, (steps, n)).copy(), dtype=c128)
    return SequenceData(omega=expand(omega), delta=expand(delta), phi=expand(phi),
                        interaction_matrix=lambda t: torch.as_tensor(matrix), qubit_ids=tuple(f"q{i}" for i in range(n)),
                        bad_atoms=tuple(bad_atoms or (False,) * n), lindblad_ops=[torch.as_tensor(L, dtype=c128) for L in lindblad_ops],
                        state_prep_error=0.1 if bad_atoms else 0.0, target_times=[dt * k for k in range(steps + 1)],
                        eigenstates=["g", "r"] if kind == HamiltonianType.Rydberg else ["u", "d"],
                        hamiltonian_type=kind, has_stochastic_noise=bool(bad_atoms))


if __name__ == "__main__":
    import itertools
    import warnings

    from emu_base import HamiltonianType
    warnings.filterwarnings("ignore", message="long double is float64")
    rng0 = np.random.default_rng(0)
    relax, deph = np.sqrt(2.0) * np.array([[0, 1], [0, 0]], complex), np.sqrt(1.0 / 2) * np.diag([1.0, -1.0])
    weird = 1.5 * np.array([[0.3, 0.5 + 0.2j], [0.1j, -0.2]])  # non-Hermitian, not unitary: general eff_noise
    n = 3
    J = np.triu(rng0.uniform(1, 5, (n, n)), 1)
    J = J + J.T
    cases = {
        "rydberg relaxation + dephasing, piecewise drive": _fake_sequence_data(
            n, rng0.uniform(1, 4, (8, n)), rng0.uniform(-2, 2, (8, n)), 0.0, J[None], [relax, deph], HamiltonianType.Rydberg),
        "rydberg eff_noise (general), phase": _fake_sequence_data(
            n, 3.0, 1.0, rng0.uniform(0, 2 * np.pi, n), J[None], [weird], HamiltonianType.Rydberg),
        "heisenberg relaxation": _fake_sequence_data(
            n, 2.0, 0.5, 0.0, np.stack([J, 0.7 * J, 1.3 * J]) / 4, [relax], HamiltonianType.XY),
        "rydberg bad atom, relaxation": _fake_sequence_data(
            n, 3.0, 1.0, 0.0, J[None], [relax], HamiltonianType.Rydberg, bad_atoms=(False, True, False)),
    }
    for name, sd in cases.items():
        model = _Model(sd, torch.device("cpu"))
        out_times = model.output_times(np.linspace(0, 1, 9))
        # 1. single trajectories, same random numbers: exact agreement
        worst = 0.0
        stats = dict(trajectories=0, jumps=0, leaks=0, segments=0, matvecs=0, jump_norm_dev=0.0, max_growth=0.0)
        for seed in range(4):
            P, _ = model.trajectory(out_times, np.random.default_rng(seed), stats)
            dense = _dense_trajectory(model, out_times, np.random.default_rng(seed))
            worst = max(worst, float(np.abs(P.numpy() - dense).max()))
        print(f"{name}: single trajectories vs dense quantum jumps (same random numbers): max |dP| = {worst:.1e}, "
              f"jumps {stats['jumps']}, jump_norm_dev {stats['jump_norm_dev']:.1e}, max growth {stats['max_growth']:.2f}")
        assert worst < 1e-8 and stats["jumps"] >= 4, (name, worst, stats["jumps"])
        # 2. trajectory average vs Lindblad
        n_traj = 3000
        res = run_sequence_data(itertools.repeat(sd, n_traj), np.linspace(0, 1, 9), seed=1)
        exact = _dense_lindblad(model, out_times)
        occ_exact = torch.as_tensor(exact) @ ryd.moments(torch.eye(2 ** n, dtype=torch.float64), n)[0]
        mean, err = res.occupations.mean(0), res.occupations.std(0) / n_traj ** 0.5
        z = float(((mean - occ_exact).abs() / err.clamp(min=1e-3)).max())
        print(f"    {n_traj} trajectories vs dense Lindblad: max |<n_i> error| = {float((mean - occ_exact).abs().max()):.3f}, "
              f"max error / std. error = {z:.1f}, max |P error| = {float((res.probabilities - torch.as_tensor(exact)).abs().max()):.3f}")
        assert z < 5, (name, z)
    print("self-check OK")
