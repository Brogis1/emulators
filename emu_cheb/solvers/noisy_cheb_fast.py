"""noisy_cheb_fast: optimized engine for noisy_cheb (same physics; noisy_cheb stays the validated reference).

Optimizations:
1. Batched trajectories. Trajectories of the same SequenceData (all of them for Lindblad-only noise, e.g. FRESNEL's
   model) evolve as the rows of one (R, 2^n) block: one kernel launch per Chebyshev step for all rows, H read once
   per tile. R is set by the memory budget.
2. Jump detection at segment ends. The no-jump norm is non-increasing, so ||psi(t1)||^2 > r proves that no jump
   happened in [t0, t1]: segments run between output times / piece boundaries (cut further only by the round-off cap
   rho^(w s) <= SERIES_GROWTH when rho > 1) with a single accumulator per row.
   Only rows that jump pay for probes: Chebyshev-Lobatto probes over the segment (bracketed recursively when it is
   long), the root of the norm interpolant, one short series to the jump time (as noisy_cheb).
3. Coefficient cache: segments of equal length share their Bessel tables.
4. Optional single precision (single=True, complex64): for statistics-level runs (round-off ~1e-6, far below the
   statistical error); complex128 by default. H~, the T_k psi, the coefficients and the sums are rounded to
   eps = 6e-8; a series of K ~ w s terms leaves ~1e-7-1e-6 in psi and in the norms. The jump time moves by that
   relative amount, a jump decision differs from complex128 only when N(t1) lies that close to r (probability ~1e-6
   per segment), and the jump choice itself runs in complex128 on the rounded state. Half the bytes per step: the
   step kernel, memory-bound from n ~ 18, runs up to ~1.9x faster.
Random numbers: one numpy stream per trajectory (SeedSequence(seed).spawn), consumed as noisy_cheb's
_Model.trajectory (threshold; per jump: operator choice, new threshold). In complex128 a trajectory is therefore the
same as noisy_cheb's with that stream, whatever the batch, up to round-off (when rho > 1 the segment ends depend on
which groups of active atoms the batch holds: _max_segment_ns): the self-check verifies it, plus the Lindblad limit.
5. Interaction part reused across drive steps: a time-dependent drive (pulse shapes, local pulses, DMM) changes only
   the detunings, Rabi frequencies and phases between pieces; the interaction diagonal and pair amplitudes are built
   once per coupling matrix, and all pieces share one spectral interval (the union of theirs), so that segments of
   equal length share their Bessel tables too.

Usage: as noisy_cheb (same arguments and results), plus single / max_batch / memory_bytes:
    res = noisy_cheb_fast.simulate(seq, noise_model, n_trajectories=5000, eval_fractions=fractions, device="cuda")
Batching only helps when samples are identical (Lindblad-only noise); for shot-to-shot noise use noisy_cheb_turbo.
Self-check: python -m emu_cheb.solvers.noisy_cheb_fast (CPU, 3 atoms).

Why the trajectories are noisy_cheb's (the physics, H_eff = H - i G, G = 1/2 sum L^dag L, the jump rule and the
non-Hermitian Chebyshev series, is derived in noisy_cheb and not repeated here):
* Segmentation changes psi only by round-off, if segments are capped when rho > 1. Both engines compute
  psi(t0 + s) = e^{-i c s} sum_k c_k(w s) T_k(H~) psi(t0), c_k(a) = (2 - [k = 0]) (-i)^k J_k(a), cut where
  |J_k| rho^k < 1e-16 [3, 4]. The sum is e^{-i H_eff s} psi(t0) for any s and any interval [c - w, c + w] that
  encloses the numerical range, so longer segments (item 2) and a wider common interval (item 5) leave the exact
  result unchanged. Not its round-off: with a non-Hermitian H~ (rho > 1: relaxation, eff_noise, leakage; not Pauli
  noise) ||T_k psi|| grows up to ~rho^k, the terms reach ~rho^(w s) ||psi|| and cancel to a norm <= ||psi||, leaving
  ~eps rho^(w s) in psi and in the norm that decides the jumps. Uncapped, a 1 us segment at rho = 1.13, w = 664
  rad/us had terms ~1e25-1e29: norms grew inside the segment, half the jumps were missed, <n> off by 0.25. So segments
  are cut where rho^(w s) = SERIES_GROWTH (_max_segment_ns; noisy_cheb caps its segments the same way),
  and a series whose output norm exceeds its input's (impossible: G >= 0) raises FloatingPointError
  (_check_contraction). Measured against noisy_cheb, same streams: <= 2e-14.
* The end value decides whether a jump happened. d ||psi||^2 / dt = -2 <psi|G|psi> <= 0 (G >= 0), so the norm is
  non-increasing and the first time it reaches the threshold r lies in [t0, t1] iff ||psi(t1)||^2 <= r [1, 2]. A row
  with ||psi(t1)||^2 > r did not jump, whatever happened inside, and needs no probe: one coefficient column per row.
* The jump time is noisy_cheb's. A row that crossed is propagated again from its own t0 to Chebyshev-Lobatto probes.
  A window longer than noisy_cheb's segment cap (w * window > _probe_window(PROBES_MAX)) is only bracketed: the
  crossing lies between the last probe above r and the first one below (monotone norm: exact), and that bracket is
  probed again. A short window gets noisy_cheb's probe count M + 1 = _probe_count(w * window) + 1 and its root of
  the barycentric interpolant of the norm [5]. The nodes differ from noisy_cheb's (other window), so tau agrees to the
  interpolation error, ~1e-13 in the norm (stats["jump_norm_dev"] = max |N(tau) - r|), not bit for bit.
* Same random numbers, same jump. Row b reads only its own stream, in noisy_cheb's order, and the jump is
  noisy_cheb._Model._jump on the row's state in complex128: same operator, same new threshold.
Cost per segment of length s (K ~ w s + O((w s)^{1/3}) terms, R rows of D = 2^n amplitudes): K step launches on the
(R, D) block instead of R K single-row launches; one (1 x K) @ (K x R D) product per ring instead of noisy_cheb's
R products of (M + 1) x K with M ~ 16 + w s + 5 (w s)^(1/3) probes; segments end at output times and piece boundaries,
and when rho > 1 every ln(SERIES_GROWTH) / (w ln rho) us, not every 32.1 / w us. A jump adds one probed series over
the row's window (plus a bracketing pass when it is long), one short series to tau, and a restart from tau to t1.

References:
[1] J. Dalibard, Y. Castin & K. Mølmer, Wave-function approach to dissipative processes in quantum optics, Phys. Rev.
    Lett. 68, 580 (1992).
[2] M. B. Plenio & P. L. Knight, The quantum-jump approach to dissipative dynamics in quantum optics, Rev. Mod. Phys.
    70, 101 (1998).
[3] H. Tal-Ezer & R. Kosloff, An accurate and efficient scheme for propagating the time dependent Schrödinger
    equation, J. Chem. Phys. 81, 3967 (1984).
[4] M. Crouzeix & C. Palencia, The numerical range is a (1 + sqrt 2)-spectral set, SIAM J. Matrix Anal. Appl. 38, 649
    (2017).
[5] J.-P. Berrut & L. N. Trefethen, Barycentric Lagrange interpolation, SIAM Rev. 46, 501 (2004).
[6] P. Tillet, H. T. Kung & D. Cox, Triton: an intermediate language and compiler for tiled neural network
    computations, Proc. 3rd ACM SIGPLAN Int. Workshop on Machine Learning and Programming Languages (MAPL 2019), p. 10.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import numpy as np
import torch

from . import noisy_cheb as ref
from . import rydberg_cheb_fast as ryd

# Memory per row, in vectors of 2^n amplitudes, at the peak: the first pass of _locate over a long window, inside
# _propagate. Live per row: the probe accumulators (PROBES_MAX + 1 = 65 columns), the ring (BLOCK = 32), the torch
# step's temporary (1; none with the Triton kernel) and up to 4 states (the group's state at the segment start, the
# row's restart state after an earlier jump in this segment, its segment-end state, its start copy for _locate; a
# kept row: the first and its copy in `done`): 102; + 1 spare = 103. The per-probe norm temporaries of _locate
# (1 vector on CPU, ~1.5 on CUDA), the bracket states and _check_contraction's norms come after the ring is freed.
# Measured (CPU storage tracker, test/emu_cheb/test_noisy_memory.py: rydberg chain n = 12, dephasing + relaxation,
# long-window jumps): <= 102 per row. Before the per-probe norms and the freed views: 134-148 (the planner said 104).
# Outside the rows (run_sequence_data, _plan_bytes): the P accumulators and the H~ caches.
BLOCK = 32  # ring length (vectors per row)
ROW_VECTORS = BLOCK + ref.PROBES_MAX + 1 + 6  # complex vectors per row at the peak (probe block, ring, temporaries)
SINGLE_ROW_FRACTION = 0.9  # a single row may use this share of the free GPU memory (GPU_FRACTION's headroom is for
# the allocator's fragmentation across many rows of a batch)
# Segment cap when rho > 1 (_max_segment_ns): rho^(w s) <= ref.SERIES_GROWTH (shared with noisy_cheb). The series'
# terms reach ~rho^(w s) ||psi|| and cancel to <= ||psi||, so the round-off is ~eps rho^(w s): 1e4 bounds it by
# eps CROUZEIX 1e4 = 5e-12 in complex128 (3 decades below the 1e-8 trajectory tolerances). In complex64 that bound
# would be 1.4e-3, above the 1e-3 slack of the contraction guard (_check_contraction), so complex64 caps at
# SERIES_GROWTH_SINGLE = 1e2: 2.9e-5. The bound is pessimistic (actual terms ~ rho^(0.6-0.8 w s)). Measured on 2
# atoms, rho = 1.131, w = 664 rad/us, 2 us, 200 trajectories, per-trajectory max |d<n>| against noisy_cheb (same
# streams) and Chebyshev matvecs:
#   SERIES_GROWTH  1e2      1e4      1e6      1e8      1e10     uncapped
#   max |d<n>|     1e-15    1e-15    5e-15    3e-14    2e-13    0.25 bias (z = 17 against Lindblad), half the jumps
#   matvecs        29.5k    33.0k    36.5k    39.0k    40.6k    (segments 222 / 156 / 129 / 119 / 104 / 43)
# Shorter segments cut fewer tail terms (the 1e-16 cut on |J_k| rho^k), so the cap costs no matvecs, only segments.
# complex64 against complex128 (seed 1, same jumps): max |d<n>| 1.2e-6 at 1e4, 4e-7 at 1e2 (222 segments, 30.5k
# matvecs).
SERIES_GROWTH_SINGLE = 1e2  # complex64's cap (complex128: ref.SERIES_GROWTH)


def simulate(sequence, noise_model=None, n_trajectories: int = 1, eval_fractions: Sequence[float] = (1.0,),
             dt: int = 10, seed: int = 0, device: str | torch.device = "cpu", prefer_device_noise_model: bool = False,
             replace_sequence_data=None, single: bool = False, max_batch: int | None = None,
             memory_bytes: float | None = None, initial_state: str | None = None) -> ref.NoisyResults:
    """As noisy_cheb.simulate, with the fast engine (single, max_batch, memory_bytes: see run_sequence_data)."""
    import logging
    import warnings

    from emu_base import PulserData
    from ..config import ChebConfig  # only its PulserData options are used

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        config = ChebConfig(dt=dt, noise_model=noise_model, n_trajectories=n_trajectories,
                            prefer_device_noise_model=prefer_device_noise_model, log_level=logging.WARNING)
    sequences = PulserData(sequence=sequence, config=config, dt=dt).get_sequences()
    if replace_sequence_data is not None:
        sequences = map(replace_sequence_data, sequences)
    return run_sequence_data(sequences, eval_fractions, seed, device, single, max_batch, memory_bytes, initial_state)


def run_sequence_data(sequences, eval_fractions: Sequence[float] = (1.0,), seed: int = 0,
                      device: str | torch.device = "cpu", single: bool = False, max_batch: int | None = None,
                      memory_bytes: float | None = None, initial_state: str | None = None,
                      on_state=None) -> ref.NoisyResults:
    """One trajectory per SequenceData, batched over consecutive identical samples.

    Args:
        single: complex64 instead of complex128.
        max_batch: cap on the rows of a batch (default: memory budget only).
        memory_bytes: bytes the run may use on the device: rows of ROW_VECTORS vectors of 2^n amplitudes plus the
            fixed part (output accumulators, H~ caches; _plan_bytes). MemoryError up front if not even one row fits.
            Default: ref.GPU_FRACTION (40 %) of the free GPU memory for the batches, a single row up to
            SINGLE_ROW_FRACTION (90 %); on CPU 2 GB sets the batch size and one row always runs.
        initial_state: as noisy_cheb.simulate.
        on_state: optional hook on the states at every output time, as noisy_cheb.run_sequence_data.
    """
    device = torch.device(device)
    dtype = torch.complex64 if single else torch.complex128
    sds = list(sequences)
    # one independent stream per trajectory (SeedSequence.spawn): a trajectory's random numbers do not depend on the
    # batch or row it lands in, so batch size and memory budget cannot change any result
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(len(sds))]
    stats = dict(trajectories=0, jumps=0, leaks=0, segments=0, matvecs=0, row_matvecs=0, jump_norm_dev=0.0,
                 max_growth=0.0, batches=0)
    budget = _budget(device, memory_bytes)
    out = None
    i = 0
    while i < len(sds):
        # samples sharing H: PulserData yields `reps` SequenceData per noisy sample with the very same omega, delta,
        # phi tensors and interaction callable, so identical drive objects (+ the same bad atoms) mean an identical
        # _Model; a run of consecutive such samples (Lindblad-only noise: all of them) becomes one batch
        key = (id(sds[i].omega), id(sds[i].delta), id(sds[i].phi), sds[i].bad_atoms)
        model = ref._Model(sds[i], device)
        times_ns = model.output_times(eval_fractions)
        # rows that fit: (budget - fixed) / (ROW_VECTORS vectors x 2^n amplitudes x 8 or 16 bytes); leaks only shrink
        r_max = _rows(*_plan_bytes(model, len(times_ns), single), budget, int(model.good.sum()), max_batch)
        j = i + 1
        while j < len(sds) and j - i < r_max and (id(sds[j].omega), id(sds[j].delta), id(sds[j].phi),
                                                     sds[j].bad_atoms) == key:
            j += 1
        batch = _Batch(model, times_ns, streams[i:j], dtype, stats, initial_state)
        batch.on_state, batch.ids = on_state, list(range(i, j))
        part = batch.run()
        # P and <n_i n_j> are sums over rows (divided by the trajectory count below); per-trajectory <n_i> and leak
        # flags are concatenated in sample order (batches are consecutive runs i..j-1)
        out = part if out is None else {k: (out[k] + part[k] if k in ("P", "corr") else torch.cat([out[k], part[k]]))
                                        for k in out}
        stats["trajectories"] += j - i
        stats["batches"] += 1
        i = j
    n_traj = stats["trajectories"]
    return ref.NoisyResults(times_ns=times_ns, probabilities=(out["P"] / n_traj).cpu(), occupations=out["occ"],
                            correlations=(out["corr"] / n_traj).cpu(), leaked=out["leaked"], stats=stats)


def _budget(device: torch.device, memory_bytes: float | None) -> tuple[float, float, str]:
    """(bytes for a batch, bytes a single row may take, what that limit is) for _rows.

    memory_bytes (the user's budget) is both. CUDA default: GPU_FRACTION of the free memory for batches (headroom for
    the allocator's fragmentation across rows), SINGLE_ROW_FRACTION for a lone row. CPU default: 2 GB sets the batch
    size and one row always runs (no limit)."""
    if memory_bytes is not None:
        return memory_bytes, memory_bytes, "memory_bytes"
    if device.type == "cuda":
        # return the caching allocator's free blocks first (as rydberg_cheb_fast): mem_get_info does not count
        # them, and a run following another one would otherwise get smaller batches (found: turbo 2x slower)
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(device)[0]
        what = f"{SINGLE_ROW_FRACTION:.0%} of the {free / 2 ** 30:.1f} GiB free on the GPU"
        return ref.GPU_FRACTION * free, SINGLE_ROW_FRACTION * free, what
    return 2e9, math.inf, ""


def _rows(per_row: float, fixed: float, budget: tuple, n: int, max_batch: int | None) -> int:
    """Rows per batch: (budget - fixed) / per_row, at most max_batch; one row if none fits in the batch budget but one
    fits under the single-row limit; otherwise MemoryError now, not a CUDA out-of-memory error deep in a jump search."""
    batch_bytes, limit, what = budget
    rows = int((batch_bytes - fixed) // per_row)
    if rows < 1:
        if fixed + per_row > limit:
            gib = 2 ** 30
            raise MemoryError(
                f"{n} atoms: one trajectory needs {per_row / gib:.1f} GiB ({per_row / 2 ** n:.0f} bytes x 2^{n}) plus "
                f"{fixed / gib:.1f} GiB of output accumulators and H~ caches, more than the {limit / gib:.1f} GiB "
                f"available ({what}). Use single=True (half the bytes per row), fewer atoms, a larger GPU, or fewer "
                f"output times (each costs 2^n_total float64 twice).")
        rows = 1
    return min(rows, max_batch) if max_batch else rows


def _cache_bound(model, entry_bytes: Sequence[float]) -> tuple[int, float]:
    """(entries, spill bytes) bounding H~ caches (keyed by piece and active atoms, noisy_cheb._cache_entries entries)
    with entries of entry_bytes each: their bytes <= entries x sum(entry_bytes) + spill. Keys: the pieces, unbounded
    with leakage (new active sets). A cache holds at most min(keys, max(2, CACHE_BYTES / entry)) entries: <= keys x
    entry and <= max(2 entry, CACHE_BYTES), both below 2 entries + min(CACHE_BYTES, keys x entry). Leakage mixes entry
    sizes, which this may undercount (ponytail: a per-dimension count if that ever matters)."""
    keys = len(model.pieces) if not model.leak else math.inf
    spill = sum(min(ref.CACHE_BYTES, keys * e) for e in entry_bytes) if keys > 2 else 0
    return min(keys, 2), spill


def _plan_bytes(model, n_times: int, single: bool) -> tuple[float, float]:
    """(bytes per row, fixed bytes) of a batch of `model`. Per row: ROW_VECTORS vectors of 2^n. Fixed: the P
    accumulators (run_sequence_data's total and the batch's, n_times x 2^n_total float64 each) and the two H~ caches
    (_hams: 48 bytes per amplitude per entry, _interaction: 16) at their bound (_cache_bound)."""
    dim = 2 ** int(model.good.sum())
    entries, spill = _cache_bound(model, (48 * dim, 16 * dim))
    fixed = 2 * n_times * 2 ** model.n_total * 8 + entries * (48 + 16) * dim + spill
    return ROW_VECTORS * dim * (8 if single else 16), fixed


class _Batch:
    """R trajectories of one _Model, advanced segment by segment (all rows reach every segment end together).

    Layout: the states of a group of rows are one (R_g, 2^n) tensor, row b = trajectory b (noisy_cheb's psi). All rows
    of a group have the same active atoms, hence the same H~ (one step kernel, one spectral interval); rows differ
    only by their state, threshold self.thresholds[b], random stream self.rngs[b] and, after a jump inside the current
    segment, their own start time. A leak moves a row to the group of its new active set (smaller 2^n)."""

    on_state = None  # optional hook on the states at the output times (noisy_cheb.run_sequence_data), set by the caller
    ids = None  # index into the caller's samples of every row (for on_state)

    def __init__(self, model, out_times, rngs, dtype, stats, initial_state=None):
        self.model, self.out_times, self.rngs, self.dtype, self.stats = model, out_times, rngs, dtype, stats
        self.initial_state = initial_state
        self.device = model.device
        self.n_total = model.n_total
        self._hams: dict = {}

    def ham(self, p, active):
        """H~ of piece p (noisy_cheb._build's H~, with (center, w) shared by all pieces of this set of active atoms:
        the union of their intervals) and its batched step in self.dtype. The interaction part (diagonal, pair
        flips) is built once per coupling matrix; a piece only adds -sum delta_i n_i, Omega and phi."""
        # cache bounded as noisy_cheb._Model.ham: an entry holds ~3 complex 2^n vectors (48 bytes per amplitude)
        key = (p, active)
        if key not in self._hams:
            if len(self._hams) >= ref._cache_entries(48 * 2 ** int(sum(active))):
                self._hams.clear()
            self._hams[key] = self._build(p, active, self._common_bounds(active))
        return self._hams[key]

    def _interaction(self, p, active):
        """(bits, interaction diagonal, pairs, hop) of piece p's coupling matrix, cached per (matrix, active).

        The terms sum_k sum_{i<j} M_k[i,j] O_k(i) O_k(j) of noisy_cheb._build, split as there: diagonal O_k (n,
        |0><0|, Z) give the real diagonal sum M_k[i,j] o(x_i) o(x_j), o(b) = d0 + (d1 - d0) b; X / Y-like O_k
        (O_k|0> = o|1>, o^2 real) give pair flips |x> -> |x ^ e_i ^ e_j> of amplitude M o^2 when bits i, j are equal
        (00 <-> 11, `same`) and M |o|^2 when they differ (01 <-> 10, `differ`). Pieces of a time-dependent drive share
        the matrix (it changes only at the SLM-mask end), so this O(n^2 2^n) part is built once instead of per piece.
        The first entry ("bits") is index = arange(2^n): occupations are recomputed from it on the fly, not stored."""
        idx = np.nonzero(active)[0]
        mat = self.model.pieces[p][5][:, idx][:, :, idx]
        # key by value: equal matrices of different pieces hit the same entry (16 bytes per amplitude: index, diag)
        key = (mat.tobytes(), active)
        cache = self.__dict__.setdefault("_inter", {})
        if key not in cache:
            if len(cache) >= ref._cache_entries(16 * 2 ** len(idx)):
                cache.clear()
            n = len(idx)
            index = torch.arange(2 ** n, device=self.device)
            bit = lambda i: ref._occupation(index, n, i)  # noqa: E731  (on the fly: n float64 vectors not stored)
            diag = torch.zeros(2 ** n, dtype=torch.float64, device=self.device)
            same, differ = np.zeros((n, n)), np.zeros((n, n))
            for M, O in zip(mat, self.model.ops):  # as noisy_cheb._build
                M = np.triu(M, 1)
                if np.allclose(O, np.diag(np.diag(O))):
                    d0, d1 = np.diag(O).real
                    for i, j in zip(*np.nonzero(M)):
                        diag += M[i, j] * (d0 + (d1 - d0) * bit(i)) * (d0 + (d1 - d0) * bit(j))
                else:
                    same += M * (O[1, 0] ** 2).real
                    differ += M * abs(O[1, 0]) ** 2
            pairs = np.argwhere(np.abs(same) + np.abs(differ) > 0)
            hop = np.array([[same[i, j], differ[i, j]] for i, j in pairs]).reshape(-1, 2)
            cache[key] = (index, diag, pairs, hop)
        return cache[key]

    def _diagonal(self, p, active):
        """Real diagonal of H (interactions - sum_i delta_i n_i) and the Gershgorin radius of piece p."""
        idx = np.nonzero(active)[0]
        _, _, omega, delta, phi, _ = self.model.pieces[p]
        index, diag, pairs, hop = self._interaction(p, active)
        diag = diag.clone()  # the cached interaction diagonal stays untouched
        for i, a in enumerate(idx):
            diag -= delta[a] * ref._occupation(index, len(idx), i)
        # Gershgorin: every row of H has the same off-diagonal content, |Omega_i| / 2 per qubit flip and, per pair,
        # one of |same|, |differ| (the bits of x are either equal or not): bounded by max(|same|, |differ|)
        radius = float(np.abs(omega[idx]).sum() / 2 + (np.abs(hop).max(1).sum() if len(hop) else 0.0))
        return diag, radius

    def _common_bounds(self, active):
        """(center, w, rho) covering every piece for these active atoms (computed once).

        [e_min, e_max] = union over pieces p of the Gershgorin intervals [min diag_p - r_p, max diag_p + r_p]: it
        contains each piece's spectrum, so the series is exact for every piece with the same (center, w, rho). G does
        not depend on the piece, so beta_w, center.imag and the ellipse parameter rho follow as in noisy_cheb._build.
        Gain: a segment's coefficients depend only on (w * s, rho), so the equal-length steps of a drive share one
        Bessel table (_coef_cached). Cost: w >= each piece's own half-width, i.e. K ~ w s terms grow by the ratio
        (detuning sweeps widen the union most)."""
        cache = self.__dict__.setdefault("_bounds", {})
        if active not in cache:
            e_min, e_max = np.inf, -np.inf
            for p in range(len(self.model.pieces)):
                diag, radius = self._diagonal(p, active)
                e_min, e_max = min(e_min, float(diag.min()) - radius), max(e_max, float(diag.max()) + radius)
            n = int(sum(active))
            # G = sum_i g_loc(i) has spectrum sum_i [lam0, lam1]: centre n g_mid (an exact decay, center.imag),
            # half-width beta_w; beta = beta_w / w, ellipse rho = sqrt(1 + s) + sqrt(s) as in noisy_cheb._build
            lam = np.linalg.eigvalsh(self.model.g_loc)
            g_mid, beta_w = 0.5 * (lam[0] + lam[1]), 0.5 * n * (lam[1] - lam[0])
            w = max(0.5 * (e_max - e_min), beta_w, 1e-12)
            beta = beta_w / w
            s = 0.5 * (beta ** 2 + math.sqrt(beta ** 4 + 4 * beta ** 2))
            cache[active] = (complex(0.5 * (e_max + e_min), -n * g_mid), w, math.sqrt(1 + s) + math.sqrt(s))
        return cache[active]

    def _build(self, p, active, bounds):
        """noisy_cheb._build with the given (center, w, rho) and the cached interaction part."""
        from types import SimpleNamespace
        center, w, rho = bounds
        idx = np.nonzero(active)[0]
        n = len(idx)
        _, _, omega, delta, phi, _ = self.model.pieces[p]
        index, _, pairs, hop = self._interaction(p, active)
        diag_re, _ = self._diagonal(p, active)
        # H~ = (H_eff - center) / w stored as in noisy_cheb._build step 3: complex diagonal (H's real diagonal and
        # -i times the centred local G, a_loc = g_loc - g_mid 1, diagonal part), per-qubit flip amplitudes up =
        # <1|H~|0>, dn = <0|H~|1> (drive Omega e^{+-i phi} / 2 and -i a_loc's off-diagonal), real pair amplitudes.
        # Per piece: n detuning and n G vector terms, O(n 2^n), instead of noisy_cheb's O(n^2 2^n) rebuild.
        lam = np.linalg.eigvalsh(self.model.g_loc)
        a_loc = self.model.g_loc - 0.5 * (lam[0] + lam[1]) * np.eye(2)
        diag = ((diag_re - center.real) / w).to(torch.complex128)
        for i in range(n):
            diag += -1j * (a_loc[0, 0] + (a_loc[1, 1] - a_loc[0, 0]) * ref._occupation(index, n, i)) / w
        up = (omega[idx] / 2 * np.exp(1j * phi[idx]) - 1j * a_loc[1, 0]) / w
        dn = (omega[idx] / 2 * np.exp(-1j * phi[idx]) - 1j * a_loc[0, 1]) / w
        # built in float64 / complex128, rounded once to self.dtype (complex64: H~ entries carry a relative 6e-8)
        c = dict(dtype=self.dtype, device=self.device)
        real = torch.float32 if self.dtype == torch.complex64 else torch.float64
        step = _make_batched_step(diag.to(**c), torch.as_tensor(up, **c), torch.as_tensor(dn, **c),
                                  torch.as_tensor(hop / w, dtype=real, device=self.device), pairs, n)
        return SimpleNamespace(w=w, center=center, rho=rho, n=n), step

    def run(self) -> dict:
        """Advance all rows from 0 to the end; returns sums over rows of P and <n_i n_j>, per-row <n_i> and leaks."""
        model, R, T = self.model, len(self.rngs), len(self.out_times)
        n_total = self.n_total
        # first draw of every stream: the threshold r, as in noisy_cheb._Model.trajectory
        self.thresholds = np.array([g.random() for g in self.rngs])
        self.active = [model.good.copy() for _ in range(R)]
        self.leaked = np.zeros((R, n_total), bool)
        psi = torch.zeros(R, 2 ** int(model.good.sum()), dtype=self.dtype, device=self.device)
        psi[:, model.initial_index(self.initial_state, model.good)] = 1.0
        # rows are grouped by their set of active atoms (leakage shrinks it): all rows of a group share H~ and a
        # state dimension, so they evolve as one block
        groups = {tuple(model.good): (list(range(R)), psi)}  # active mask -> (rows, states), all at time t
        del psi  # groups holds it; this name would keep the initial block alive for the whole run
        self.res = dict(P=torch.zeros(T, 2 ** n_total, dtype=torch.float64, device=self.device),
                        corr=torch.zeros(T, n_total, n_total, dtype=torch.float64, device=self.device),
                        occ=torch.zeros(R, T, n_total, dtype=torch.float64),
                        leaked=torch.zeros(R, T, n_total, dtype=torch.bool))
        # segment ends common to every row: output times and piece boundaries, plus the round-off cap of
        # _max_segment_ns under non-Hermitian noise (no probe cap, unlike noisy_cheb: the end check needs no probes,
        # and _locate brackets long windows itself)
        ends = sorted({float(x) for x in self.out_times} | {float(p[1]) for p in model.pieces})
        t, j = 0.0, 0
        j = self._record(groups, t, j)
        for t1 in ends:
            if t1 <= t + 1e-9:
                continue
            p = next(k for k, piece in enumerate(model.pieces) if piece[0] <= t + 1e-9 < piece[1])
            while t < t1 - 1e-9:
                t2 = min(t1, t + self._max_segment_ns(groups, p))
                groups = self._segment(groups, p, t, t2)
                t = t2
            j = self._record(groups, t, j)
        return self.res

    def _max_segment_ns(self, groups, p):
        """Longest segment (ns) whose series keeps its round-off small: rho^(w s) <= ref.SERIES_GROWTH (complex64:
        SERIES_GROWTH_SINGLE) for every group.

        The series sums c_k T_k(H~) psi with ||T_k psi|| up to CROUZEIX rho^k ||psi|| and |c_k| ~ |J_k(w s)| (order 1
        up to k ~ w s), so its terms reach ~rho^(w s) ||psi|| while the sum, e^{-i H_eff s} psi, has norm <= ||psi||:
        the cancellation leaves ~eps rho^(w s) ||psi|| of round-off in the state and in the norm that decides the jumps.
        rho = 1 (Pauli noise, Hermitian H~ up to a constant decay): no cap. Integer ns when >= 1 ns, so that the
        equal-length pieces of a long segment share their Bessel table (_coef_cached)."""
        growth = SERIES_GROWTH_SINGLE if self.dtype == torch.complex64 else ref.SERIES_GROWTH
        # groups created by a leak inside this sub-segment enter the cap only from the next one (a reduced system has
        # a smaller w ln rho for Rydberg n.n / XY couplings; _check_contraction catches a violation)
        cap = min((1000 * math.log(growth) / (h.w * math.log(h.rho)) for h in
                   (self.ham(p, a)[0] for a in groups) if h.rho > 1), default=math.inf)
        return math.floor(cap) if 1 <= cap < math.inf else cap

    def _record(self, groups, t, j):
        while j < len(self.out_times) and abs(self.out_times[j] - t) < 1e-9:
            for active, (rows, psi) in groups.items():
                # rows are unnormalised between jumps (norm = survival weight): P = |psi|^2 / ||psi||^2 row by row,
                # embedded in the full basis (inactive atoms in bit 0), then summed over rows (P, corr)
                p = psi.abs().square().to(torch.float64)
                full = torch.zeros(len(rows), 2 ** self.n_total, dtype=torch.float64, device=self.device)
                full[:, ref._embedding(np.array(active), self.device)] = p / p.sum(1, keepdim=True)
                occ, second = ryd.moments(full, self.n_total)
                self.res["P"][j] += full.sum(0)
                self.res["corr"][j] += second.sum(0)
                self.res["occ"][rows, j] = occ.cpu()
                self.res["leaked"][rows, j] = torch.as_tensor(self.leaked[rows])
                if self.on_state is not None:  # opt-in hook: the states themselves, while they are at out_times[j]
                    self.on_state(j, [self.ids[int(r)] for r in rows], psi, np.array(active))
            j += 1
        return j

    def _segment(self, groups, p, t, t1):
        """All rows from t to t1 within piece p; rows that jump continue from their jump time.

        `pending` holds rows still short of t1 with their own current time (all equal to t at first; a row that jumped
        at t + tau restarts from there). Each pass propagates a group to t1 in one batched series: rows still above
        their threshold at t1 are done (the norm is non-increasing, so they did not jump on the way); the others get
        their jump located, applied, and go back to `pending` (possibly in another group after a leak)."""
        done: dict = {}
        pending = {a: (rows, psi, np.full(len(rows), t)) for a, (rows, psi) in groups.items()}
        while pending:
            active, (rows, psi, t_rows) = pending.popitem()
            h, step = self.ham(p, active)
            # one series, one column per row: psi_b(t1) = e^{-i H_eff (t1 - t_b)} psi_b. Shared coefficients when all
            # t_b = t (first pass); rows restarted after a jump have their own t_b, hence their own column
            end = self._propagate(h, step, psi, ((t1 - t_rows) / 1000)[:, None])[:, 0]  # (R_g, dim)
            norms = end.abs().square().sum(1).double().cpu().numpy()
            self.stats["segments"] += 1
            # exact test: N_b(t) = ||psi_b(t)||^2 is non-increasing (dN/dt = -2 <G> <= 0), so N_b(t1) > r_b means
            # N_b > r_b on all of [t_b, t1]: no jump; N_b(t1) <= r_b means a first crossing inside (N_b(t_b) > r_b)
            jumped = norms <= self.thresholds[rows]
            if (~jumped).any():
                keep = np.nonzero(~jumped)[0]
                self._add(done, active, [rows[k] for k in keep], end[keep])
            if not jumped.any():
                continue
            idx = np.nonzero(jumped)[0]
            jrows = [rows[k] for k in idx]
            # the jumped rows only: from their start state again (the end states are discarded), window [t_b, t1]
            tau, psi_tau = self._locate(h, step, psi[idx], (t1 - t_rows[idx]) / 1000, self.thresholds[jrows])
            # per row, noisy_cheb's random-number order: jump (operator choice, one draw, in complex128 on the row's
            # state, normalised), then the next threshold; the row re-enters `pending` at t_b + tau
            for k, row in enumerate(jrows):
                act = self.active[row]
                new = self.model._jump(psi_tau[k].to(torch.complex128), act, self.leaked[row], self.rngs[row],
                                       self.stats).to(self.dtype)
                self.thresholds[row] = self.rngs[row].random()
                self._add(pending, tuple(act), [row], new[None], t_rows[idx[k]] + 1000 * tau[k])
            del psi_tau, new  # applied: kept, they would sit beside the next pass's probe block
        return {a: (rows, torch.cat(states)) for a, (rows, states) in done.items()}

    @staticmethod
    def _add(store, active, rows, states, t_row=None):
        if t_row is None:  # done: (rows, [state blocks])
            old_rows, old = store.get(active, ([], []))
            store[active] = (old_rows + rows, old + [states])
        else:  # pending: (rows, states, times)
            if active in store:
                old_rows, old, old_t = store[active]
                store[active] = (old_rows + rows, torch.cat([old, states]), np.append(old_t, t_row))
            else:
                store[active] = (rows, states, np.array([t_row]))

    def _locate(self, h, step, psi, window_us, thresholds):
        """Jump times tau (us, from each row's start) and states there, for rows whose norm falls below its threshold
        within its window: probes, recursive bracketing when the window is long, interpolated root.

        Each pass runs one batched series from `start` (row b at time offset[b]) to the m + 1 Chebyshev-Lobatto nodes
        s_j = W_b (1 - cos(pi j / m)) / 2 of its window W_b, with m = noisy_cheb._probe_count(w max_b W_b) <=
        PROBES_MAX. N_b(s_j) is non-increasing in j; with k the first node at or below r_b, the crossing lies in
        [s_{k-1}, s_k]. Short window (w W_b <= noisy_cheb._probe_window(PROBES_MAX), noisy_cheb's segment cap):
        tau = root in that interval of the barycentric interpolant of N_b through the m + 1 nodes
        (noisy_cheb._interpolated_root [5]; m is at least noisy_cheb's count for this window, so the interpolation
        error is as small). Long window: the interpolant over
        it is not trusted; the bracket [s_{k-1}, s_k] (exact by monotonicity, ~pi W_b / (2 m) wide) becomes the next
        window, started from the state at s_{k-1}. Finally psi(tau) = one short series from the state at s_{k-1}."""
        J = len(thresholds)
        offset = np.zeros(J)
        tau = np.zeros(J)
        start = psi
        bracket_start = [None] * J  # state at the probe before the root
        left = np.zeros(J)  # time of that probe from the row start
        todo = np.arange(J)
        window = np.asarray(window_us, float).copy()
        while len(todo):
            # probes over each row's window (one batched series); a window too long for PROBES_MAX probes is only
            # bracketed (the norm is monotone, so the bracket is exact) and refined on the next pass
            # one m for all rows of the pass (the longest window sets it): shorter windows get more probes than needed
            m = min(ref.PROBES_MAX, ref._probe_count(h.w * window[todo].max()))
            nodes = window[todo, None] * (1 - np.cos(np.pi * np.arange(m + 1) / m)) / 2  # (rows, m + 1), increasing
            states = self._propagate(h, step, start, nodes)  # (len(todo), m + 1, dim)
            # one probe at a time: |psi|^2 of the whole (rows, m + 1, 2^n) block would be a second block beside it
            # (CPU: abs and square, 2 x 1/2 vector per probe; more on CUDA); each row's sum is the same reduction
            norms = torch.stack([states[:, j].abs().square().sum(1) for j in range(m + 1)], 1).double().cpu().numpy()
            refine, new_start = [], []
            for a, row in enumerate(todo):
                below = np.nonzero(norms[a] <= thresholds[row])[0]
                k = int(below[0]) if below.size else m  # round-off: the end check said "below"
                k = max(k, 1)  # N(s_0) > r: the crossing is never before s_1 (round-off guard)
                if h.w * window[row] <= ref._probe_window(ref.PROBES_MAX):
                    tau[row] = offset[row] + ref._interpolated_root(nodes[a], norms[a], thresholds[row], k - 1)
                    # a copy, not a view: a view would keep the whole (rows, probes, 2^n) block alive into the
                    # next refinement pass (two blocks at once: out of memory at n = 20)
                    bracket_start[row] = states[a, k - 1].clone()
                    left[row] = offset[row] + nodes[a, k - 1]
                else:  # long window: continue from the probe before the crossing, on the bracket
                    refine.append(row)
                    new_start.append(states[a, k - 1])
                    offset[row] += nodes[a, k - 1]
                    window[row] = nodes[a, k] - nodes[a, k - 1]
            todo = np.array(refine, int)
            # stack copies the bracket states; the views in new_start would otherwise keep this pass's whole
            # probe block alive through the next pass (as bracket_start's clone above)
            start = torch.stack(new_start) if new_start else None
            del states, new_start
        # psi(tau) from the probe before the crossing: a series over tau - s_{k-1} < one probe gap (few terms), one
        # column per row (offsets differ, so per-row coefficients); the norm there should equal r_b
        psi_tau = self._propagate(h, step, torch.stack(bracket_start), (tau - left)[:, None])[:, 0]
        dev = np.abs(psi_tau.abs().square().sum(1).double().cpu().numpy() - thresholds).max()
        self.stats["jump_norm_dev"] = max(self.stats["jump_norm_dev"], float(dev))
        return tau, psi_tau

    def _propagate(self, h, step, psi, offsets_us):
        """States (R, m, dim) at per-row offsets (R, m) (us) from psi (R, dim) under one piece."""
        # noisy_cheb._propagate for R rows: the ring holds (BLOCK, R, dim); with offsets shared by all rows (the
        # common case: every row goes to the same segment end) one coefficient table, cached, else one per row
        # Row b, column j: psi_b(s_bj) = e^{-i c s_bj} sum_k c_k(w s_bj) T_k(H~) psi_b. The T_k(H~) psi_b of all rows
        # come from one recurrence on the (R, dim) block (one step launch per k); only the coefficient table
        # c_k(alpha_bj), alpha = w s, is per row and column.
        R, dim = psi.shape
        alphas = h.w * np.asarray(offsets_us, float)
        shared = bool(np.all(alphas == alphas[:1]))
        if shared:
            # exact float equality is what makes the cache hit: offsets are differences of integer ns times, and
            # (w, rho) are common to all pieces (_common_bounds), so every equal-length step gives the same key
            coef = torch.as_tensor(_coef_cached(h.rho, tuple(alphas[0])), device=psi.device).to(self.dtype)  # (K, m)
        else:
            # (K, R, m): K set by the largest alpha (one Bessel cut for all columns); smaller ones: negligible tails
            c = ryd._coefficients(alphas.ravel(), h.rho)
            coef = torch.as_tensor(c[:, 0::2] + 1j * c[:, 1::2], device=psi.device).to(self.dtype).view(-1, *alphas.shape)
        n_terms, m = coef.shape[0], alphas.shape[1]
        # accumulated in place: (m, R, dim) with shared coefficients (one addmm_ per ring), (R, m, dim) otherwise
        # (one baddbmm_); an einsum would allocate a temporary as large as acc at every flush (2x the planned peak)
        acc = torch.zeros((m, R, dim) if shared else (R, m, dim), dtype=self.dtype, device=psi.device)
        block = min(BLOCK, n_terms)
        ring = torch.empty(block, R, dim, dtype=self.dtype, device=psi.device)
        ring[0] = psi
        norm0 = psi.norm(dim=1)
        if n_terms > 1:
            step(ring[0], None, ring[1])
        k0, done, i = 0, 0, 2
        # ring[i] = T_{k0 + i} psi; flush adds sum_{k in ring} c_k T_k psi to acc: shared, one GEMM
        # (m, b) @ (b, R dim) for all rows; per row, a batched GEMM (R: (m, b) @ (b, dim)). Then the guard of
        # noisy_cheb._propagate, ||T_k psi_b|| <= CROUZEIX rho^k ||psi_b|| [4], for the worst row.
        def flush(upto):
            c, block_ = coef[k0 + done:k0 + upto], ring[done:upto]
            if shared:
                acc.view(m, R * dim).addmm_(c.T, block_.reshape(upto - done, R * dim))
            else:
                acc.baddbmm_(c.permute(1, 2, 0), block_.permute(1, 0, 2))
            k = k0 + upto - 1
            growth = float((ring[upto - 1].norm(dim=1) / (ref.CROUZEIX * h.rho ** k * norm0)).max())
            self.stats["max_growth"] = max(self.stats["max_growth"], growth)
            # complex64: norms carry ~1e-7 relative round-off per step, accumulated over K terms; 1e-3 still
            # catches a wrong interval (its violation grows like a power of k, not by round-off)
            slack = 1e-3 if self.dtype == torch.complex64 else ref.GROWTH_SLACK
            if not growth <= 1 + slack:
                raise FloatingPointError(f"Chebyshev vectors exceed the ellipse bound ({growth:.3e})")

        # T_{k+1} = 2 H~ T_k - T_{k-1}; a full ring is flushed and its last two vectors restart it (k0 += block - 2)
        while k0 + i < n_terms:
            if i == block:
                flush(block)
                ring[0].copy_(ring[block - 2])
                ring[1].copy_(ring[block - 1])
                k0, done, i = k0 + block - 2, 2, 2
                continue
            step(ring[i - 1], ring[i - 2], ring[i])
            i += 1
        flush(min(i, n_terms - k0))
        del ring  # free before the norms of _check_contraction (a CUDA norm may take temporaries beside acc)
        self.stats["matvecs"] += n_terms - 1
        self.stats["row_matvecs"] += (n_terms - 1) * R
        # back from H~ to H_eff per (row, column): e^{-i Re(c) s} (long double angle) e^{Im(c) s} (G's centre: decay)
        s = np.asarray(offsets_us, float)
        phase = np.exp(-1j * np.longdouble(h.center.real) * s.astype(np.longdouble)).astype(complex)
        factor = torch.as_tensor(phase * np.exp(h.center.imag * s), device=psi.device).to(self.dtype)
        states = (acc.permute(1, 0, 2) if shared else acc).mul_(factor[:, :, None])  # (R, m, dim) view, no copy
        self._check_contraction(states, norm0)
        return states

    def _check_contraction(self, states, norm0):
        """Guard: ||e^{-i H_eff s} psi|| <= ||psi|| for every s (G >= 0), so an output norm above its input's by more
        than round-off means the series' cancellation destroyed the state (segment too long for its rho:
        _max_segment_ns) or the bounds are wrong. FloatingPointError instead of silently wrong jumps."""
        slack = 1e-3 if self.dtype == torch.complex64 else ref.GROWTH_SLACK  # as the ellipse guard of flush
        # one output at a time, as _locate's norms: a complex norm over the whole (R, m, 2^n) block may take
        # block-sized temporaries on CUDA
        norms = torch.stack([states[:, j].norm(dim=1) for j in range(states.shape[1])], 1)
        growth = float((norms / norm0[:, None]).max())
        if not growth <= 1 + slack:
            raise FloatingPointError(f"series output norm {growth:.3e} x its input's: round-off destroyed the state")


@lru_cache(maxsize=256)
def _coef_cached(rho: float, alphas: tuple) -> np.ndarray:
    """(K, m) complex c_k(alpha_j) = (2 - [k = 0]) (-i)^k J_k(alpha_j), cut where max_j |J_k| rho^k < 1e-16.

    The Bessel values come from Miller's backward recurrence in long double (rydberg_cheb_fast._bessel), O(K m)
    scalar work in numpy per call: for small registers as long as the series itself. A time-dependent drive gives
    hundreds of segments of the same length dt; with the common (w, rho) of _common_bounds they all share one key,
    so the table is computed once per (rho, alphas). 256 entries: tables are small (K x m complex)."""
    c = ryd._coefficients(np.array(alphas), rho)
    return c[:, 0::2] + 1j * c[:, 1::2]


# ---------------------------------------------------------------- batched step

if ryd.triton is not None:
    import triton.language as tl

    @ryd.triton.jit
    def _batched_kernel(cur_ptr, prev_ptr, diag_ptr, up_ptr, dn_ptr, bits_ptr, hop_ptr, out_ptr, dim, n_pairs,
                        N_BITS: tl.constexpr, RECURSION: tl.constexpr, BLOCK_SIZE: tl.constexpr,
                        TILES: tl.constexpr):
        """noisy_cheb._step_kernel for R rows sharing H~: flat grid of R * TILES programs.

        One launch = one Chebyshev term for all rows [6]: out_b = 2 H~ cur_b - prev_b (RECURSION) or H~ cur_b, b < R.
        Program pid handles row b = pid // TILES, basis states x in tile pid % TILES (BLOCK_SIZE = TILE consecutive
        x). Arrays are float views of complex ones (re, im interleaved), rows contiguous: amplitude x of row b at
        2 (b dim + x) (int64: R dim exceeds 2^31 at large n). H~ (diag, up, dn, bits, hop) has no row index: every
        row reads the same entries. For each x:
            (H~ cur)(x) = diag(x) cur(x) + sum_i a_i(x) cur(x ^ 2^{N_BITS-1-i})            (drive + local G)
                          + sum_p hop_p(x) cur(x ^ 2^{bi_p} ^ 2^{bj_p})                     (XX / YY pair flips)
        with atom i <-> bit N_BITS - 1 - i (atom 0 = most significant), a_i = up_i = <1|H~|0> when bit i of x is 1
        (the source x ^ 2^shift has it 0), dn_i = <0|H~|1> otherwise; hop_p = hop[p, 1] when the pair's bits differ
        (01 <-> 10) and hop[p, 0] when equal (00 <-> 11)."""
        pid = tl.program_id(0)
        r = pid // TILES
        offs = (pid % TILES) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        base = 2 * (r.to(tl.int64) * dim)  # start of row r in the interleaved float view
        cr = tl.load(cur_ptr + base + 2 * offs)
        ci = tl.load(cur_ptr + base + 2 * offs + 1)
        dr = tl.load(diag_ptr + 2 * offs)
        di = tl.load(diag_ptr + 2 * offs + 1)
        acc_r = dr * cr - di * ci  # complex product diag(x) cur(x), real and imaginary parts
        acc_i = dr * ci + di * cr
        for i in tl.static_range(N_BITS):  # unrolled: single-qubit flips of atom i
            shift = N_BITS - 1 - i
            src = offs ^ (1 << shift)
            target_one = ((offs >> shift) & 1) == 1
            kr = tl.where(target_one, tl.load(up_ptr + 2 * i), tl.load(dn_ptr + 2 * i))
            ki = tl.where(target_one, tl.load(up_ptr + 2 * i + 1), tl.load(dn_ptr + 2 * i + 1))
            sr = tl.load(cur_ptr + base + 2 * src)
            si = tl.load(cur_ptr + base + 2 * src + 1)
            acc_r += kr * sr - ki * si
            acc_i += kr * si + ki * sr
        for p in range(n_pairs):  # pair flips: bit positions (bi, bj) = N_BITS - 1 - (i, j), real amplitudes
            bi = tl.load(bits_ptr + 2 * p)
            bj = tl.load(bits_ptr + 2 * p + 1)
            # parity of bits bi, bj of x: 1 -> flip-flop amplitude (`differ`), 0 -> 00 <-> 11 amplitude (`same`)
            a = tl.where(((offs >> bi) ^ (offs >> bj)) & 1 == 1, tl.load(hop_ptr + 2 * p + 1), tl.load(hop_ptr + 2 * p))
            src = offs ^ ((1 << bi) | (1 << bj))
            acc_r += a * tl.load(cur_ptr + base + 2 * src)
            acc_i += a * tl.load(cur_ptr + base + 2 * src + 1)
        if RECURSION:  # T_{k+1} = 2 H~ T_k - T_{k-1}; else T_1 = H~ T_0
            acc_r = 2.0 * acc_r - tl.load(prev_ptr + base + 2 * offs)
            acc_i = 2.0 * acc_i - tl.load(prev_ptr + base + 2 * offs + 1)
        tl.store(out_ptr + base + 2 * offs, acc_r)
        tl.store(out_ptr + base + 2 * offs + 1, acc_i)


def _make_batched_step(diag, up, dn, hop, pairs, n):
    """step(cur, prev, out) on (R, 2^n) complex rows sharing H~ (noisy_cheb._make_step, batched)."""
    dim = 2 ** n
    device = diag.device
    differ = ref._parity_masks(pairs, n, device)  # built on the first torch step only
    up_c, dn_c = up.tolist(), dn.tolist()

    # torch version (CPU, small 2^n, or Triton failure): the same sums as the kernel on the whole (R, 2^n) block.
    # view(R, 2^i, 2, -1) splits x into (atoms < i, bit of atom i, atoms > i): index 0 / 1 of axis 2 is atom i in
    # |0> / |1>, so target |0> gets dn_i times the source with |1>, and conversely; a pair (i < j) is the double
    # flip of axes 2 and 4 of view(R, 2^i, 2, 2^(j-i-1), 2, -1). diag broadcasts over the rows.
    def torch_step(cur, prev, out):
        R = cur.shape[0]
        y = diag * cur
        for i in range(n):
            v, f = y.view(R, 2 ** i, 2, -1), cur.view(R, 2 ** i, 2, -1)
            v[:, :, 0].add_(f[:, :, 1], alpha=dn_c[i])
            v[:, :, 1].add_(f[:, :, 0], alpha=up_c[i])
        for p, (i, j) in enumerate(pairs.tolist()):
            flipped = cur.view(R, 2 ** i, 2, 2 ** (j - i - 1), 2, -1).flip((2, 4)).reshape(R, dim)
            y.addcmul_(torch.where(differ.get()[p], hop[p, 1], hop[p, 0]), flipped)
        if prev is None:
            out.copy_(y)
        else:
            torch.sub(y.mul_(2), prev, out=out)

    if not (diag.is_cuda and dim >= ryd.TILE and ryd.USE_TRITON):
        return torch_step
    # kernel inputs: pair atoms (i, j) as bit positions n - 1 - (i, j); complex vectors as interleaved float views
    bits = torch.as_tensor(n - 1 - pairs, dtype=torch.int32, device=device).reshape(-1, 2).contiguous()
    hop = hop.reshape(-1, 2).contiguous()
    real = [torch.view_as_real(x.contiguous()) for x in (diag, up, dn)]
    failed = False

    def step(cur, prev, out):
        nonlocal failed
        if not failed:
            try:
                # R * 2^n / TILE programs; the float32 / float64 kernel follows the tensors' dtype (Triton
                # specialises on it), so complex64 runs the same code in single precision
                tiles = dim // ryd.TILE
                _batched_kernel[(cur.shape[0] * tiles,)](
                    torch.view_as_real(cur), torch.view_as_real(cur if prev is None else prev), *real, bits, hop,
                    torch.view_as_real(out), dim, len(pairs), N_BITS=n, RECURSION=prev is not None,
                    BLOCK_SIZE=ryd.TILE, TILES=tiles, num_warps=ryd.WARPS)
                return
            except Exception as error:
                import warnings
                warnings.warn(f"Triton kernel failed ({error!r}): torch step instead (slow)", stacklevel=2)
                failed = True
        torch_step(cur, prev, out)
    return step


# ---------------------------------------------------------------- self-check

if __name__ == "__main__":
    import itertools
    import time
    import warnings

    from emu_base import HamiltonianType
    warnings.filterwarnings("ignore", message="long double is float64")
    rng0 = np.random.default_rng(0)
    relax, deph = np.sqrt(2.0) * np.array([[0, 1], [0, 0]], complex), np.sqrt(1.0 / 2) * np.diag([1.0, -1.0])
    n = 3
    J = np.triu(rng0.uniform(1, 5, (n, n)), 1)
    J = J + J.T
    fractions = np.linspace(0, 1, 9)
    cases = {
        "relaxation + dephasing, piecewise drive": ref._fake_sequence_data(
            n, rng0.uniform(1, 4, (8, n)), rng0.uniform(-2, 2, (8, n)), 0.0, J[None], [relax, deph],
            HamiltonianType.Rydberg),
        "general eff_noise, phase": ref._fake_sequence_data(
            n, 3.0, 1.0, rng0.uniform(0, 2 * np.pi, n), J[None], [1.5 * np.array([[0.3, 0.5 + 0.2j], [0.1j, -0.2]])],
            HamiltonianType.Rydberg),
    }
    for name, sd in cases.items():
        model = ref._Model(sd, torch.device("cpu"))
        out_times = model.output_times(fractions)
        n_traj = 12
        streams = [np.random.default_rng(s) for s in np.random.SeedSequence(5).spawn(n_traj)]
        reference = []
        for g in streams:
            st = dict(trajectories=0, jumps=0, leaks=0, segments=0, matvecs=0, jump_norm_dev=0.0, max_growth=0.0)
            reference.append(model.trajectory(out_times, g, st)[0])
        reference = torch.stack(reference)
        occ_ref = ryd.moments(reference, n)[0]
        for batch in (1, 5, None):  # same streams: identical trajectories whatever the batch
            res = run_sequence_data(itertools.repeat(sd, n_traj), fractions, seed=5, max_batch=batch)
            err = float((res.occupations - occ_ref).abs().max())
            print(f"{name}, batch {batch}: max |d<n>| vs noisy_cheb trajectory by trajectory = {err:.1e} "
                  f"(jumps {res.stats['jumps']}, batches {res.stats['batches']}, jump_norm_dev "
                  f"{res.stats['jump_norm_dev']:.1e})")
            assert err < 1e-8 and res.stats["jumps"] > 0, (name, batch, err)
        # Lindblad limit, single precision included
        exact = ref._dense_lindblad(model, out_times)
        occ_exact = torch.as_tensor(exact) @ ryd.moments(torch.eye(2 ** n, dtype=torch.float64), n)[0]
        for single in (False, True):
            t0 = time.perf_counter()
            res = run_sequence_data(itertools.repeat(sd, 3000), fractions, seed=1, single=single)
            sec = time.perf_counter() - t0
            mean, err = res.occupations.mean(0), res.occupations.std(0) / 3000 ** 0.5
            z = float(((mean - occ_exact).abs() / err.clamp(min=1e-3)).max())
            print(f"    3000 trajectories ({'complex64' if single else 'complex128'}, {sec / 3:.1f} ms/traj) vs dense "
                  f"Lindblad: max |<n_i> error| = {float((mean - occ_exact).abs().max()):.3f}, max z = {z:.1f}")
            assert z < 5, (name, single, z)
    print("self-check OK")
