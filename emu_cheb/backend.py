"""ChebBackend: a pulser EmulatorBackend running the Chebyshev engines of emu_cheb.solvers (README.md).

PulserData samples the sequence and its noise exactly as for emu-sv / emu-mps; all samples then go to ONE engine call
(the engines batch the trajectories and serve every output time with one Chebyshev series), and the engine's results
fill one pulser Results. backend.raw keeps the engine's own NoisyResults (per-trajectory occupations, statistics).

Path of ChebBackend(seq, config).run() (no algorithm of its own: the numerics are the engines', solvers/README.md):
1. PulserData (emu-base, as emu-sv / emu-mps): the time grid, drive samples, interaction matrices, noise samples and
   Lindblad operators, as one SequenceData per trajectory (`run`).
2. heisenberg= replaces each sample's interaction by a [Jxx, Jyy, Jzz] stack (`heisenberg_samples`).
3. The engine: "auto" takes the noiseless constant-H quench solvers when `quench_blocker` finds nothing against them,
   the batched trajectory engine noisy_cheb_turbo otherwise.
4. One engine call for all samples and all output times (`run_quench` or <engine>.run_sequence_data), with the
   OffDiagonal hook (observables.py) when an observable needs psi.
5. Each observable from the engine's averages (observables.diagonal_value) or from the hook (OffDiagonal.value), stored
   at the relative times emu-sv stores it at.

Basis (the engines', emu-sv's and emu-mps'): local index 0 = "g" (Rydberg) / "u" (XY), 1 = "r" / "d", i.e. bit 1 is
pulser's one_state; atom 0 = most significant bit of a basis index; the default start is all 0. Pulser's eigenbasis
tuples ("r", "g") / ("u", "d") are only labels here: no basis change happens in this layer.
"""
from __future__ import annotations

import dataclasses
import logging

import numpy as np
import torch
from pulser.backend import BitStrings, EmulatorBackend, Results

from emu_base import HamiltonianType, PulserData, is_evaluation_time

from .config import OFF_DIAGONAL, ChebConfig
from .solvers import heisenberg_cheb_fast, noisy_cheb, noisy_cheb_fast, noisy_cheb_turbo, rydberg_cheb_fast
from .observables import OffDiagonal, diagonal_value

# the trajectory engines, same run_sequence_data API and same trajectories (reference: same statistics)
NOISY = {"reference": noisy_cheb, "fast": noisy_cheb_fast, "turbo": noisy_cheb_turbo}


class ChebBackend(EmulatorBackend):
    """Emulates a pulser Sequence with the Chebyshev engines of emu_cheb.solvers: exact propagation (no time step, no
    truncation) of every trajectory, emu-mps' noise model.

    Args:
        sequence: the pulser Sequence. config: a ChebConfig. mimic_qpu: as emu-sv's SVBackend.

    After run(), `raw` holds the engine's noisy_cheb.NoisyResults: probabilities (T, 2^n), per-trajectory
    occupations (n_traj, T, n) for error bars, correlations (T, n, n), leaked flags, stats (incl. "optimization",
    the engine that ran).
    """

    default_config = ChebConfig(observables=[BitStrings(evaluation_times=[1.0])])
    raw = None

    def run(self) -> Results:
        """Emulates the sequence; returns one pulser Results (trajectory averages)."""
        config = self._config
        if not isinstance(config, ChebConfig):
            raise TypeError(f"ChebBackend needs a ChebConfig, got {type(config).__name__}")
        # PulserData samples the sequence as for emu-sv / emu-mps: target_times = the dt grid (ns) plus every
        # observable time; omega, delta, phi per atom at the midpoint of each grid step (PCHIP through pulser's 1 ns
        # samples, rad/us), i.e. a piecewise-constant drive; interaction_matrix(t) = the (1, n, n) [U] Rydberg or
        # (2, n, n) [C3, C6] XY stack (pulser's, or config.interaction_matrix), SLM-masked before the mask ends,
        # entries below interaction_cutoff zeroed. Noise: pulser draws the shot-to-shot samples (amplitude, detuning,
        # register, Doppler, SPAM bad atoms); get_sequences() yields each sample `reps` times sharing the same
        # tensors, n_trajectories in all; Lindblad operators come from the noise model, in the basis above.
        data = PulserData(sequence=self._sequence, config=config, dt=config.dt)
        results, self.raw = run_sequence_data(data.get_sequences(), config)
        return results

    @staticmethod
    def _run_from_sequence_data(sequences, config: ChebConfig) -> Results:
        """As emu-sv's / emu-mps', but taking ALL the SequenceData samples at once (one trajectory each): an iterable,
        where theirs take one SequenceData, and one Results that is already the trajectory average (theirs are
        averaged afterwards by pulser's Results.aggregate)."""
        return run_sequence_data(sequences, config)[0]


def run_sequence_data(sequences, config: ChebConfig) -> tuple[Results, noisy_cheb.NoisyResults]:
    """(Results, the engine's NoisyResults) of the SequenceData samples `sequences` (one trajectory each)."""
    sds = list(sequences)
    if config.heisenberg is not None:
        sds = heisenberg_samples(sds, config.heisenberg)
    sd0 = sds[0]
    grid = np.asarray(sd0.target_times, float)  # ns, the same for every sample
    fraction = grid / grid[-1]  # pulser's evaluation times are fractions of the duration
    # every observable at exactly the grid times emu-sv would store it at (PulserData put them on the grid);
    # is_evaluation_time also accepts config.default_evaluation_times for every observable, as in emu-sv
    due = {
        id(obs): [s for s in range(len(grid)) if is_evaluation_time(config, obs, fraction[s])]
        for obs in config.observables
    }
    # the engine's output times: the union over observables (one series serves them all); the end if none is due
    steps = sorted({s for ss in due.values() for s in ss}) or [len(grid) - 1]
    output = {s: j for j, s in enumerate(steps)}  # grid step -> engine output index
    use_gpu = torch.cuda.is_available() if config.gpu is None else config.gpu
    device = torch.device("cuda" if use_gpu else "cpu")
    # observables that need psi itself (Energy, Expectation, Fidelity, ...): the engine hands psi to the OffDiagonal
    # hook at each output time while it holds it; the others come from the probabilities the engine returns anyway
    off = [obs for obs in config.observables if isinstance(obs, OFF_DIAGONAL)]
    due_outputs = {key: [output[s] for s in ss] for key, ss in due.items()}
    hook = OffDiagonal(off, sds, grid[steps], config, due_outputs) if off else None  # psi only when asked for
    initial = initial_bits(config.initial_state, sd0)

    # Engine choice: the quench solvers (one real series from |0...0>, no trajectories) are exact and fastest, but
    # only for a noiseless, constant, real H from the ground state; quench_blocker names the first condition that
    # fails. "auto" then falls back to turbo, which handles any sequence and noise (solvers/README.md, "Engines").
    optimization = config.optimization
    if optimization in ("auto", "quench"):
        blocker = quench_blocker(sds, initial)
        if optimization == "quench" and blocker:
            raise ValueError(f'optimization="quench" cannot run this sequence: {blocker}')
        optimization = "turbo" if blocker else "quench"
    if optimization == "quench":
        raw = run_quench(sds, grid[steps], device, config.bounds, hook)
    else:
        # seed: the engines' jump thresholds and jump choices (Monte Carlo wave functions); noise samples were drawn
        # by pulser above. fast / turbo give trajectory k the stream SeedSequence(seed).spawn(n)[k], so they agree
        # trajectory by trajectory; reference draws from one default_rng(seed), so it agrees only statistically.
        kwargs = dict(seed=config.seed, device=device, initial_state=initial, on_state=hook)
        if optimization != "reference":  # the reference engine is complex128 only
            kwargs["single"] = config.single
        if optimization == "turbo":  # fast always uses Gershgorin bounds
            kwargs["bounds"] = config.bounds
        # fractions of grid points: the engines map them back to the nearest target time (_Model.output_times), i.e.
        # exactly grid[steps]; every SequenceData is one trajectory
        raw = NOISY[optimization].run_sequence_data(sds, fraction[steps], **kwargs)
    raw.stats["optimization"] = optimization
    raw.stats["off_diagonal_evaluations"] = hook.evaluations if hook else 0
    logging.getLogger("emulators").info(f"emu_cheb ({optimization}): {raw.stats}")

    # One Results holding trajectory averages, what emu-sv / emu-mps return after pulser's Results.aggregate of their
    # per-trajectory Results (mean for values, union of shots for BitStrings); times stored as fractions, as theirs.
    results = Results(atom_order=sd0.qubit_ids, total_duration=int(grid[-1]))
    for obs in config.observables:
        for s in due[id(obs)]:
            j = output[s]
            value = hook.value(obs, j) if isinstance(obs, OFF_DIAGONAL) else diagonal_value(obs, raw, j, config)
            results._store(observable=obs, time=float(fraction[s]), value=value)
    return results, raw


def heisenberg_samples(sds, couplings) -> list:
    """The samples with the Heisenberg interaction (README.md, "Hamiltonians"): a (3, n, n) stack as is (constant in
    time), or (Jx, Jy, Jz) times the sequence's own matrix U(t) (keeps e.g. an SLM mask). hamiltonian_type XY makes
    the engines read the 3-layer stack as [Jxx, Jyy, Jzz] (as _heisenberg in test/emu_cheb/validation/noisy_vs_emu_mps.py).

    H_int = sum_{i<j} Jxx_ij X_i X_j + Jyy_ij Y_i Y_j + Jzz_ij Z_i Z_j (Pauli matrices, rad/us, Z = +1 on local index 0,
    i.e. on "g" / "u"); only the upper triangle is read. Why XY: the engines choose the local operators O_k of
    sum_k M_k[i,j] O_k(i) O_k(j) by hamiltonian_type and stack depth (noisy_cheb._interaction_ops, as emu-base's
    interaction_ops): Rydberg means the single [U] on n; XY with 3 layers means Pauli X, Y, Z (with 2 layers, pulser's
    XY [C3, C6]). Only the interaction changes: drive, phase, Lindblad operators, bad atoms and eigenstates stay the
    sequence's: the drive sum_i Omega_i / 2 (cos phi_i X_i + sin phi_i Y_i) - delta_i n_i (noisy_cheb) is unchanged.
    (3,): base(t)[0] is the first layer of the sample's own stack, U = C6 / r^6 of a Rydberg sequence or C3 / r^3 of
    an XY one (its C6 layer is dropped), with the SLM mask and interaction_cutoff already applied by PulserData.
    (3, n, n): used as given at all times (no SLM mask, no cutoff)."""
    J = torch.as_tensor(couplings, dtype=torch.float64)
    n = len(sds[0].qubit_ids)
    if J.ndim == 3 and J.shape[1] != n:
        raise ValueError(f"the heisenberg stack is {tuple(J.shape)} for {n} atoms")

    def replace(sd):  # SequenceData is frozen: a copy with the new interaction callable t (ns) -> (3, n, n)
        if J.ndim == 3:
            matrix = lambda t: J  # noqa: E731
        else:
            base = sd.interaction_matrix
            matrix = lambda t: J[:, None, None] * base(t)[0].real.double()  # noqa: E731
        return dataclasses.replace(sd, interaction_matrix=matrix, hamiltonian_type=HamiltonianType.XY)

    return [replace(sd) for sd in sds]  # omega / delta / phi tensors kept: the engines still batch identical samples


def initial_bits(state, sd) -> str | None:
    """Bitstring (atom 0 first, "1" = excited) of a basis-state initial StateVector; None for the default (ground).

    The engines start every trajectory from one basis index (noisy_cheb._Model.initial_index), hence basis states only.
    emu-sv's StateVector indexes as the engines do ("g" / "u" -> 0, "r" / "d" -> 1, atom 0 = most significant bit,
    StateVector.from_state_amplitudes), so the index of the one non-zero amplitude, written on n bits, is the state;
    its phase is a global phase. The atom-count and state-preparation errors are emu-sv's (SVBackendImpl, same
    messages): with SPAM preparation errors the bad atoms are removed per sample, which a given start contradicts."""
    if state is None:
        return None
    n = len(sd.qubit_ids)
    if state.data.dim() != 1:
        raise NotImplementedError("emu_cheb starts from a basis state vector, not a density matrix")
    if state.n_qudits != n:
        raise ValueError(f"Mismatch in number of atoms: initial state has {state.n_qudits} and the sequence has {n}")
    if sd.state_prep_error > 0:
        raise NotImplementedError("Initial state and state preparation error can not be together.")
    nonzero = torch.nonzero(state.data.abs() > 1e-12).flatten()
    if len(nonzero) != 1:
        raise NotImplementedError("emu_cheb starts from a basis state: the initial state needs one non-zero amplitude")
    return format(int(nonzero[0]), f"0{n}b")


def quench_blocker(sds, initial) -> str | None:
    """Why the quench solvers cannot run these samples, or None if they can (README.md, "Engines").

    The quench solvers (rydberg_cheb_fast, heisenberg_cheb_fast) propagate ONE constant, real symmetric H from
    |0...0> with one real Chebyshev series for all times; each check below is one of these assumptions.
    SPAM readout errors do not block: they act on BitStrings only, after the run."""
    sd = sds[0]
    # Lindblad operators need trajectories; SPAM preparation removes atoms per sample; PulserData gives each
    # shot-to-shot sample its own omega tensor (repeats of one sample share it), so distinct ids = distinct H
    if sd.lindblad_ops or sd.state_prep_error > 0 or len({id(s.omega) for s in sds}) > 1:
        return "noise (Lindblad or shot-to-shot)"
    if initial is not None and "1" in initial:  # the solvers start from |0...0> only
        return "the initial state is not all ground"
    if bool((torch.as_tensor(sd.phi).real != 0).any()):  # phi puts sin(phi) Y in H: complex, the series is real
        return "a non-zero laser phase (the quench solvers need a real H)"
    # _Model merges consecutive grid steps with equal omega, delta, phi and interaction into pieces: one piece = one H
    if len(noisy_cheb._Model(sd, torch.device("cpu")).pieces) != 1:
        return "a time-dependent drive or interaction (pulse shape, SLM mask)"
    return None


def run_quench(sds, times_ns, device, bounds, hook) -> noisy_cheb.NoisyResults:
    """The noiseless constant-H run by rydberg_cheb_fast (Rydberg) or heisenberg_cheb_fast (Heisenberg stack, pulser
    XY), as a NoisyResults whose trajectories are all this one (the samples are identical). Probabilities at every
    output time; psi only through the solver's on_state hook, i.e. while the series holds it (no T x 2^n states).

    Pulser's XY mode [C3, C6] is a Heisenberg H up to a constant (a global phase): C3 (X X + Y Y) / 2 is
    Jxx = Jyy = C3 / 2, and with |u><u| = 1 - n, C6 (1 - n_i)(1 - n_j) = C6 / 4 Z_i Z_j - C6 / 2 (n_i + n_j) + const,
    i.e. Jzz = C6 / 4 and delta_i -> delta_i + sum_j C6_ij / 2 (as heisenberg_cheb_fast.rydberg_as_heisenberg)."""
    # the one piece (quench_blocker): per-atom omega, delta (n,) in rad/us, phi = 0, and the interaction stack in
    # the engines' layout: [U], [C3, C3, C6] (pulser XY, expanded by _Model) or [Jxx, Jyy, Jzz]
    model = noisy_cheb._Model(sds[0], device)
    _, _, omega, delta, _, mat = model.pieces[0]
    n = model.n_total
    if len(mat) == 1:  # Rydberg: J n n
        solver, J = rydberg_cheb_fast, mat[0]
    elif np.allclose(model.ops[2], np.diag([1.0, 0.0])):  # pulser XY: [C3, C3, C6] on (X/sqrt2, Y/sqrt2, |u><u|)
        solver, J = heisenberg_cheb_fast, np.stack([mat[0] / 2, mat[1] / 2, mat[2] / 4])
        delta = delta + mat[2].sum(-1) / 2
    else:  # Heisenberg stack [Jxx, Jyy, Jzz] on (X, Y, Z)
        solver, J = heisenberg_cheb_fast, mat
    # Same H as the noisy engines' (noisy_cheb module docstring): Omega_i / 2 X_i - delta_i n_i + the interaction;
    # one realization (R = 1, the [None]s), since every sample is the same noiseless one.
    stats: dict = {}
    active = np.ones(n, bool)  # no bad or leaked atoms without noise: the hook's embedding is the identity
    out = solver.evolve(
        J[None],
        omega[None],
        delta[None],
        np.asarray(times_ns) / 1000,  # us
        device=device,
        stats=stats,
        bounds=bounds,
        on_state=(lambda j, psi: hook(j, [0], psi, active)) if hook else None,  # psi (1, 2^n): one realization
    )[:, 0]  # (T, 2^n) probabilities
    occupations, correlations = rydberg_cheb_fast.moments(out, n)  # <n_i>, <n_i n_j> = sums of P over basis states
    # dressed as R identical trajectories (expand: a view, no copies), so that diagonal_value's trajectory averages
    # and its BitStrings shot count (num_shots x R) are what the noisy engines would give for R noiseless samples
    R = len(sds)
    return noisy_cheb.NoisyResults(
        times_ns=np.asarray(times_ns),
        probabilities=out.cpu(),
        occupations=occupations.cpu()[None].expand(R, -1, -1),
        correlations=correlations.cpu(),
        leaked=torch.zeros(R, len(times_ns), n, dtype=torch.bool),
        stats=stats,
    )
