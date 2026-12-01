# emu_cheb for the emu-sv team: what was done, and how to bring it into emu-sv

emu_cheb is an emu-sv-style backend: `ChebBackend(sequence, ChebConfig(...)).run()` returns a pulser `Results`. It
reads the same `PulserData` samples as emu-sv, builds the same Hamiltonian with the same basis and noise operators,
and stores the same full state vector of $2^n$ amplitudes. **The only difference is how the state is moved forward in
time.** This page lists each technique in one row: what it does in plain words, its measured gain, and a link to the
code. The derivations are in [ALGORITHMS.md](ALGORITHMS.md); the validation and timing tables are in
[solvers/README.md](solvers/README.md).

**Headline** (n = 20 atoms, one A100, measured): against the fastest emu-sv or emu-mps run, 270–280× faster for
noiseless XY and Heisenberg, 44× for Rydberg, and 22–95× with FRESNEL's noise model. There is no time-step error:
results agree with emu-sv to $10^{-10}$. Like emu-sv, memory is the limit: about 26 atoms on 40 GB.

**Where the speed comes from**, most to least important:
1. **One Chebyshev series for every output time.** For a constant Hamiltonian the whole evolution is computed once
   and read out at every output time (A2).
2. **Many trajectories in one block.** With noise, trajectories are evolved together instead of one after another (B2).
3. **Fused Triton kernels.** The inner loop is a hand-written GPU kernel that reads memory once per step (A7).

One warning: replacing Krylov by Chebyshev for a single `dt` step (A1) was never timed on its own. The numbers above
come from the three points, not from the step method itself.

---

## 0. Already written as emu-sv code (in this repository)

emu-sv in this repository already runs XY (pulser's `mw_global`) and Heisenberg interactions, with one convention
shared with emu-mps. Diff against upstream: about 290 lines. `pytest test/emu_sv`: 147 passed.

* **One way to describe an interaction.** `interaction_ops` and `interaction_stack` moved from emu-mps into emu-base:
  [pulser_adapter.py#L31](../emu_base/pulser_adapter.py#L31). An interaction is a stack of layers; each layer is a
  coupling matrix plus the single-atom operator it applies on both atoms of a pair
  ($\sum_k\sum_{i<j}M_k[i,j]\,O_k(i)O_k(j)$). One layer is Rydberg, two is XY, three is Heisenberg.
* **emu-sv's Hamiltonian reads that stack.** Layers whose operator is diagonal go into `diag`, as the Rydberg term
  always did. Layers whose operator flips atoms (XX, YY) become one 4×4 operator per coupled pair:
  [hamiltonian.py#L20-L68](../emu_sv/hamiltonian.py#L20-L68). The Lindbladian uses the same helpers. For Rydberg the
  code computes exactly what it did before.
* **A latent bug fixed.** `interaction_matrix(t)[0]` kept only the first layer; for XY it would have silently dropped
  the $C_6$ term: [sv_backend_impl.py#L186](../emu_sv/sv_backend_impl.py#L186).
* **`SVConfig(heisenberg=...)`.** A (3, n, n) stack of couplings, or three numbers that scale the sequence's own
  matrix: [sv_backend.py#L52](../emu_sv/sv_backend.py#L52).
* **Gradients** refuse a stack instead of returning wrong numbers:
  [torch.py#L295](../emu_sv/time_evolution/torch.py#L295).
* **Basis.** emu-mps and emu-sv accept pulser's XY basis `("u", "d")`.

---

## 1. Noiseless propagation

| # | Technique | What it does | Measured gain | Code |
|---|---|---|---|---|
| A1 | **Chebyshev series instead of Krylov** | $e^{-iHt}$ is written as a sum of Chebyshev polynomials of $H$ applied to the state: $e^{-ict}\sum_k c_k(t)\,T_k(\tilde H)\psi$, $\tilde H=(H-c)/w$. Each term is one product of $H$ with a vector, from a three-term recurrence. No Krylov basis to store or orthogonalise, no tolerance to tune: the series is cut where the weights drop below $10^{-16}$, after about $wt$ terms. | not measured alone | [`_series`](solvers/rydberg_cheb_fast.py#L591), [`_coefficients`](solvers/rydberg_cheb_fast.py#L574) |
| A2 | **One series for all output times** | The vectors $T_k(\tilde H)\psi$ do not depend on time; only the scalar weights $c_k(t)$ do. So each vector is computed once and added, with a different weight, into one accumulator per output time (one small matrix product every 32 terms). Ten output times cost the same as one, where emu-sv pays one Krylov evolution per `dt` step. | the main quench gain: 0.10–1.4 s at n = 20–24, where emu-mps takes 68–129 s | [`_series`](solvers/rydberg_cheb_fast.py#L591) |
| A3 | **Spectral bounds with a safety check** | The series needs an interval containing all eigenvalues of $H$. Gershgorin gives one for free from `diag` and $\sum\lvert\Omega_i\rvert/2$ (plus pair terms). Optionally 60 Lanczos steps give a tighter one, hence fewer terms. A too-small interval would make the series blow up, so the code checks $\lVert T_k\rVert\le1$ and reruns with Gershgorin if it fails. | Lanczos: 11–31 % fewer terms (up to 7× at n = 16) | [`_lanczos_interval`](solvers/rydberg_cheb_fast.py#L481), [`_hamiltonian`](solvers/heisenberg_cheb_fast.py#L399) |
| A4 | **Accurate Bessel values** | The weights are Bessel functions $J_k(wt)$. scipy's `jv` is off by up to $4\times10^{-14}$ at large arguments, which shows in the result. Miller's backward recurrence in long double is exact. | accuracy | [`_bessel`](solvers/rydberg_cheb_fast.py#L518) |
| A5 | **Real arithmetic** | With zero laser phase and a basis-state start, $H$ and the start are real, so every $T_k$ is real float64. A laser phase is applied afterwards as a diagonal phase $e^{i\sum\phi_in_i}$ on the amplitudes. | 2× memory and traffic | [`_phases`](solvers/rydberg_cheb_fast.py#L584) |
| A6 | **One kernel for Rydberg, XY and Heisenberg** | XY and Rydberg are rewritten as a Heisenberg interaction plus a shift of the detunings (XY: $J^{xx}=J^{yy}=C_3/2$, $J^{zz}=C_6/4$; Rydberg: $n_in_j=(1-Z_i-Z_j+Z_iZ_j)/4$). With atom $i$ as bit $i$ of the index, ZZ is a sign on the diagonal and XX + YY flips two bits with amplitude $J^{xx}\mp J^{yy}$, the sign set by whether the two bits are equal. One real symmetric kernel serves all three, as a gather with no atomic writes. | code reuse | [`rydberg_as_heisenberg`](solvers/heisenberg_cheb_fast.py#L339), [`_step_kernel`](solvers/heisenberg_cheb_fast.py#L86) |
| A7 | **Fused Triton step** | One kernel computes a whole recurrence step, `out = 2·(H·cur) − prev`, with the diagonal, the bit flips and the pair flips read in one pass over memory, no temporaries. The CPU fallback is the reshape-and-flip trick emu-sv uses, $(2^i,2,2^{n-1-i})$. | most of the GPU gain | [`_step_kernel`](solvers/rydberg_cheb_fast.py#L177), [`_make_step`](solvers/rydberg_cheb_fast.py#L439) |
| A8 | **Memory planner** | If the accumulators for all output times do not fit, the output times are split into segments, and finished output can wait in host memory (cgroup limits are read). | runs at n = 26 | [`_plan`](solvers/rydberg_cheb_fast.py#L645) |
| A9 | **Unitarity check** | Probabilities must sum to 1 within $\max(10^{-12},\epsilon K)$ for a $K$-term series, otherwise the run stops. Series longer than $2\times10^6$ terms are refused. | safety | [`norm_tol`](solvers/rydberg_cheb_fast.py#L201) |

**When this path runs.** Only with no noise, one sample, a basis-state start, zero laser phase and a constant drive.
[`quench_blocker`](backend.py#L197) checks these five conditions and says which one fails;
[`run_quench`](backend.py#L218) runs the series.

---

## 2. Noise: Monte Carlo trajectories

The method is emu-sv's: the state evolves under $H_{\rm eff}=H-iG$ so its norm decays, a jump happens when the
squared norm reaches a random threshold $r$, and the jump operator is drawn from the weights $\lVert L\psi\rVert^2$.
What changes is only how the work is organised. [noisy_cheb.py](solvers/noisy_cheb.py) is the one-trajectory
reference, written for clarity; [noisy_cheb_turbo.py](solvers/noisy_cheb_turbo.py) is the production engine, and it
reproduces the reference trajectory by trajectory.

| # | Technique | What it does | Measured gain | Code |
|---|---|---|---|---|
| B1 | **Chebyshev for the non-Hermitian $H_{\rm eff}$** | The series identity holds for any matrix; what has to be checked is convergence. The eigenvalues are bounded in a rectangle (real part from Gershgorin, imaginary part from the decay rates), which gives a known growth factor $\rho$ per term ($\rho=1$ for pure dephasing, at most 2.89; Bernstein ellipse + Crouzeix–Palencia, $\lVert T_k\rVert\le(1+\sqrt2)\rho^k$). The bound is checked at run time: a violation raises instead of returning a wrong number. Segments are capped at $\rho^{w\Delta}=10^4$ because round-off grows with it. | exact, no tolerance knob | [`CROUZEIX`, `SERIES_GROWTH`](solvers/noisy_cheb.py#L127), [`_propagate`](solvers/noisy_cheb.py#L785), [`_check_contraction`](solvers/noisy_cheb_fast.py#L630) |
| B2 | **Batched trajectories** | Trajectories that share $H$ are the rows of one $(R,2^n)$ block; one kernel launch per term advances all of them. Each row keeps its own threshold, random stream and clock. Small systems are launch-bound, so $R$ trajectories cost about the same as one. | 17–23× at n = 8–12, 1.5× at n = 20 (with B3) | [`_Batch`](solvers/noisy_cheb_fast.py#L249), [`_batched_kernel`](solvers/noisy_cheb_fast.py#L661) |
| B3 | **Jump test at segment ends** | The norm never increases, so a row jumped inside a segment if and only if its norm at the end is below its threshold. All rows go to the segment end first; only the few that jumped are propagated again to find the time. emu-sv already does this per `dt` step for one trajectory; here it is per row and per segment. | (in B2) | [`_segment`](solvers/noisy_cheb_fast.py#L450) |
| B4 | **Locating the jump without repeated Krylov calls** | Either one series gives the state at many probe times at once (only the weights differ) and the norm is interpolated between them, or Newton's method with the exact derivative $dN/dt=-2\langle\psi\lvert G\rvert\psi\rangle$, which comes for free from the state, inside a bisection bracket. Both replace Brent, where every evaluation is a Krylov run. Jump times to about $10^{-13}$. | with B5 and B7: 2.3–3.5× over B2 at n = 8–12 | [`_locate`](solvers/noisy_cheb_fast.py#L502), [`_locate_newton`](solvers/noisy_cheb_turbo.py#L728), [`_expect_g`](solvers/noisy_cheb_turbo.py#L690) |
| B5 | **Batched jumps** | The jump-operator weights of all rows come from one reduction, and rows that drew the same operator are updated together. | (in B4) | [`_jump_batch`](solvers/noisy_cheb_turbo.py#L783) |
| B6 | **One H per row (shot-to-shot noise)** | Shot-to-shot noise (amplitude, detuning, Doppler, positions) gives every sample its own $H$. Each row carries its own diagonal, drive and pair amplitudes, so these samples share one block too; bounds and Bessel tables are the union over rows. | 12–14× at n = 8–12 | [`_build_rows`](solvers/noisy_cheb_turbo.py#L441), [`_rowwise_kernel`](solvers/noisy_cheb_turbo.py#L922) |
| B7 | **Single-launch series** | For up to 12 atoms ($2^n\le4096$) the state fits in one thread block's registers, so one launch runs the full series with one barrier per term. | dominant at small n | [`_series_kernel`](solvers/noisy_cheb_turbo.py#L966) |
| B8 | **Reuse across pieces of the pulse** | One spectral interval per set of active atoms, so the weights depend only on $(w\Delta,\rho)$ and are cached. The interaction part of $H$ is rebuilt only when the SLM mask changes; each piece adds only drive and detuning ($O(n2^n)$ instead of $O(n^22^n)$). | fewer setups | [`_common_bounds`](solvers/noisy_cheb_fast.py#L328), [`_coef_cached`](solvers/noisy_cheb_fast.py#L644), [`_interaction`](solvers/noisy_cheb_fast.py#L279) |
| B9 | **After a leak, drop the atom** | Once an atom has leaked, nothing acts on it any more, so the row continues on $n-1$ atoms with half the memory. | memory | [`_split_lindblad`](solvers/noisy_cheb.py#L521) |
| B10 | **Shortcut for dephasing and depolarising** | For these channels $L^\dagger L\propto\mathbb 1$, so the jump rate does not depend on the state. All jump times and operators are drawn up front as a Poisson process, and each interval between jumps is an ordinary noiseless series. No root finding at all. | no root finding | [`evolve_noisy`](solvers/heisenberg_cheb_fast.py#L208), [`_draw_kicks`](solvers/heisenberg_cheb_fast.py#L445) |
| B11 | **Reproducible random numbers** | Each trajectory gets its own stream from `SeedSequence(seed).spawn`, so results do not depend on batch size, memory or engine. emu-sv draws from Python's global `random`. | reproducibility | [`run_sequence_data`](solvers/noisy_cheb_fast.py#L138) |
| B12 | **Exact SPAM readout** | Readout errors are applied as a classical channel on the averaged probabilities, $P'=C^{\otimes n}P$, one atom at a time, instead of flipping sampled bits. Averages are exact, not sampled. | exact readout averages | [`readout`](solvers/noisy_cheb.py#L278) |
| B13 | **Optional single precision** | complex64 halves the memory traffic; the jump decisions stay in double. Means agree within about $5\times10^{-7}$. | 1.4–1.9× | `single=True` |
| B14 | **Memory planner with an up-front error** | Rows per batch come from a model of the peak memory. A run that cannot fit raises `MemoryError` before starting, not a CUDA OOM halfway through. An always-on test checks the model against the measured peak. | no late OOM | [`_rows`](solvers/noisy_cheb_fast.py#L211), [`_plan_bytes`](solvers/noisy_cheb_fast.py#L239) |

---

## 3. Validation assets the team can reuse

* **Dense references.** Small dense implementations of quantum jumps and of the Lindblad equation:
  [noisy_cheb.py#L839-L950](solvers/noisy_cheb.py#L839). Single trajectories agree with them to
  $\le4\times10^{-15}$; averages agree within 3 standard errors.
* **emu-mps agreement.** Every noise channel and FRESNEL's full model agree with emu-mps within the statistics:
  [solvers/README.md, Validation](solvers/README.md#validation).
* **Stress suite.** Random 1D/2D/3D registers, drives and noise, checked against the dense references and emu-sv.
  It found three real bugs, now fixed and covered by tests:
  [test/emu_cheb/test_stress.py](../test/emu_cheb/test_stress.py), tiers `EMU_CHEB_STRESS=light|heavy`.
* **Suspected emu-base bug**, affecting emu-mps and emu-sv too: for `eff_noise` 3×3 operators only the {g, r} block
  is converted to emu's basis order, so a leakage operator $\lvert x\rangle\langle r\rvert$ arrives as
  $\lvert x\rangle\langle g\rvert$ (`emu_base/jump_lindblad_operators.py`).

Not relevant to emu-sv: NMR free-induction decays ([fid_cheb.py](solvers/fid_cheb.py): typicality with ±1 vectors,
conserved-part subtraction).

---

## 4. Suggested path into emu-sv

**The approach.** Do not move emu_cheb into emu-sv. Keep it as it is, as the exact reference, and add a stack of
small pull requests to emu-sv. Each PR is opt-in and leaves the default unchanged, so the existing emu-sv tests prove
nothing broke; each is also checked against emu_cheb's numbers. Line counts are estimates.

**Order of value:** PR 2 first (that is where the noiseless speed is, and it does not touch the stepping loop); PR 1
is its building block. PR 3 is the only one that changes how emu-sv runs, so it comes last, and only if 1.5× at
n = 20 is worth it.

| PR | Content | Touches in emu-sv | Size |
|---|---|---|---|
| 0 | XY / Heisenberg (§0, done) | `hamiltonian.py`, `lindblad_operator.py`, `sv_backend*.py`, `sv_config.py`, plus emu-base/emu-mps | ~290 lines, exists |
| 1 | `cheb_exp(op, v, t, bounds)` next to `krylov_exp`, called with the `op` emu-sv already builds (A1, A3, A4); `SVConfig(propagator="chebyshev")`, used by `EvolveStateVector` only; gradients keep Krylov. Check: against `krylov_exp` to 1e-12 and dense `matrix_exp` at n ≤ 6. | one new file in `emu_base/math`, one branch in the stepper | ~80 |
| 2 | Quench path: when `quench_blocker` passes, one series for every evaluation time (A2), calling the existing observable callbacks per time. Check: same `Results` as Krylov on the example notebooks to 1e-8; 16-atom quench today 4.3 s (emu-sv) vs 0.43 s (emu_cheb) on CPU. | one new file, one `if` in `SVBackend.run` | ~150 (torch only) |
| 3 | Batched Monte Carlo for samples sharing H (B2, B3, B11): the state becomes $(2^n,R)$, each column has its own threshold and random stream, only the columns that jumped are located; callbacks run per column on a `StateVector` view. Check: `R = 1` reproduces today's trajectory bit for bit; `R > 1` within 3 standard errors of emu-sv and emu_cheb. | `RydbergHamiltonian` views get a trailing `-1` axis and `diag[:, None]` (a no-op for today's vectors); a new `EvolveMonteCarloBatched`; grouping in `SVBackend.run` | ~200 |
| later | B1 (Chebyshev for $H_{\rm eff}$, so PR 3 can use PR 1's propagator), B4–B7, Triton kernels (A7), complex64 | per item, ~100 lines each | — |
