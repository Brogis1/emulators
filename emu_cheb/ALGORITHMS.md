# emu_cheb algorithms, step by step

This document walks through every algorithm in `emu_cheb`, from a pulser sequence to pulser `Results`, in the order
the code runs them. Each step names the function that implements it; the code comments carry the same derivations
line by line (each module docstring has its own reference list). The API is in [README.md](README.md); validation and timings are in
[solvers/README.md](solvers/README.md).

## Summary: what differs from emu-sv

emu_cheb and emu-sv start from the same place:
* the same pulser samples (emu-base's `PulserData`);
* the same Hamiltonian, basis and noise operators;
* the same state vector of $2^n$ amplitudes.

Only the way the state is moved forward in time differs:

| | emu-sv | emu_cheb |
|---|---|---|
| **Time step** | Krylov exponential, one step of `dt` at a time, accurate to `krylov_tolerance` | Chebyshev series $e^{-iHt}=\sum_k c_k(t)\,T_k(H)$, exact to round-off (§3) |
| **Several output times** | one evolution step after another | **one series for all times**: only the scalar weights $c_k(t)$ depend on $t$ (§3.5) |
| **Pulse shapes** | Krylov per `dt` step | one series per constant piece of the drive (same `dt` grid, §5.1) |
| **Noise** | Lindblad density matrix ($4^n$ memory), or trajectories one after another | trajectories only ($2^n$ each), many at once in one GPU block (§5–6) |
| **Jump times** | Brent root finding, with repeated Krylov steps | read off the series: norm at the segment end, then interpolation or Newton with the exact $dN/dt=-2\langle G\rangle$ (§5.5, §7.3) |
| **Shot-to-shot noise** | one run per sample | samples with different H batched together, one H per row (§7.1) |
| **Hardware use** | generic torch operations | fused Triton kernels: one memory pass per term, and for $n\le12$ a whole series in one launch (§3.6, §7.5) |
| **Safety net** | Krylov tolerance | rigorous bounds on the series: a wrong spectral interval stops or reruns the run instead of returning wrong numbers (§3.2, §5.4) |

**The pipeline in five steps:**

1. **Samples.** Pulser's sequence becomes emu-base samples, one per trajectory, exactly as in emu-sv. An optional
   `heisenberg=` replaces the interaction (§2).
2. **Matrix-free H.** H acts directly on the bit index. A drive is one bit flip, XX/YY is a two-bit flip with sign
   $J^{xx}\mp J^{yy}$, and Z and n terms are a precomputed diagonal (§3.1, §4).
3. **Chebyshev series.** H is rescaled so its spectrum fits in $[-1,1]$, using Gershgorin or Lanczos bounds. One
   matrix–vector product per term, about $w\,t$ terms, and every output time comes from the same series (§3).
4. **Noise as quantum trajectories.** Between jumps the state evolves with the non-Hermitian $H-iG$; the same series
   still converges, with a bound that is checked at run time. A jump happens when the norm reaches a random
   threshold, and its time is located to about $10^{-13}$ (§5).
5. **Speed.** Trajectories are batched as rows of one block, coefficients and interactions are reused, and kernels
   are fused. Averages give pulser's observables, with SPAM readout applied exactly (§6–7, §2).

**Net effect** (n = 20, one A100): 270–280× faster than the fastest emu-sv or emu-mps run for noiseless XY and
Heisenberg (44× for Rydberg), and 22–95× with noise. emu_cheb has no time-step error, and it agrees with emu-sv to $10^{-10}$. The
cost: like emu-sv it is a full state vector, so it is limited to $n\lesssim26$ on 40 GB; emu-mps goes further.

**Contents**

0. [Overview: which engine runs what](#0-overview-which-engine-runs-what)
1. [The model and its conventions](#1-the-model-and-its-conventions)
2. [From a pulser sequence to samples (`ChebBackend`)](#2-from-a-pulser-sequence-to-samples-chebbackend)
3. [Exact propagation of a constant Hamiltonian: the Chebyshev series](#3-exact-propagation-of-a-constant-hamiltonian-the-chebyshev-series)
4. [Other interactions: XY and Heisenberg on a bit-indexed state](#4-other-interactions-xy-and-heisenberg-on-a-bit-indexed-state)
5. [Noise: quantum trajectories with a non-Hermitian series (`noisy_cheb`)](#5-noise-quantum-trajectories-with-a-non-hermitian-series-noisy_cheb)
6. [Batching trajectories (`noisy_cheb_fast`)](#6-batching-trajectories-noisy_cheb_fast)
7. [The production engine (`noisy_cheb_turbo`)](#7-the-production-engine-noisy_cheb_turbo)
8. [A shortcut for Pauli noise (`heisenberg_cheb_fast.evolve_noisy`)](#8-a-shortcut-for-pauli-noise-heisenberg_cheb_fastevolve_noisy)
9. [NMR free-induction decays (`fid_cheb`)](#9-nmr-free-induction-decays-fid_cheb)
10. [Why the results can be trusted](#10-why-the-results-can-be-trusted)
11. [Known limits and open points](#11-known-limits-and-open-points)
12. [References](#12-references)

---

## 0. Overview: which engine runs what

| Situation | Engine | Algorithm |
|---|---|---|
| Constant H, no noise, ground start, Rydberg | `solvers/rydberg_cheb_fast.evolve` | one Chebyshev series for all output times (§3) |
| Constant H, no noise, XY / Heisenberg | `solvers/heisenberg_cheb_fast.evolve` | the same series, with pair flips (§3–4) |
| Anything else: noise, pulse shapes, phases, local addressing, DMM, SLM | `solvers/noisy_cheb_turbo` (default) | quantum trajectories (§5) batched (§6–7) |
| Reference for the above | `solvers/noisy_cheb`, `solvers/noisy_cheb_fast` | §5, §6 |
| Dephasing / depolarizing only, constant H | `heisenberg_cheb_fast.evolve_noisy` | Poisson kicks (§8) |
| NMR signals $\mathrm{Tr}[C\,U\rho_0U^\dagger]$ | `solvers/fid_cheb` | basis sum or random ±1 vectors (§9) |

`ChebBackend` (§2) picks the quench path when it applies and turbo otherwise (`optimization="auto"`).

The rules below hold for every engine:

* **No time step.** Every propagation is a Chebyshev series that is exact to round-off (cut at $10^{-16}$).
* **No truncation.** The state vector keeps all $2^n$ amplitudes.
* **Only statistical error with noise.** The only error left is the trajectory spread, $1/\sqrt{N_{\rm traj}}$.

---

## 1. The model and its conventions

$$
H=\sum_i\frac{\Omega_i}{2}\big(\cos\phi_i\,X_i+\sin\phi_i\,Y_i\big)-\sum_i\delta_i\,n_i
+\sum_k\sum_{i<j}M_k[i,j]\,O_k(i)\,O_k(j)\qquad(\text{rad/µs, µs}).
$$

* **Basis.** As in emu-mps and emu-sv: local index 0 is ground ("g" or "u") and 1 is excited ("r" or "d"), with
  $n=|1\rangle\langle1|$. Atom $i$ is bit $n-1-i$ of the basis index $x$ (atom 0 is the most significant bit).
* **Interaction.** The interaction is a stack of $K$ layers $(M_k,O_k)$:
  * Rydberg: $(J,n)$, where $J=C_6/r^6$.
  * Pulser's XY channel: $(C_3,X/\sqrt2)$, $(C_3,Y/\sqrt2)$ and $(C_6,|0\rangle\langle0|)$.
  * Heisenberg: $(J^{xx},X)$, $(J^{yy},Y)$ and $(J^{zz},Z)$.

  This is emu-base's `interaction_ops`, which emu-mps and emu-sv also use.
* **Drives.** Drives are piecewise constant on emu-mps' time grid (`dt`, sampled at the midpoint of each step), so
  every code integrates the same discretized pulse. Steps with identical values merge into *pieces*, on which $H$ is
  constant.

---

## 2. From a pulser sequence to samples (`ChebBackend`)

Code: `emu_cheb/backend.py`, `config.py`, `observables.py`.

1. **Sampling** (`ChebBackend.run`). emu-base's `PulserData(sequence, config, dt)` is built exactly as in emu-sv and
   emu-mps:
   * **Time grid:** the `dt` grid plus every observable time.
   * **Drive:** $\Omega$, $\delta$ and $\phi$ per atom at each step's midpoint.
   * **Interaction:** the stack $[U]$ or $[C_3,C_6]$, with the SLM mask and `interaction_cutoff` applied.
   * **Noise:** the Lindblad operators. Pulser's RNG has already drawn the shot-to-shot noise (amplitude, detuning,
     register, Doppler, SPAM bad atoms) into each sample.
   * **Trajectories:** `get_sequences()` yields `n_trajectories` samples, one per trajectory.
2. **Heisenberg replacement** (`heisenberg_samples`, only when `config.heisenberg` is set). The interaction becomes
   $\sum_{i<j}J^{xx}XX+J^{yy}YY+J^{zz}ZZ$, reading only the upper triangle of each matrix:
   * A $(3,n,n)$ stack is used as given at every time.
   * A $(3,)$ triple scales the sample's own first layer: $C_6/r^6$ for Rydberg, $C_3/r^3$ for XY, whose $C_6$ layer
     is dropped.

   The sample is tagged `hamiltonian_type=XY`, so that its 3 layers are read as X, Y, Z. Drive, noise and bad atoms
   are kept.
3. **Engine choice** (`run_sequence_data`, `quench_blocker`). The quench path (§3) needs all of the following:
   * no Lindblad noise and no SPAM preparation error;
   * one sample;
   * a ground start;
   * $\phi=0$ (the series below is real);
   * a single constant piece.

   Pulser's XY maps exactly onto Heisenberg form: $J^{xx}=J^{yy}=C_3/2$, $J^{zz}=C_6/4$ and
   $\delta_i\mathrel{+}=\sum_jC_{6,ij}/2$. Anything else goes to turbo (§7).
4. **Observables** (`diagonal_value`, `OffDiagonal`). Every observable is averaged over the trajectories, which is
   pulser's `Results.aggregate`:
   * Occupations and correlations are means over trajectories.
   * Bitstrings are drawn from the mean probabilities, with SPAM readout flips as in emu-sv.
   * Energy, energy variance, expectation values, fidelity and states are computed from the normalized
     trajectory state through the `on_state` hook, at their own times only.

---

## 3. Exact propagation of a constant Hamiltonian: the Chebyshev series

Code: `solvers/rydberg_cheb_fast.py` (Mathieu Garrigues' solver), reused by `heisenberg_cheb_fast.py`.

**Step 3.1. Matrix-free H.** $H=D+\sum_i\frac{\Omega_i}{2}X_i$, where $D=\mathrm{diag}\,E(x)$ and
$E(x)=\sum_{i<j}J_{ij}x_ix_j-\sum_i\delta_ix_i$. $X_i$ is the bit flip $x\mapsto x\oplus2^{n-1-i}$. Nothing but $E$
is stored. One output entry of a matrix–vector product reads $E(x)$, the $n$ values $\Omega_i/2$ and $n+1$ input
entries (`_fill_diagonal`).

**Step 3.2. Spectral interval.** The series needs the spectrum inside $[c-w,c+w]$.
* **Gershgorin** [4] (default, rigorous). Row $x$ has diagonal $E(x)$ and $n$ off-diagonal entries $\Omega_i/2$, so
  $$\mathrm{spec}\,H\subset\Big[\min_xE-\textstyle\sum_i|\Omega_i|/2,\;\max_xE+\sum_i|\Omega_i|/2\Big].$$
  One interval serves the whole batch of realizations.
* **Lanczos** [5, 6] (`bounds="lanczos"`, `_lanczos_interval`). It takes 60 batched steps from a seeded random
  start, without reorthogonalization.
  * Ritz values are Rayleigh quotients, so they can only underestimate the spectrum. They are widened by 1 % and
    clipped to Gershgorin.
  * This saves 11–31 % of the terms, because the number of terms is proportional to $w$.
  * **Guard:** on a valid interval $|T_k(x)|\le1$ [7], so $\|T_k\psi_0\|\le1$. An eigenvalue outside the interval
    makes the vectors grow like $\cosh(ks)$. The code checks $\max\|T_k\|^2\le1+10^{-9}$. On failure it reruns with
    Gershgorin, or raises if Gershgorin was already in use.

**Step 3.3. The expansion** (`_coefficients`). With $\tilde H=(H-c)/w$, the Jacobi–Anger identity
$e^{-iaz}=\sum_k(2-\delta_{k0})(-i)^kJ_k(a)T_k(z)$ [2, §9.1] gives the propagator of Tal-Ezer and Kosloff [1]:
$$
e^{-iHt}\psi_0=e^{-ict}\sum_{k\ge0}c_k(t)\,T_k(\tilde H)\psi_0,\qquad c_k(t)=(2-\delta_{k0})(-i)^kJ_k(wt),
$$
$$
T_0=\psi_0,\quad T_1=\tilde H\psi_0,\quad T_{k+1}=2\tilde H\,T_k-T_{k-1}.
$$
Each term costs one matrix–vector product. $\tilde H$ and $\psi_0=|0\dots0\rangle$ are real, so every $T_k$ is real
(float64), which halves memory and traffic. **Only the coefficients depend on $t$.**

**Step 3.4. Bessel values and the cut** (`_bessel`). $J_k(a)$ comes from Miller's backward recurrence [2, §9.12; 3]:
* It runs $J_{k-1}=\frac{2k}{a}J_k-J_{k+1}$ in long double, from $(0,1)$ well above $k\approx a$, and normalizes with
  $J_0+2\sum J_{2k}=1$.
* $J_k$ is the minimal solution of the recurrence, so the arbitrary start dies out.
* Long double matters: scipy's `jv` errs by up to $4\times10^{-14}$ at $a\sim10^3$.

Past $k\approx a$, $J_k$ decays on the scale $a^{1/3}$ (an Airy tail). The series is cut after the last $k$ with
$\max_j|J_k(wt_j)|\ge10^{-16}$, which gives $K\approx wt_{\max}+11(wt_{\max})^{1/3}$ terms.

**Step 3.5. One series for every output time** (`_series`). The $T_k$ pass through a ring of 8–64 vectors. Every
`block - 2` steps, one matrix product (GEMM) adds them to $2T$ real accumulators:
$$\mathrm{acc}[x,(j,\mathrm{Re/Im})]\mathrel{+}=\sum_kT_k[x]\,c_k(t_j).$$
The cost is $K-1$ matrix–vector products in total, whatever the number of output times $T$. This is the main reason
quenches are fast.

**Step 3.6. The fused step** (`_step_kernel`, Triton [18]). One GPU program handles one (realization, 256-state
tile) and writes
$$\text{out}[x]=2\Big(d[x]\,\text{cur}[x]+\sum_iw_i\,\text{cur}[x\oplus2^{n-1-i}]\Big)-\text{prev}[x]$$
in one pass over memory, with no temporaries. The torch fallback (CPU, $n<8$, or no Triton) views the index as
$(2^i,2,2^{n-1-i})$ and flips the middle axis.

**Step 3.7. Batching and memory** (`_plan`). $R$ realizations (noise samples, parameter scans) share every launch
and every GEMM. The planner splits the output times into segments when memory is short, each segment restarting
from $|0\dots0\rangle$. It keeps the output on the GPU or in host memory, whichever fits (host memory is read with
cgroup limits).

**Step 3.8. Output and phase** (`_phases`).
* Probabilities are $\mathrm{Re}^2+\mathrm{Im}^2$, so they need no phase. Amplitudes are multiplied by $e^{-ict}$,
  computed in long double.
* A unitarity check, $|\sum_xP-1|\le\max(10^{-12},\epsilon K)$ for a $K$-term series (`norm_tol`), guards the
  result. Round-off of the float64 recurrence grows like $K$: with atoms 2.5 µm apart and $\Omega\sim10^{-6}$
  ($K=6.7\times10^4$) the state is right to $10^{-12}$ but $|\sum_xP-1|$ reaches $1.7\times10^{-12}$ (measured
  $\le0.21\,\epsilon K$). A series longer than `MAX_SERIES_TERMS` $=2\times10^6$ is refused (`ValueError`).
* A laser phase $\phi_i$ is a diagonal gauge, $U=e^{i\sum\phi_in_i}$. It leaves $|0\dots0\rangle$ unchanged and
  multiplies amplitudes by $e^{i\sum_i\phi_ix_i}$.

---

## 4. Other interactions: XY and Heisenberg on a bit-indexed state

Code: `solvers/heisenberg_cheb_fast.py`; the same algebra is in the noisy engines' `_build` and in emu-sv.

**Step 4.1. Pauli operators as bit operations.** With $m_i=2^{n-1-i}$:
$$X_i|x\rangle=|x\oplus m_i\rangle,\qquad Z_i|x\rangle=(1-2x_i)|x\rangle,\qquad Y_i|x\rangle=i(1-2x_i)|x\oplus m_i\rangle.$$

**Step 4.2. Pair flips.** $Y_iY_j|x\rangle=-(1-2x_i)(1-2x_j)|x\oplus m_i\oplus m_j\rangle$, so
$$(J^{xx}X_iX_j+J^{yy}Y_iY_j)|x\rangle=(J^{xx}\mp J^{yy})\,|x\oplus m_i\oplus m_j\rangle,$$
with $-$ when bits $i$ and $j$ are equal and $+$ when they differ. Flipping both bits keeps their parity, so the
same test applies on the input and output index. $H$ is therefore real symmetric, and the kernel works as a gather,
with no atomic writes:
$$(\tilde Hv)[x]=d_xv_x+\sum_iw_iv_{x\oplus m_i}+\sum_ph_p(x)\,v_{x\oplus m_i\oplus m_j}.$$

**Step 4.3. Diagonal.** $E(x)=\sum_{i<j}J^{zz}_{ij}(1-2(x_i\oplus x_j))-\sum_i\delta_ix_i$, a cost of
$O(2^nn^2)$ once.

**Step 4.4. Gershgorin.** The masks $m_i$ and $m_i\oplus m_j$ are all distinct, so each row has $n$ drive entries
and one entry per pair:
$$\mathcal R=\sum_i\frac{|\Omega_i|}2+\sum_p\max(|J^{xx}-J^{yy}|,|J^{xx}+J^{yy}|).$$
Only pairs with $J^{xx}$ or $J^{yy}\ne0$ are applied: $n-1$ pairs for a chain, $n(n-1)/2$ for all-to-all.

**Step 4.5. Series.** Exactly §3.3–3.8 (`rydberg_cheb_fast._series`, `_plan`, `_phases`). Each step costs
$O(2^n(n+P))$.

**Step 4.6. General operators** (noisy engines, `_build`). For any Hermitian layer $O_k$:
* A diagonal $O_k$ goes into the real diagonal.
* An off-diagonal $O_k$ gives pair amplitudes $\sum_kM_k\,\mathrm{Re}\,O_{10}^2$ on $00\leftrightarrow11$ and
  $\sum_kM_k|O_{10}|^2$ on $01\leftrightarrow10$.

This covers Rydberg, pulser's XY ($X/\sqrt2$, $Y/\sqrt2$, $|0\rangle\langle0|$) and Heisenberg with one formula.

**Step 4.7. Rydberg in Heisenberg form** (`rydberg_as_heisenberg`). Using $n_in_j=(1-Z_i-Z_j+Z_iZ_j)/4$:
$$\sum_{i<j}J_{ij}n_in_j=\sum_{i<j}\frac{J_{ij}}4Z_iZ_j+\sum_i\Big(\sum_j\frac{J_{ij}}2\Big)n_i-\text{const},$$
so $J^{zz}=J/4$ and $\delta_i'=\delta_i-\sum_jJ_{ij}/2$. The constant is a global phase.

---

## 5. Noise: quantum trajectories with a non-Hermitian series (`noisy_cheb`)

Code: `solvers/noisy_cheb.py`, the reference engine. It favours clarity, runs one trajectory at a time, and is the
yardstick for §6–7.

**Step 5.1. Inputs** (`_Model.__init__`). For every sample, the code reads:
* the drive per step, merged into constant pieces;
* the interaction stacks at mid-step, since they change when an SLM mask ends;
* the local Lindblad operators $L_k$;
* the bad-atom flags.

**Step 5.2. $H$ and $G$** (`_build`). $H$ is built as in §4.6. The dissipative part is
$G=\frac12\sum_{i,k}L_k(i)^\dagger L_k(i)=\sum_ig(i)$, with one $2\times2$ block $g$ per atom (including leakage
blocks). Bad and leaked atoms are sliced out of the drives and couplings.

**Step 5.3. The Monte Carlo wave function** [11–15] (`_Model.trajectory`). Between jumps,
$$\psi(t)=e^{-iH_{\rm eff}t}\psi,\qquad H_{\rm eff}=H-iG,$$
and the state is not renormalized. Its norm obeys
$$\frac{d}{dt}\|\psi\|^2=-2\langle\psi|G|\psi\rangle=-\sum_{i,k}\|L_k(i)\psi\|^2\le0,$$
so $N(t)=\|\psi(t)\|^2$ is the probability that no jump has happened yet.
* **Jump rule.** Draw $r\sim U(0,1)$ and jump when $N(t)=r$. This samples the first jump time exactly; it is the
  waiting-time form of the method [12–14].
* **Why the average is the Lindblad equation.** The average of $|\psi\rangle\langle\psi|/\|\psi\|^2$ obeys the
  Lindblad equation [16]:
  $$\dot\rho=-i(H_{\rm eff}\rho-\rho H_{\rm eff}^\dagger)+\sum_kL_k\rho L_k^\dagger.$$
  No-jump evolution gives the first term and the jumps give the second.

**Step 5.4. The Chebyshev series for a non-Hermitian $H_{\rm eff}$.** §3.3 still holds: Jacobi–Anger is an identity
for any matrix, because $e^{-iaz}$ is entire [1, 10]. What changes is the convergence argument, which now rests on
the numerical range $W$ rather than the spectrum.
* **Rectangle.** $W(H_{\rm eff})\subset W(H)-iW(G)$, a rectangle. Its real part comes from Gershgorin and its
  imaginary part is $-[n\lambda_0,n\lambda_1]$, with $\lambda_{0,1}$ the eigenvalues of $g$.
* **Scaling.** Take $c=\frac{e_{\min}+e_{\max}}2-in\bar g$, with $\bar g=\frac{\lambda_0+\lambda_1}2$; its imaginary
  part is applied after the series as an exact decay $e^{-n\bar gt}$. Then
  $w=\max\big(\frac{e_{\max}-e_{\min}}2,\frac n2(\lambda_1-\lambda_0)\big)$, so
  $W(\tilde H)\subset[-1,1]\times i[-\beta,\beta]$ with $\beta\le1$.
* **Ellipse.** The Bernstein ellipse $E_\rho$ (foci $\pm1$, $\rho=a+b$, $a^2=1+b^2$) passes through the corners of
  that rectangle when $s=b^2$ solves $s^2-\beta^2s-\beta^2=0$. This gives $\rho=\sqrt{1+s}+\sqrt s\le2.89$, and
  $\rho=1$ for Pauli noise.
* **Bound.** $|T_k|\le\rho^k$ on $E_\rho$ [7]. Crouzeix–Palencia [8] turns this into the matrix bound
  $$\|T_k(\tilde H)\|\le(1+\sqrt2)\,\rho^k.$$
* **Convergence and cut.** $|J_k(a)|\le(a/2)^k/k!$ beats any $\rho^k$, so the series converges. It is cut where
  $\max|J_k|\rho^k<10^{-16}$.
* **Guard.** At every ring flush the code checks $\|T_k\psi\|\le(1+\sqrt2)\rho^k\|\psi\|$. A violation means wrong
  bounds; it stops the run (`FloatingPointError`) instead of returning wrong numbers. The terms reach
  $\rho^{w\Delta}\|\psi\|$ and cancel, so round-off is $\sim\epsilon\rho^{w\Delta}$: every engine ends a segment where
  $\rho^{w\Delta}=10^4$ (`SERIES_GROWTH`; $10^2$ in complex64), and a series output whose norm exceeds its input's
  raises (`_check_contraction`; $e^{-iH_{\rm eff}s}$ contracts).

**Step 5.5. Locating a jump** (`trajectory`, `_interpolated_root`).
* **Segments.** A segment ends at the end of a piece, at the next output time, at $w\Delta=32.1$
  (`_probe_window(64)`), or where $\rho^{w\Delta}=10^4$ (§5.4).
* **Probes.** One series gives $\psi$ at $m+1$ Chebyshev–Lobatto probe times $s_j=\frac\Delta2(1-\cos\frac{\pi j}m)$,
  $m=16+\lceil x+5x^{1/3}\rceil$ with $x=w\Delta$ (`_probe_count`); only the coefficients differ between probes. The
  norm's fastest component has degree-$m$ coefficient $J_m(x)$, whose tail starts past $x+O(x^{1/3})$ (Airy region):
  the margin keeps $|J_m(x)|\le2\times10^{-14}$. A constant margin of 16 left $4\times10^{-8}$ at $x=16$, which tight
  Lanczos bounds exposed (turbo `jump_norm_dev` $1.6\times10^{-10}$).
* **Test.** $N$ never increases, so $N(\Delta)>r$ means no jump in the segment.
* **Root.** Otherwise the barycentric interpolant of $N$ [9] is bisected to one ulp between the bracketing probes.
  $\psi$ at the jump time is then propagated exactly by a short series. The measured $|N-r|$ (`jump_norm_dev`) is
  about $10^{-13}$.

**Step 5.6. Applying the jump** (`_jump`).
* **Weights.** $\|L_k(i)\psi\|^2=\mathrm{Tr}[L_k^\dagger L_k\,\rho_i]$, with $\rho_i$ the reduced $2\times2$ matrix
  of atom $i$, read from a $(2^i,2,2^{n-1-i})$ view.
* **Draw.** The channel is drawn by inverse CDF, so zero-weight channels are never picked.
* **Update.** $\psi\leftarrow L\psi/\|L\psi\|$, then a new threshold $r$ is drawn.

**Step 5.7. Leakage** (`_split_lindblad`). Operators either stay in $\{g,r\}$ or map $\{g,r\}$ to the leaked level
$x$. After a leak, $\psi=|x\rangle_i\otimes\phi$, and $H$, the couplings and every $L^\dagger L$ vanish on $x$. So
the trajectory continues exactly on $n-1$ atoms (half the memory), with the atom flagged as leaked.

**Step 5.8. Observables and readout** (`record`, `readout`).
* $|\psi|^2/\|\psi\|^2$ is scattered into the full basis, with bad and leaked atoms in bit 0. Its mean over
  trajectories estimates $\mathrm{diag}\,\rho$.
* $\langle n_i\rangle$ and $\langle n_in_j\rangle$ are linear in the probabilities.
* SPAM readout is applied exactly as a classical channel,
  $$P'=C^{\otimes n}P,\qquad C=\begin{pmatrix}1-p_{fp}&p_{fn}\\p_{fp}&1-p_{fn}\end{pmatrix},$$
  one axis at a time.

**Step 5.9. Random numbers.** One stream (`default_rng(seed)`) serves all trajectories in a fixed order: the
threshold, then for each jump the channel and the next threshold. Shot-to-shot noise comes from pulser's RNG.

---

## 6. Batching trajectories (`noisy_cheb_fast`)

Code: `solvers/noisy_cheb_fast.py`. It runs the same trajectories as §5 but organizes the work differently. Each
trajectory has its own random stream (`SeedSequence(seed).spawn`), so the engine reproduces §5 trajectory by
trajectory when §5 is given the same streams. Measured agreement is within $2\times10^{-14}$.

**Step 6.1. Block layout** (`_Batch`). The trajectories of a group form one block $\Psi\in\mathbb C^{R\times2^n}$,
one row per trajectory.
* **Groups.** A group is the rows with the same active atoms; they share one $\tilde H$ and one interval.
* **Per-row state.** Each row keeps its own threshold, random stream and start time.
* **Leaks.** A row that leaks moves to a smaller group.
* **Gain.** Each Chebyshev term is one launch for the whole block instead of one per trajectory.

**Step 6.2. Jump detection at segment ends** (`_segment`). Because $N_b(t)$ never increases, a crossing of $r_b$
in $[t_b,t_1]$ exists **if and only if** $N_b(t_1)\le r_b$, so the end value alone decides exactly. Segments end
at output times and piece boundaries and, when $\rho>1$, where $\rho^{w\Delta}=10^4$ (`_max_segment_ns`, §5.4).
Each row needs one coefficient column instead of the reference's $\approx17+w\Delta$ probe columns. Jumps are rare, so almost every row pays only for its end state.

**Step 6.3. Locating jumps** (`_locate`). Only the rows that jumped are propagated again, to
Chebyshev–Lobatto probes with $m=\min(64,16+\lceil wW+5(wW)^{1/3}\rceil)$, where $W$ is the length of the window being
searched.
* **Long windows** ($wW>32.1$): the bracketing probe interval becomes the next window, which is exact because $N$ is
  monotone.
* **Short windows:** the barycentric root, as in §5.5.

The jump itself is the reference's `_Model._jump`, drawn in the same order from the row's stream.

**Step 6.4. Shared coefficients** (`_common_bounds`, `_coef_cached`). Every piece with the same active atoms uses
one interval, the union of their Gershgorin intervals. $G$ is the same for all pieces, so $\rho$ is shared too.
Coefficients then depend only on $(w\Delta,\rho)$. Equal-length drive steps give bit-identical keys, so one Bessel
table serves them all.

**Step 6.5. Interaction reuse** (`_interaction`). The diagonal and the pair amplitudes of §4.6 are cached; they only
change when the SLM mask ends. Each piece adds only $-\sum\delta_in_i$, $-iG$ and the drive, which costs $O(n2^n)$
instead of $O(n^22^n)$.

**Step 6.6. Batched kernel** (`_batched_kernel`). One launch computes $T_{k+1}=2\tilde HT_k-T_{k-1}$ for all $R$
rows. Each program handles one (row, 256-state tile), with the flips of §3.6 and the pair flips of §4.2.

**Step 6.7. Memory.** The rows per batch are
$$R_{\max}=\frac{\text{budget}}{(32+64+8)\cdot2^n\cdot\text{bytes}},$$
counting the ring, the probe accumulators and the kept states. The budget is 40 % of free GPU memory after
`empty_cache`.

**Step 6.8. complex64** (`single=True`). This halves the bytes moved by a memory-bound kernel: 1.4–1.9× faster
from $n\approx10$. States carry errors of about $10^{-7}$, and the jump choice itself stays in complex128.

---

## 7. The production engine (`noisy_cheb_turbo`)

Code: `solvers/noisy_cheb_turbo.py`. It gives the same trajectories as §6, for three reasons:
* the series gives the same state for any $(c,w,\rho)$ whose ellipse contains $W(\tilde H)$;
* sample $i$ always uses stream $i$;
* jump times are roots of $N=r$ to working precision, whichever method finds them.

The self-check agrees to better than $10^{-8}$ in $\langle n_i\rangle$, with identical jump counts.

**Step 7.1. Per-row Hamiltonians** (`_build_rows`, `_rowwise_kernel`). Shot-to-shot samples (amplitude, detuning,
Doppler, register) have different $H$ but can share a batch. Each row holds:
* its own diagonal;
* its own drive amplitudes $\frac{\Omega}{2}e^{\pm i\phi}$;
* its own pair amplitudes.

The pair list, $G$ and $(c,w,\rho)$ are the union over rows, so the Bessel tables stay shared. Gain: 12–14× over
fast for shot-to-shot noise at $n=8$–12, since fast cannot batch samples whose $H$ differs.

**Step 7.2. Lanczos bounds for $H_{\rm eff}$** (`_lanczos`, `_common_bounds`).
* **What runs Lanczos.** Lanczos [5, 6] runs on the Hermitian part of every piece and row. $G$'s range is known
  exactly.
* **Interval.** The union of extreme Ritz values, widened by 1 % and intersected with Gershgorin.
* **Ellipse.** The ellipse follows as in §5.4.
* **When it is used.** Only for sequences with at most 8 constant pieces, where the 60 Lanczos products pay off.
* **Guard.** The growth guard of §5.4 is active. A violation reruns the batch with Gershgorin, from the same seeds
  (`lanczos_rejected`).

**Step 7.3. Newton jump location** (`_locate_newton`, `_expect_g`). The derivative of the norm is exact and comes
from the state the series already produced:
$$\frac{dN}{dt}=i\langle\psi|H_{\rm eff}^\dagger-H_{\rm eff}|\psi\rangle=-2\langle\psi|G|\psi\rangle,\qquad
\langle G\rangle=\sum_i\mathrm{Tr}(g\,\rho_i).$$
* **Start.** The first guess is exponential interpolation, $t=W\ln(N_0/r)/\ln(N_0/N_W)$, which is exact for Pauli
  noise.
* **Iteration.** $t\leftarrow t-(N-r)/N'$, safeguarded by the bracket: a step that leaves it is replaced by bisection
  [17]. Each iterate is one batched series to a per-row time.
* **Stop.** When $|N-r|\le10^{-14}r$.

Together with steps 7.4 and 7.5 this gives 2.3–3.5× over fast at $n=8$–12, 1.3× at $n=16$ and 1.07× at $n=20$,
where memory traffic dominates.

**Step 7.4. Batched jumps** (`_jump_batch`).
* **Weights.** All rows' channel weights $\|L_k(i)\psi_a\|^2$ come from one set of strided reductions.
* **Draws.** Each row draws from its own stream in the reference's order.
* **Update.** Rows that drew the same channel are updated together.

**Step 7.5. Single-launch series kernel** (`_series_kernel`, for $32\le2^n\le4096$ on GPU). One thread block runs a
whole trajectory's series in one launch:
* the diagonal, $T_{k-1}$, $T_{k-2}$ and the accumulators stay in registers;
* $T_{k-1}$ is published to a double-buffered scratch row, because a flip needs entries owned by other threads;
* one barrier per term.

This removes one launch per term, which dominates for small registers.

**Step 7.6. Which path runs.**

| Task | Path | When |
|---|---|---|
| propagation | single-launch kernel | GPU with Triton, $32\le2^n\le4096$ |
| propagation | fast's ring series (`_rowwise_kernel` if H differs per row) | otherwise |
| jump time | Newton | when the single-launch kernel applies |
| jump time | fast's probes | otherwise (large $n$, CPU) |
| bounds | Lanczos | `bounds="lanczos"` and at most 8 pieces |
| bounds | Gershgorin | otherwise |

---

## 8. A shortcut for Pauli noise (`heisenberg_cheb_fast.evolve_noisy`)

For dephasing and depolarizing only, $L_k=\sqrt{g_k}P_k$ with $P_k$ a Pauli operator, so
$L_k^\dagger L_k=g_k\mathbb 1$.

1. **Jump times do not depend on $\psi$.** The no-jump norm is $e^{-\Gamma t}$, with $\Gamma=n(g_X+g_Y+g_Z)$, so
   jump times form a Poisson process. The channel is chosen with probability $g_k/\Gamma$, also independent of
   $\psi$. Pulser's operators give $g_X=g_Y=g_{\rm dep}/4$ and $g_Z=g_{\rm deph}/2+g_{\rm dep}/4$.
2. **All kicks are drawn before the evolution** (`_draw_kicks`): a Poisson count, sorted uniform times, uniform
   atoms, and Paulis in proportion to their rates.
3. **Each interval between kicks is one Hermitian series** (§3) covering every output time inside it. The decay
   $e^{-\Gamma t/2}$ only scales the norm, so $\rho=1$ and no ellipse is needed. A complex $\psi$ runs as two real
   series, $U\psi=U\,\mathrm{Re}\,\psi+iU\,\mathrm{Im}\,\psi$, because the $T_k$ are real.
4. **Kicks are unitary** (`_apply_pauli`). $Z$ negates the $|1\rangle$ slice, $X$ swaps the two slices, and
   $Y=iXZ$. No renormalization is needed.
5. **The average is the Lindblad solution** [11, 14]. Write $\mathcal L=\mathcal L_0+\mathcal K-\Gamma$, with
   $\mathcal K\rho=\sum g_kP_k\rho P_k$. Its Dyson series in $\mathcal K$ is, term by term, the average over Poisson
   histories.

---

## 9. NMR free-induction decays (`fid_cheb`)

Target:
$$F(t)=\mathrm{Tr}[C\,U(t)\rho_0U(t)^\dagger],\qquad\rho_0=\sum_ir_iZ_i/2,\qquad C=\sum_i(z_iZ_i+y_iY_i)/2,$$
for $G$ Hamiltonians at once. $D=2^n$, and H is §4's real symmetric Heisenberg form. $\rho_0$ is the
high-temperature deviation density matrix: its identity part drops out because $\mathrm{Tr}\,C=0$ [22]. Complex
$z,y$ give both quadratures in one trace.

**Step 9.1. Exact basis sum** (`fid_basis`, $n\lesssim12$). $\rho_0$ is diagonal, so
$$F=\sum_m\rho_{0,mm}\langle m|U^\dagger CU|m\rangle.$$
Each basis state with $\rho_{0,mm}\ne0$ is a real start $a=U|m\rangle$, and its contribution is
$\langle a|C|a\rangle$.

**Step 9.2. Typicality estimator** (`fid_typical`). For independent $s_j$ with mean 0 and variance 1,
$E[s^TAs]=\mathrm{Tr}\,A$ (Hutchinson [19]; see [20]). With $A=U^\dagger CU\rho_0$ and real $s$,
$$s^TAs=\langle Us|C|U\rho_0s\rangle,$$
which needs two rows per random vector. $\mathrm{Tr}\,A\sim D$ while one sample's spread is $\sim\sqrt D$, so the
relative error is $\sim1/\sqrt{DV}$ for $V$ vectors (dynamical typicality [21]).

**Step 9.3. Why ±1 vectors** (`_signs`). Let $S$ be the symmetric part of $A$.
* Gaussian vectors have variance $2\sum_j|S_{jj}|^2+2\sum_{j\ne k}|S_{jk}|^2$.
* ±1 vectors have $s_j^2=1$ exactly, so the diagonal adds no noise and only the second sum remains [19].

**Step 9.4. Zero-field subtraction** (`subtract_conserved`). If $\Omega=0$ and $J^{xx}=J^{yy}$, then
$F_z=\sum_iZ_i/2$ commutes with $H$. Write $\rho_0=\bar rF_z+\rho_\perp$ and $C=\bar zF_z+C_\perp$. Then
$$F=\bar r\bar z\,\frac{nD}4+\mathrm{Tr}[C_\perp U\rho_\perp U^\dagger],$$
because $\mathrm{Tr}[Z_iZ_j]=D\delta_{ij}$ and $\mathrm{Tr}[Y_iZ_j]=0$. The constant is added exactly and only the
second term is sampled. This removes a term with zero trace but nonzero off-diagonal entries, which is pure noise.
Measured on diphosphane fragments ($n=6$–10): 12–25× lower standard error, i.e. 150–650× fewer vectors.

**Step 9.5. Chunked output times** (`_pair_values`).
* **Chunks.** Output times run in chunks of 64. Each chunk is one series from the previous chunk's final state, so
  the accumulators hold 128 values per row instead of $2T$.
* **Phase.** The dropped phase $e^{-ic\Delta t}$ is common to both rows and cancels in $\langle a|C|b\rangle$.
* **Cost.** About 2× the products of one real series.

**Step 9.6. Seeding.** Vector $k$ uses seed $(\text{seed},k)$, so results do not depend on batch size or memory. All
groups see the same vectors (common random numbers for scans). These seeds hold on one device: CPU and GPU
generators give different vectors.

---

## 10. Why the results can be trusted

* **Exactness.**
  * Single trajectories against dense quantum jumps with the same random numbers: $\le4\times10^{-15}$.
  * fast and turbo against the reference, trajectory by trajectory: $\le2\times10^{-14}$.
  * Pulse features against dense piecewise exponentials: $\le1.5\times10^{-15}$.
* **Lindblad limit.** Trajectory averages against the dense Lindblad equation: within 3 standard errors.
* **emu-mps.** Every noise channel and FRESNEL's model agree within the statistics. Deterministic cases agree to
  emu-mps' own TDVP error, about $10^{-6}$.
* **emu-sv.** Noiseless XY, Heisenberg and Rydberg agree to $\le1.1\times10^{-10}$ at $n\le20$ (benchmark).
* **Built-in guards.**
  * The growth bound $\|T_k\psi\|\le(1+\sqrt2)\rho^k\|\psi\|$ (§5.4) and the Lanczos guard (§3.2): a bad interval
    raises or reruns; it never returns a wrong number.
  * Unitarity of the noiseless solvers to $\max(10^{-12},\epsilon K)$.
  * Every noisy series contracts: an output norm above its input's raises.
  * `jump_norm_dev` measures the accuracy of jump times.

Details and commands: [solvers/README.md, Validation](solvers/README.md#validation).

---

## 11. Known limits and open points

From the code review that produced these comments (2026-10-31). None of these affects the validated cases above.

* **Memory.** The state vector limits a 40 GB A100 to $n\lesssim26$; emu-mps goes further when entanglement stays
  low (README, extrapolation figure).
* **Strong uniform decay.** The probe count $m=16+\lceil x+5x^{1/3}\rceil$, $x=w\Delta$ (§5.5, §6.3) ignores the uniform decay $n\bar g$ that is
  taken out of $w$. With a decay rate much larger than $w$ (e.g. $n=4$, $\Omega=0.2$, dephasing $\ge20$/µs), the norm
  interpolant is under-resolved and `jump_norm_dev` reaches $10^{-2}$–$10^{-1}$ without an error. FRESNEL's rates
  are far from this regime. Possible fix: count $n\bar g\Delta$ in $m$ or in the segment cap. Not yet changed.
* **Cache keys.** The noisy engines cache models by the ids of the drive tensors. A user `replace_sequence_data`
  that keeps the drive tensors but changes the couplings per sample would reuse the first sample's interaction.
  emu-base's own samples are safe.
* **Long segments with relaxation (fixed 2026-11-02).** fast and turbo ended segments only at output times, so with
  $\rho>1$ round-off grew like $\epsilon\rho^{w\Delta}$ (1 µs at $\rho=1.131$, $w=664$: terms $10^{25}$–$10^{29}$, half
  the jumps missed, $\langle n\rangle$ off by 0.25, z = 17 against Lindblad) with no guard firing. All engines now cut
  segments at $\rho^{w\Delta}=10^4$ (§5.4; fewer matvecs in total), and a norm increase across a series raises. The
  $\rho$ bound is pessimistic (actual growth about $\rho^{0.7w\Delta}$); a sharper bound could lengthen segments at
  large $\rho$.
* **Reproducibility.** `seed` controls jump thresholds and channels. Bitstring sampling and readout flips use torch's
  and Python's global RNGs, and pulser draws the shot-to-shot noise.
* **`heisenberg=`.** A $(3,n,n)$ stack ignores the SLM mask and `interaction_cutoff`. A $(3,)$ triple on an XY
  sequence scales only $C_3$.

---

## 12. References

1. H. Tal-Ezer and R. Kosloff, "An accurate and efficient scheme for propagating the time dependent Schrödinger
   equation", J. Chem. Phys. 81, 3967 (1984).
2. M. Abramowitz and I. A. Stegun (eds.), *Handbook of Mathematical Functions*, NBS Applied Mathematics Series 55
   (1964), ch. 9.
3. W. Gautschi, "Computational aspects of three-term recurrence relations", SIAM Rev. 9, 24 (1967).
4. S. Gerschgorin, Izv. Akad. Nauk SSSR, Otd. Fiz.-Mat. Nauk 6, 749 (1931); R. A. Horn and C. R. Johnson,
   *Matrix Analysis*, 2nd ed. (Cambridge University Press, 2013), Thm. 6.1.1.
5. C. Lanczos, "An iteration method for the solution of the eigenvalue problem of linear differential and integral
   operators", J. Res. Natl. Bur. Stand. 45, 255 (1950).
6. B. N. Parlett, *The Symmetric Eigenvalue Problem* (SIAM, 1998).
7. L. N. Trefethen, *Approximation Theory and Approximation Practice* (SIAM, 2013).
8. M. Crouzeix and C. Palencia, "The numerical range is a $(1+\sqrt2)$-spectral set", SIAM J. Matrix Anal. Appl.
   38, 649 (2017).
9. J.-P. Berrut and L. N. Trefethen, "Barycentric Lagrange interpolation", SIAM Rev. 46, 501 (2004).
10. W. Huisinga, L. Pesce, R. Kosloff and P. Saalfrank, "Faber and Newton polynomial integrators for open-system
    density matrix propagation", J. Chem. Phys. 110, 5538 (1999).
11. J. Dalibard, Y. Castin and K. Mølmer, "Wave-function approach to dissipative processes in quantum optics",
    Phys. Rev. Lett. 68, 580 (1992).
12. R. Dum, P. Zoller and H. Ritsch, "Monte Carlo simulation of the atomic master equation for spontaneous
    emission", Phys. Rev. A 45, 4879 (1992).
13. K. Mølmer, Y. Castin and J. Dalibard, "Monte Carlo wave-function method in quantum optics", J. Opt. Soc. Am. B
    10, 524 (1993).
14. M. B. Plenio and P. L. Knight, "The quantum-jump approach to dissipative dynamics in quantum optics",
    Rev. Mod. Phys. 70, 101 (1998).
15. A. J. Daley, "Quantum trajectories and open many-body quantum systems", Adv. Phys. 63, 77 (2014).
16. G. Lindblad, "On the generators of quantum dynamical semigroups", Commun. Math. Phys. 48, 119 (1976).
17. W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery, *Numerical Recipes*, 3rd ed. (Cambridge
    University Press, 2007), §9.4.
18. P. Tillet, H. T. Kung and D. Cox, "Triton: an intermediate language and compiler for tiled neural network
    computations", Proc. 3rd ACM SIGPLAN Int. Workshop on Machine Learning and Programming Languages (MAPL 2019),
    p. 10.
19. M. F. Hutchinson, "A stochastic estimator of the trace of the influence matrix for Laplacian smoothing
    splines", Commun. Stat. Simul. Comput. 19, 433 (1990).
20. A. Weiße, G. Wellein, A. Alvermann and H. Fehske, "The kernel polynomial method", Rev. Mod. Phys. 78, 275
    (2006).
21. C. Bartsch and J. Gemmer, "Dynamical typicality of quantum expectation values", Phys. Rev. Lett. 102, 110403
    (2009).
22. A. Abragam, *The Principles of Nuclear Magnetism* (Clarendon Press, Oxford, 1961).

The numbering here is this document's own. Each module's docstring has its own short list.
