# emu-sv: XY and Heisenberg Hamiltonians

## Goal

Give emu-sv the interaction models emu-mps has in this repo (pulser XY and Heisenberg), for the state vector, Monte
Carlo and Lindblad density-matrix solvers, with the minimal change to the Hamiltonian.

## Model (same convention as emu-mps and emu_cheb)

H_int = Σ_k Σ_{i<j} M_k[i,j] O_k ⊗ O_k, with the layer count of the interaction stack M choosing O:

| layers | model | O_k |
|---|---|---|
| 1 | Rydberg | n = \|1⟩⟨1\| |
| 2 | pulser XY `[C3, C6]` | X/√2, Y/√2 (layer C3, used twice), \|u⟩⟨u\| = \|0⟩⟨0\| |
| 3 | Heisenberg `[Jxx, Jyy, Jzz]` | X, Y, Z |

The drive (Ω, δ, φ) and the noise are unchanged.

## Changes

- **emu_base**: `interaction_ops(n_layers)` and `interaction_stack(matrix)` (XY's 2 layers -> 3), moved out of
  `emu_mps/mps_backend_impl.py`; emu-mps calls them (no behaviour change).
- **emu_sv/hamiltonian.py**: `RydbergHamiltonian` accepts an (n, n) matrix (Rydberg, unchanged) or a (K, n, n) stack.
  Layers with a diagonal O go into the precomputed diagonal (M_ij o_a o_b); the others are summed per pair into one
  4x4 operator applied in `__mul__` (`apply_pair_ops`, which acts on the leading 2^n axis of any tensor).
- **emu_sv/lindblad_operator.py**: same diagonal; `_apply_interaction_terms` adds `apply_pair_ops` on ρ's rows.
- **emu_sv/sv_backend_impl.py**: pass the whole stack (a 1-layer stack as (n, n), keeping the Rydberg path and its
  gradients identical).
- **emu_sv/sv_backend.py**: no `_in_ising` assert.
- **emu_sv/sv_config.py**: `heisenberg=` as in `ChebConfig` (a (3, n, n) stack, or (Jx, Jy, Jz) times the sequence's
  own matrix); replaces the interaction of every sample.
- **emu_sv/dense_state.py**: the `("u", "d")` basis, d = 1.
- **Gradients** (`time_evolution/torch.py`): `NotImplementedError` for a stack.

Cost: a stack with X/Y layers makes H·ψ O(n² 2^n) instead of O(n 2^n); fine at emu-sv sizes.

## Validation

- Existing emu-sv and emu-mps tests stay green (Rydberg path, the move to emu_base).
- Tests (n = 4): XY (`mw_global`) and Heisenberg against emu_cheb, noiseless (~1e-10); Lindblad density matrix
  against a dense Lindblad reference (independent operators); `("u", "d")` states.
- Validation script against emu-mps (n = 6, noiseless: ~1e-6, TDVP error) — shares emu_base's operators, so it checks
  the plumbing, while emu_cheb / the dense reference check the operators.
- Benchmark: emu-sv also in the XY and Heisenberg panels.
