import torch
from emu_base import interaction_ops, interaction_stack
from emu_sv.state_vector import StateVector


def _layers(interaction_matrix: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """[(Mₖ, Oₖ)] of H_int = ∑ₖ ∑ᵢ﹤ⱼ Mₖ[i,j] OₖᵢOₖⱼ: an (n, n) matrix is Rydberg,
    a (K, n, n) stack is read as emu-mps does (see emu_base.interaction_ops)."""
    stack = (
        interaction_matrix[None] if interaction_matrix.dim() == 2 else interaction_matrix
    )
    ops = interaction_ops(stack.shape[0])
    return list(zip(interaction_stack(stack), ops))


def _is_diagonal(op: torch.Tensor) -> bool:
    return bool(op[0, 1] == 0 and op[1, 0] == 0)


def add_interaction_diagonal(
    diag: torch.Tensor, interaction_matrix: torch.Tensor
) -> None:
    """diag += ∑ᵢ﹤ⱼ Mₖ[i,j] oₖ(aᵢ) oₖ(aⱼ) for the diagonal Oₖ = diag(oₖ) of the stack
    (Rydberg nᵢnⱼ, XY's |uu><uu|, Heisenberg's ZᵢZⱼ), in place."""
    nqubits = diag.numel().bit_length() - 1
    for M, op in _layers(interaction_matrix):
        if not _is_diagonal(op):
            continue
        o = op.diagonal().to(diag.device)
        for a in range(2):
            for b in range(2):
                if o[a] * o[b] == 0:
                    continue
                for i in range(nqubits):
                    for j in range(i + 1, nqubits):
                        diag.view(2**i, 2, 2 ** (j - i - 1), 2, -1)[:, a, :, b, :] += (
                            o[a] * o[b] * M[i, j]
                        )


def pair_operators(
    interaction_matrix: torch.Tensor, device: torch.device
) -> list[tuple[int, int, torch.Tensor]]:
    """[(i, j, P)], P[a, c, b, d] = <ac|∑ₖ Mₖ[i,j] OₖᵢOₖⱼ|bd> over the off-diagonal Oₖ
    (XY and Heisenberg's X and Y terms); empty for Rydberg."""
    off = [(M, op) for M, op in _layers(interaction_matrix) if not _is_diagonal(op)]
    if not off:
        return []
    kron = torch.stack([torch.kron(op, op) for _, op in off]).to(device)  # (K, 4, 4)
    coeffs = torch.stack([M for M, _ in off]).to(device=device, dtype=kron.dtype)
    nqubits = coeffs.shape[-1]
    return [
        (i, j, torch.einsum("k,kab->ab", coeffs[:, i, j], kron).view(2, 2, 2, 2))
        for i in range(nqubits)
        for j in range(i + 1, nqubits)
        if coeffs[:, i, j].any()
    ]


def apply_pair_operators(
    result: torch.Tensor, vec: torch.Tensor, pairs: list[tuple[int, int, torch.Tensor]]
) -> None:
    """result += ∑ᵢ﹤ⱼ Pᵢⱼ vec, acting on the leading 2ⁿ axis (a state vector, or the
    rows of a density matrix), in place.
    ponytail: one einsum per pair, O(n² 2ⁿ); fuse the pairs if XY runs get large."""
    for i, j, P in pairs:
        shape = (2**i, 2, 2 ** (j - i - 1), 2, -1)
        result.view(shape).add_(torch.einsum("acbd,xbydz->xaycz", P, vec.reshape(shape)))


class RydbergHamiltonian:
    """Represents the Rydberg Hamiltonian for a system of interacting qubits
    driven by laser fields, including detuning, phase, and interaction terms.

    The Hamiltonian is defined as:

        H = ∑ⱼ (Ωⱼ/2)[cos(ϕⱼ) σˣⱼ + sin(ϕⱼ) σʸⱼ] - ∑ⱼ Δⱼ nⱼ + ∑_{i>j} Uᵢⱼ nᵢ nⱼ

    where:
        - Ωⱼ is the Rabi frequency on qubit j,
        - Δⱼ is the detuning on qubit j,
        - ϕⱼ is the laser phase on qubit j,
        - Uᵢⱼ is the interaction strength between qubits i and j,
        - nⱼ = |1⟩⟨1| is the number operator on qubit j.

    A (K, n, n) interaction stack replaces ∑ Uᵢⱼ nᵢ nⱼ by ∑ₖ ∑ᵢ﹤ⱼ Mₖ[i,j] OₖᵢOₖⱼ as in
    emu-mps: pulser's XY [C3, C6] or Heisenberg [Jxx, Jyy, Jzz] (emu_base.interaction_ops).

    Attributes:
        omegas (torch.Tensor): vector of Rabi frequencies Ωⱼ / 2 for each qubit.
        deltas (torch.Tensor): vector of detunings Δⱼ for each qubit.
        phis (torch.Tensor): vector of phases ϕⱼ for each qubit.
        interaction_matrix (torch.Tensor): matrix Uᵢⱼ for pairwise interactions.
        device (torch.device): device on which all tensors are allocated.
        noise (torch.Tensor, optional): The single-qubit noise
            term -0.5i∑ⱼLⱼ†Lⱼ applied to all qubits.
            This can be computed using the `compute_noise_from_lindbladians`
            function.
        diag (torch.Tensor): diagonal contribution to the Hamiltonian (detuning + interactions).
        inds (torch.Tensor): index mapping for σˣ operations.
        nqubits (int): number of qubits in the system.

    Methods:
        __mul__(vec): Applies the Hamiltonian H to a state vector |ψ⟩.
        _apply_sigma_operators_real(): Applies only σˣ terms (ϕⱼ = 0).
        _apply_sigma_operators_complex(): Applies generalized σˣ/σʸ terms (ϕⱼ ≠ 0).
        _create_diagonal(): Computes the diagonal part of H from Δⱼ and Uᵢⱼ.
        expect(state): Computes ⟨ψ|H|ψ⟩ for a given StateVector.
    """

    def __init__(
        self,
        omegas: torch.Tensor,
        deltas: torch.Tensor,
        phis: torch.Tensor,
        interaction_matrix: torch.Tensor,
        device: torch.device,
        noise: torch.Tensor | None,
    ):
        self.nqubits: int = len(omegas)
        self.omegas: torch.Tensor = omegas / 2.0
        self.deltas: torch.Tensor = deltas
        self.phis: torch.Tensor = phis
        self.interaction_matrix: torch.Tensor = interaction_matrix
        self.device: torch.device = device
        self.noise: torch.Tensor | None = noise

        self.diag: torch.Tensor = self._create_diagonal()
        # XY / Heisenberg: their XX and YY terms flip two atoms, so they cannot join the
        # diagonal; one 4x4 operator per coupled pair. Empty for Rydberg (an (n, n)
        # matrix), so the Rydberg path computes exactly what it did before.
        self.pairs = pair_operators(interaction_matrix, device)
        self.inds = torch.tensor([1, 0], device=self.device)  # flips the state, for σˣ
        self.complex = self.phis.any() or noise is not None
        if self.complex:
            self.omegas_c = self.omegas * torch.exp(1.0j * self.phis)
            self.omegas_c = torch.stack((self.omegas_c, self.omegas_c.conj()), dim=1)
            if noise is not None:
                self.omegas_c[:, 0] += noise[1, 0]
                self.omegas_c[:, 1] += noise[0, 1]

    def __mul__(self, vec: torch.Tensor) -> torch.Tensor:
        """
        Apply the `RydbergHamiltonian` to the input state vector, i.e. H*|ψ❭.

        - The diagonal part of the Hamiltonian (Δⱼ and Uᵢⱼ terms) is stored and
        applyed directly as H.diag*|ψ❭.
        - The off-diagonal part (Ωⱼ and ϕⱼ terms) are applied sequentially across
        qubit indices in `self._apply_sigma_operators`.

        Args:
            vec (torch.Tensor): vec (torch.Tensor): the input state vector.

        Returns:
            the resulting state vector.
        """
        # (-∑ⱼΔⱼnⱼ + ∑ᵢ﹥ⱼUᵢⱼnᵢnⱼ)|ψ❭
        result = self.diag * vec
        # ∑ⱼΩⱼ/2[cos(ϕⱼ)σˣⱼ + sin(ϕⱼ)σʸⱼ]|ψ❭
        if self.complex:
            self._apply_sigma_operators_complex(result, vec)
        else:
            self._apply_sigma_operators_real(result, vec)
        # XY / Heisenberg flip terms. Added after the noise-aware drive above: Monte
        # Carlo's effective term -i/2 ∑ L†L sits in diag / omegas_c and is untouched.
        apply_pair_operators(result, vec, self.pairs)
        return result

    def _apply_sigma_operators_real(
        self, result: torch.Tensor, vec: torch.Tensor
    ) -> None:
        """
        Apply the ∑ⱼ(Ωⱼ/2)σˣⱼ operator to the input vector |ψ❭.

        Args:
            vec (torch.Tensor): the input state vector.

        Returns:
            the resulting state vector.
        """
        dim_to_act = 1
        for n, omega_n in enumerate(self.omegas):
            shape_n = (2**n, 2, 2 ** (self.nqubits - n - 1))
            vec = vec.view(shape_n)
            result = result.view(shape_n)
            result.index_add_(dim_to_act, self.inds, vec, alpha=omega_n)

    def _apply_sigma_operators_complex(
        self, result: torch.Tensor, vec: torch.Tensor
    ) -> None:
        """
        Apply the ∑ⱼΩⱼ/2[cos(ϕⱼ)σˣⱼ + sin(ϕⱼ)σʸⱼ] operator to the input vector |ψ❭.

        Args:
            vec (torch.Tensor): the input state vector.

        Returns:
            the resulting state vector.
        """
        dim_to_act = 1
        for n, c_omega_n in enumerate(self.omegas_c):
            shape_n = (2**n, 2, 2 ** (self.nqubits - n - 1))
            vec = vec.view(shape_n)
            result = result.view(shape_n)
            result.index_add_(
                dim_to_act, self.inds[0], vec[:, 0, :].unsqueeze(1), alpha=c_omega_n[0]
            )
            result.index_add_(
                dim_to_act,
                self.inds[1],
                vec[:, 1, :].unsqueeze(1),
                alpha=c_omega_n[1],
            )

    def _create_diagonal(self) -> torch.Tensor:
        """
        Return the diagonal elements of the Rydberg Hamiltonian matrix

            H.diag = -∑ⱼΔⱼnⱼ + ∑ᵢ﹥ⱼUᵢⱼnᵢnⱼ
        """
        diag = torch.zeros(2**self.nqubits, dtype=torch.complex128, device=self.device)

        if self.noise is not None:
            for i in range(self.nqubits):
                diag = diag.view(2**i, 2, -1)
                diag[:, 0, :] += self.noise[0, 0]
                diag[:, 1, :] += self.noise[1, 1]

        for i in range(self.nqubits):
            diag.view(2**i, 2, -1)[:, 1, :] -= self.deltas[i]
        diag = diag.view(-1)
        # The former Uᵢⱼ nᵢnⱼ loop, generalized to any diagonal Oₖ (Rydberg n, XY's
        # |u><u|, Heisenberg's Z); for Rydberg it adds the same Uᵢⱼ to the same entries.
        add_interaction_diagonal(diag, self.interaction_matrix)
        return diag

    def expect(self, state: StateVector) -> torch.Tensor:
        """Return the energy expectation value E=❬ψ|H|ψ❭"""
        assert isinstance(
            state, StateVector
        ), "Currently, only expectation values of StateVectors are supported"
        en = torch.vdot(state.data, self * state.data)
        if self.noise is None:
            assert torch.allclose(en.imag, torch.zeros_like(en.imag), atol=1e-8)
        return en.real  # if there is lindblad noise, there is non-zero imaginary part.
