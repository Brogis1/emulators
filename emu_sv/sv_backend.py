import dataclasses

import torch
from pulser.backend import EmulatorBackend, Results, BitStrings
from emu_sv.sv_config import SVConfig
from emu_sv.sv_backend_impl import SVBackendImpl
from emu_base import HamiltonianType, PulserData, SequenceData


class SVBackend(EmulatorBackend):
    """
    A backend for emulating Pulser sequences using state vectors and sparse matrices.
    Noisy simulation is supported by solving the Lindblad equation and using effective
    noise channel or jump operators

    Args:
        sequence (pulser.Sequence): The sequence to be executed.
        config (pulser.EmulationConfig | None): Configuration for the SV backend.
        mimic_qpu (bool): Whether to enforce Register constrains imposed
            by the device in the Sequence.
    """

    default_config = SVConfig(observables=[BitStrings(evaluation_times=[1.0])])

    def run(self) -> Results | list[Results]:
        """
        Emulates the given sequence.

        Returns:
            the simulation results
        """
        assert isinstance(self._config, SVConfig)
        # No longer Ising-only: XY sequences (pulser's mw_global) and Heisenberg stacks
        # arrive as (K, n, n) interaction stacks, read with emu-mps' operators
        # (emu_base.interaction_ops), so emu-sv and emu-mps share one convention.
        pulser_data = PulserData(
            sequence=self._sequence, config=self._config, dt=self._config.dt
        )
        results = []
        for sequence_data in pulser_data.get_sequences():
            if self._config.heisenberg is not None:
                sequence_data = heisenberg_sample(sequence_data, self._config.heisenberg)
            results.append(self._run_from_sequence_data(sequence_data, self._config))
        return Results.aggregate(results)

    @staticmethod
    def _run_from_sequence_data(sequence_data: SequenceData, config: SVConfig) -> Results:
        impl = SVBackendImpl(config, sequence_data)
        return impl._run()


def heisenberg_sample(
    sequence_data: SequenceData, couplings: torch.Tensor
) -> SequenceData:
    """The sample with the Heisenberg interaction [Jxx, Jyy, Jzz] (SVConfig.heisenberg):
    a (3, n, n) stack as is, or (Jx, Jy, Jz) times the sequence's own matrix U(t)
    (as emu_cheb.backend.heisenberg_samples)."""
    n = len(sequence_data.qubit_ids)
    if couplings.dim() == 3 and couplings.shape[1] != n:
        raise ValueError(
            f"the heisenberg stack is {tuple(couplings.shape)} for {n} atoms"
        )
    base = sequence_data.interaction_matrix

    def matrix(t: float) -> torch.Tensor:
        if couplings.dim() == 3:
            return couplings
        return couplings[:, None, None] * base(t)[0].real.double()

    return dataclasses.replace(
        sequence_data, interaction_matrix=matrix, hamiltonian_type=HamiltonianType.XY
    )
