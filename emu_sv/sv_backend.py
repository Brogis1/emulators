from pulser.backend import EmulatorBackend, Results, BitStrings
from emu_sv.sv_config import SVConfig
from emu_sv.sv_backend_impl import (
    SVBackendImpl,
    mc_batch_rows,
    run_monte_carlo_batch,
)
from emu_sv.time_evolution import EvolveMonteCarlo
from emu_base import PulserData, SequenceData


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
        assert self._sequence._in_ising, "Only Rydberg interaction is currently supported"
        pulser_data = PulserData(
            sequence=self._sequence, config=self._config, dt=self._config.dt
        )
        results = []
        batch: list[SVBackendImpl] = []  # Monte Carlo trajectories to run together
        batch_size = self._config.mc_batch_size
        for sequence_data in pulser_data.get_sequences():
            if self._config.mc_batch_size == 1:  # today's path, trajectory by trajectory
                results.append(self._run_from_sequence_data(sequence_data, self._config))
                continue
            impl = SVBackendImpl(self._config, sequence_data)
            if (
                not isinstance(impl.stepper, EvolveMonteCarlo)  # nothing to batch
                or impl.nqubits > self._config.mc_batch_max_qubits  # one fills the GPU
            ):
                results.append(impl._run())
                continue
            if not batch:  # as many rows as fit in memory
                batch_size = mc_batch_rows(self._config.mc_batch_size, impl.state.data)
            batch.append(impl)
            if len(batch) == batch_size:
                results += run_monte_carlo_batch(batch)
                batch = []
        if batch:
            results += run_monte_carlo_batch(batch)
        return Results.aggregate(results)

    @staticmethod
    def _run_from_sequence_data(sequence_data: SequenceData, config: SVConfig) -> Results:
        impl = SVBackendImpl(config, sequence_data)
        return impl._run()
