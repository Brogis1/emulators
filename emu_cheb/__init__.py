"""emu_cheb: an emu-sv-style backend (ChebBackend, ChebConfig) for the Chebyshev engines in emu_cheb.solvers (README.md).

Re-exports pulser's observables and Results and emu-sv's StateVector / DenseOperator (ChebConfig's state and
operator types): an emu-sv notebook switches by replacing SVBackend / SVConfig only; `connected` gives
<n_i n_j> - <n_i><n_j> from Occupation and CorrelationMatrix values.
"""
from pulser.backend import (
    BitStrings,
    CorrelationMatrix,
    Energy,
    EnergySecondMoment,
    EnergyVariance,
    Expectation,
    Fidelity,
    Occupation,
    Results,
    StateResult,
)

from emu_sv import DenseOperator, StateVector

from .backend import ChebBackend
from .config import ChebConfig
from .observables import connected

__all__ = [
    "__version__",
    "BitStrings",
    "ChebBackend",
    "ChebConfig",
    "CorrelationMatrix",
    "DenseOperator",
    "Energy",
    "EnergySecondMoment",
    "EnergyVariance",
    "Expectation",
    "Fidelity",
    "Occupation",
    "Results",
    "StateResult",
    "StateVector",
    "connected",
]

__version__ = "0.1.0"
