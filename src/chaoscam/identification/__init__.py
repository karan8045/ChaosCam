"""System identification subsystem: identifiability, damping, robust parameter fitting."""

from chaoscam.identification.damping_estimation import (
    DampingEstimateResult,
    estimate_viscous_damping,
)
from chaoscam.identification.identifiability import (
    IdentifiabilityReport,
    analyze_identifiability,
)
from chaoscam.identification.parameter_fitting import (
    DEFAULT_PARAM_BOUNDS,
    ParameterFitResult,
    fit_parameters,
)

__all__ = [
    "DEFAULT_PARAM_BOUNDS",
    "DampingEstimateResult",
    "IdentifiabilityReport",
    "ParameterFitResult",
    "analyze_identifiability",
    "estimate_viscous_damping",
    "fit_parameters",
]
