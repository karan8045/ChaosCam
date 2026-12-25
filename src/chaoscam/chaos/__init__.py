"""Chaos theory diagnostics: divergence, Benettin, variational QR, Rosenstein, butterfly, maps."""

from chaoscam.chaos.butterfly import (
    DEFAULT_PERTURBATION_SCALES,
    ButterflyAnalysisResult,
    ButterflyRun,
    analyze_butterfly_effect,
)
from chaoscam.chaos.chaos_map import (
    VALID_DIAGNOSTICS,
    ChaosMapConfig,
    ChaosMapResult,
    generate_chaos_map,
)
from chaoscam.chaos.divergence import (
    DivergenceCurve,
    ExponentialFitResult,
    StateNormConfig,
    compute_divergence_curve,
    compute_two_trajectory_divergence,
    dimensionless_norm,
    fit_exponential_region,
    state_difference,
)
from chaoscam.chaos.lyapunov import benettin_largest_lyapunov
from chaoscam.chaos.rosenstein import rosenstein_lyapunov
from chaoscam.chaos.variational import (
    finite_difference_jacobian,
    kaplan_yorke_dimension,
    lorenz_jacobian,
    lorenz_rhs,
    variational_lyapunov_spectrum,
)

__all__ = [
    "ButterflyAnalysisResult",
    "ButterflyRun",
    "ChaosMapConfig",
    "ChaosMapResult",
    "DEFAULT_PERTURBATION_SCALES",
    "DivergenceCurve",
    "ExponentialFitResult",
    "StateNormConfig",
    "VALID_DIAGNOSTICS",
    "analyze_butterfly_effect",
    "benettin_largest_lyapunov",
    "compute_divergence_curve",
    "compute_two_trajectory_divergence",
    "dimensionless_norm",
    "finite_difference_jacobian",
    "fit_exponential_region",
    "generate_chaos_map",
    "kaplan_yorke_dimension",
    "lorenz_jacobian",
    "lorenz_rhs",
    "rosenstein_lyapunov",
    "state_difference",
    "variational_lyapunov_spectrum",
]
