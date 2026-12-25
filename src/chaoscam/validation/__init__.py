"""Independent scientific validation, analytical oracles, synthetic data, and benchmarks.

This package intentionally derives double-pendulum equations of motion independently
using SymPy Euler-Lagrange differentiation rather than importing ``chaoscam.physics``
as its oracle.
"""

from chaoscam.validation.analytical_limits import (
    LORENZ_REFERENCE_LYAPUNOV,
    derive_point_mass_symbolic,
    derive_rigid_body_symbolic,
    harmonic_oscillator_expected_lyapunov,
    harmonic_oscillator_rhs,
    harmonic_oscillator_solution,
    linearized_jacobian,
    lorenz_fixed_points,
    lorenz_jacobian,
    lorenz_rhs,
    normal_mode_eigenvectors,
    normal_mode_frequencies,
    normal_mode_trajectory,
    stable_linear_system_expected_lyapunov,
    stable_linear_system_rhs,
    stable_linear_system_solution,
    static_equilibrium_residual,
    sympy_derivatives,
    sympy_energy,
    verify_rigid_body_limit_symbolic,
    viscous_dissipation_integral,
    viscous_dissipation_power,
)
from chaoscam.validation.benchmarks import (
    format_benchmark_markdown,
    run_benchmarks,
)
from chaoscam.validation.ground_truth import (
    GroundTruthTrajectory,
    generate_ground_truth_trajectory,
)
from chaoscam.validation.synthetic_video import (
    SyntheticVideoConfig,
    generate_synthetic_video,
)

__all__ = [
    "GroundTruthTrajectory",
    "LORENZ_REFERENCE_LYAPUNOV",
    "SyntheticVideoConfig",
    "derive_point_mass_symbolic",
    "derive_rigid_body_symbolic",
    "format_benchmark_markdown",
    "generate_ground_truth_trajectory",
    "generate_synthetic_video",
    "harmonic_oscillator_expected_lyapunov",
    "harmonic_oscillator_rhs",
    "harmonic_oscillator_solution",
    "linearized_jacobian",
    "lorenz_fixed_points",
    "lorenz_jacobian",
    "lorenz_rhs",
    "normal_mode_eigenvectors",
    "normal_mode_frequencies",
    "normal_mode_trajectory",
    "run_benchmarks",
    "stable_linear_system_expected_lyapunov",
    "stable_linear_system_rhs",
    "stable_linear_system_solution",
    "static_equilibrium_residual",
    "sympy_derivatives",
    "sympy_energy",
    "verify_rigid_body_limit_symbolic",
    "viscous_dissipation_integral",
    "viscous_dissipation_power",
]
