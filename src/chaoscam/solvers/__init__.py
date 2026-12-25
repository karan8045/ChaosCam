"""ChaosCam numerical ODE solvers package."""

from chaoscam.solvers.adaptive import solve_reference_trajectory, solve_trajectory
from chaoscam.solvers.convergence import (
    EXPECTED_ORDERS,
    ConvergenceStudyResult,
    CrossSolverReport,
    SolverComparisonEntry,
    analyze_step_convergence,
    compare_solvers,
)
from chaoscam.solvers.implicit_midpoint import (
    implicit_midpoint_integrate,
    implicit_midpoint_integrate_trajectory,
    implicit_midpoint_integrate_with_info,
    implicit_midpoint_step,
)
from chaoscam.solvers.rk4 import (
    rk4_integrate,
    rk4_integrate_trajectory,
    rk4_integrate_with_info,
    rk4_step,
)

__all__ = [
    "EXPECTED_ORDERS",
    "ConvergenceStudyResult",
    "CrossSolverReport",
    "SolverComparisonEntry",
    "analyze_step_convergence",
    "compare_solvers",
    "implicit_midpoint_integrate",
    "implicit_midpoint_integrate_trajectory",
    "implicit_midpoint_integrate_with_info",
    "implicit_midpoint_step",
    "rk4_integrate",
    "rk4_integrate_trajectory",
    "rk4_integrate_with_info",
    "rk4_step",
    "solve_reference_trajectory",
    "solve_trajectory",
]
