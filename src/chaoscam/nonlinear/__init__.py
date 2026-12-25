"""Nonlinear dynamics tools: delay embedding, phase space, Poincaré sections, and RQA."""

from chaoscam.nonlinear.embedding import (
    DelayEmbeddingResult,
    DelaySelectionResult,
    FNNResult,
    autocorrelation,
    average_mutual_information,
    delay_embed,
    estimate_delay_ami,
    estimate_delay_autocorrelation,
    false_nearest_neighbors,
)
from chaoscam.nonlinear.phase_space import (
    PhaseSpaceProjection,
    cartesian_velocity,
    count_flips,
    energy_surface_projection,
    extract_phase_plane,
    extract_variable,
    phase_space_summary,
    unwrapped_states,
    wrapped_states,
)
from chaoscam.nonlinear.poincare import (
    PoincareSection,
    compute_poincare_section,
    integrate_poincare_section,
)
from chaoscam.nonlinear.recurrence import (
    RecurrenceResult,
    compute_recurrence_matrix,
    pairwise_distances,
)

__all__ = [
    "DelayEmbeddingResult",
    "DelaySelectionResult",
    "FNNResult",
    "PhaseSpaceProjection",
    "PoincareSection",
    "RecurrenceResult",
    "autocorrelation",
    "average_mutual_information",
    "cartesian_velocity",
    "compute_poincare_section",
    "compute_recurrence_matrix",
    "count_flips",
    "delay_embed",
    "energy_surface_projection",
    "estimate_delay_ami",
    "estimate_delay_autocorrelation",
    "extract_phase_plane",
    "extract_variable",
    "false_nearest_neighbors",
    "integrate_poincare_section",
    "pairwise_distances",
    "phase_space_summary",
    "unwrapped_states",
    "wrapped_states",
]
