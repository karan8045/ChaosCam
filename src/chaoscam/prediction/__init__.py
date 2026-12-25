"""Prediction subsystem: immutable forecaster, archive, metrics, horizon, uncertainty."""

from chaoscam.prediction.error_metrics import (
    compute_error_stats,
    constant_position_baseline,
    constant_velocity_baseline,
    endpoint_positional_error,
    evaluate_forecast,
    horizon_specific_errors,
    linearized_small_angle_baseline,
    prediction_interval_coverage,
    wrapped_angular_error,
)
from chaoscam.prediction.forecast_archive import ForecastArchive
from chaoscam.prediction.forecaster import Forecaster, integrate_open_loop, states_to_cartesian
from chaoscam.prediction.horizon import (
    PredictabilityHorizonResult,
    TheoreticalHorizonEstimate,
    convert_tolerance,
    estimate_predictability_horizon,
    estimate_theoretical_horizon,
)
from chaoscam.prediction.uncertainty import UncertaintyEnvelope, propagate_uncertainty_envelope

__all__ = [
    "ForecastArchive",
    "Forecaster",
    "PredictabilityHorizonResult",
    "TheoreticalHorizonEstimate",
    "UncertaintyEnvelope",
    "compute_error_stats",
    "constant_position_baseline",
    "constant_velocity_baseline",
    "convert_tolerance",
    "endpoint_positional_error",
    "estimate_predictability_horizon",
    "estimate_theoretical_horizon",
    "evaluate_forecast",
    "horizon_specific_errors",
    "integrate_open_loop",
    "linearized_small_angle_baseline",
    "prediction_interval_coverage",
    "propagate_uncertainty_envelope",
    "states_to_cartesian",
    "wrapped_angular_error",
]
