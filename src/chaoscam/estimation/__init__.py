"""State estimation subsystem: angle reconstruction, velocity, EKF/UKF, covariance."""

from chaoscam.estimation.angle_reconstruction import (
    FrameAngleSample,
    observations_to_angles,
    reconstruct_frame_angles,
    unwrap_angles_preserving_missing,
)
from chaoscam.estimation.covariance import (
    EndpointCovariance,
    endpoint_jacobian,
    endpoint_positions,
    propagate_endpoint_covariance,
    propagate_endpoint_covariance_mc,
    propagate_trajectory_endpoint_covariance,
)
from chaoscam.estimation.kalman import (
    DoublePendulumEKF,
    DoublePendulumUKF,
    FilterResult,
    FilterStepResult,
)
from chaoscam.estimation.velocity import (
    VelocityEstimate,
    estimate_angular_velocities,
    estimate_velocity_backward_diff,
    estimate_velocity_local_poly,
    estimate_velocity_savgol,
)

__all__ = [
    "DoublePendulumEKF",
    "DoublePendulumUKF",
    "EndpointCovariance",
    "FilterResult",
    "FilterStepResult",
    "FrameAngleSample",
    "VelocityEstimate",
    "endpoint_jacobian",
    "endpoint_positions",
    "estimate_angular_velocities",
    "estimate_velocity_backward_diff",
    "estimate_velocity_local_poly",
    "estimate_velocity_savgol",
    "observations_to_angles",
    "propagate_endpoint_covariance",
    "propagate_endpoint_covariance_mc",
    "propagate_trajectory_endpoint_covariance",
    "reconstruct_frame_angles",
    "unwrap_angles_preserving_missing",
]
