# CHAOSCAM — Shared Interface Contracts (`INTERFACES.md`)

All agents MUST import shared types from `chaoscam.contracts`. Do not redefine incompatible dataclasses inside submodules.

## `chaoscam.contracts.frame`
- `FrameSourceType(Enum)`: `CAMERA`, `VIDEO_FILE`, `IMAGE_SEQUENCE`, `SYNTHETIC`
- `CaptureFrame`: `frame_index: int`, `timestamp: float`, `image: np.ndarray` (BGR uint8), `source_type: FrameSourceType`, `is_synthetic: bool = False`, `metadata: dict[str, Any]`
- `TimestampDiagnostics`: `mean_fps`, `std_dt`, `jitter_ms`, `dropped_frames`, `duplicate_frames`, `is_vfr`

## `chaoscam.contracts.observation`
- `SampleStatus(Enum)`: `MEASURED`, `ESTIMATED`, `MISSING`, `INTERPOLATED`, `SYNTHETIC`
- `MarkerID(Enum)`: `P0` (pivot), `P1` (middle joint), `P2` (distal bob)
- `MarkerDetection`: `marker_id: MarkerID`, `x_px: float`, `y_px: float`, `confidence: float`, `status: SampleStatus`, `radius_px: float = 0.0`, `area_px: float = 0.0`, `circularity: float = 0.0`
- `FrameObservation`: `frame_index: int`, `timestamp: float`, `markers: dict[MarkerID, MarkerDetection]`, `quality_score: float`, `arm1_px: float | None`, `arm2_px: float | None`, `is_synthetic: bool = False`, `warnings: list[str]`

## `chaoscam.contracts.parameters`
- `ModelType(Enum)`: `POINT_MASS`, `RIGID_BODY`
- `SolverMethod(Enum)`: `RK4`, `RK45`, `DOP853`, `IMPLICIT_MIDPOINT`
- `PendulumParameters`:
  - `m1: float = 0.1`, `m2: float = 0.1` (kg)
  - `L1: float = 0.25`, `L2: float = 0.25` (m)
  - `g: float = 9.80665` (m/s^2)
  - `c1: float = 0.0`, `c2: float = 0.0` (N·m·s/rad)
  - `coulomb1: float = 0.0`, `coulomb2: float = 0.0` (N·m)
  - `drag_coeff: float = 0.0` (kg/m)
  - `model_type: ModelType = ModelType.POINT_MASS`
  - `r1: float | None = None`, `r2: float | None = None` (m; defaults to `L1, L2` for point mass, `L1/2, L2/2` for uniform rod)
  - `I1: float | None = None`, `I2: float | None = None` (kg·m^2; about COM)
  - Properties: `effective_r1`, `effective_r2`, `effective_I1`, `effective_I2`
  - Helper: `to_dict()`, `from_dict(d)`, `validate()`
- `SolverConfig`:
  - `method: SolverMethod = SolverMethod.DOP853`
  - `rtol: float = 1e-9`, `atol: float = 1e-11`, `dt: float = 0.002`, `max_step: float = 0.01`

## `chaoscam.contracts.physical_state`
- `PhysicalState`: `timestamp: float`, `theta1: float`, `omega1: float`, `theta2: float`, `omega2: float`, `status: SampleStatus = SampleStatus.ESTIMATED`, `covariance: np.ndarray | None = None`
  - Methods: `as_array() -> np.ndarray`, `from_array(t, arr, status, cov)`, `wrapped() -> PhysicalState`, `cartesian(params) -> tuple[tuple[float, float], tuple[float, float]]`
- `Trajectory`: `timestamps: np.ndarray`, `states: np.ndarray` `(N, 4)`, `params: PendulumParameters`, `solver: str`, `is_synthetic: bool = False`, `label: str = ""`, `energies: np.ndarray | None = None`

## `chaoscam.contracts.forecast`
- `Forecast`: immutable forecast created at `origin_time` with `forecast_id`, `origin_time`, `origin_state`, `origin_covariance`, `params`, `solver_config`, `timestamps`, `predicted_states`, `predicted_xy1`, `predicted_xy2`, `uncertainty_xy2`, `created_wall_time`, `is_retrospective: bool`, `horizon_seconds: float`, `label: str`
- `ForecastErrorSummary`: `forecast_id`, `horizon_s`, `mae_m`, `rmse_m`, `max_error_m`, `angular_rmse_rad`, `observed_horizon_s`, `tolerance_m`, `error_series_m`, `timestamps`, `is_reliable`

## `chaoscam.contracts.diagnostics`
- `LyapunovResult`: `method: str`, `exponent: float | None`, `spectrum: list[float] | None`, `time_series_t: np.ndarray | None`, `time_series_lambda: np.ndarray | None`, `status: str` (`"converged"`, `"inconclusive"`, `"unstable"`, `"failed"`), `confidence_interval: tuple[float, float] | None`, `metadata: dict[str, Any]`
- `CalibrationData`: `pixels_per_meter: float`, `pivot_px: tuple[float, float]`, `homography: np.ndarray | None`, `camera_matrix: np.ndarray | None`, `dist_coeffs: np.ndarray | None`, `reprojection_error_px: float`, `scale_uncertainty_pct: float`, `is_valid: bool`, `method: str`, `image_size: tuple[int, int]`, `arm1_m: float | None`, `arm2_m: float | None`, `notes: str`
- `EnergyReport`: `timestamps`, `kinetic_trans`, `kinetic_rot`, `kinetic_total`, `potential`, `total`, `initial_energy`, `max_drift`, `relative_drift`, `expected_dissipation`

## Required Cross-Module Signatures
- `physics.lagrangian.derivatives(state: np.ndarray, params: PendulumParameters) -> np.ndarray` (shape `(4,)`)
- `physics.lagrangian.derivatives_batch(states: np.ndarray, params: PendulumParameters) -> np.ndarray` (shape `(N, 4)`)
- `physics.energy.compute_energy(state_or_states, params: PendulumParameters) -> dict[str, np.ndarray | float]`
- `solvers.adaptive.solve_trajectory(state0, t_span, params, config=None, t_eval=None) -> Trajectory`
- `solvers.rk4.rk4_integrate(f, y0, t_eval) -> np.ndarray`
- `estimation.angle_reconstruction.observations_to_angles(observations, calibration) -> dict`
- `prediction.forecaster.Forecaster.issue_forecast(origin_state, horizon_s, ...) -> Forecast`
- `validation.synthetic_video.generate_synthetic_video(output_path, params, state0, ...) -> dict`
