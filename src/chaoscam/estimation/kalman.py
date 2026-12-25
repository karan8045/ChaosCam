"""Causal Extended and Unscented Kalman Filters for the planar double pendulum.

Both filters operate strictly causally on state ``[theta1, omega1, theta2, omega2]``,
using ``chaoscam.physics.lagrangian.derivatives`` (and ``state_jacobian_analytic``
for EKF). Angle innovations are wrapped with ``wrap_angle``, UKF sigma-point
means use circular averaging on angle components, and missing observations
perform a predict-only update with natural covariance growth.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chaoscam.contracts.observation import SampleStatus
from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.contracts.physical_state import PhysicalState, wrap_angle
from chaoscam.physics.lagrangian import derivatives, state_jacobian_analytic

_ANGLE_INDICES = (0, 2)


@dataclass
class FilterStepResult:
    """Single causal filter step output with innovation diagnostics."""

    state: PhysicalState
    innovation: np.ndarray | None
    innovation_cov: np.ndarray | None
    nis: float | None  # Normalized Innovation Squared (Mahalanobis^2)
    was_missing: bool
    observed_indices: tuple[int, ...] = ()


@dataclass
class FilterResult:
    """Sequence output from :meth:`DoublePendulumEKF.filter_sequence` or UKF."""

    timestamps: np.ndarray  # (N,)
    states: np.ndarray  # (N, 4)
    covariances: np.ndarray  # (N, 4, 4)
    physical_states: list[PhysicalState]
    missing_mask: np.ndarray  # (N,) bool
    nis: np.ndarray  # (N,) float64, NaN when missing
    innovations: list[np.ndarray | None]
    filter_type: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _as_spd(mat: np.ndarray, min_eig: float = 1e-12) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if np.any(eigvals < min_eig):
        eigvals = np.maximum(eigvals, min_eig)
        sym = (eigvecs * eigvals[np.newaxis, :]) @ eigvecs.T
        sym = 0.5 * (sym + sym.T)
    return sym


def _normalize_noise_matrix(
    noise: np.ndarray | Sequence[float] | None,
    default_diag: Sequence[float],
    name: str,
) -> np.ndarray:
    dim = len(default_diag)
    if noise is None:
        return np.diag(np.asarray(default_diag, dtype=np.float64))
    arr = np.asarray(noise, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (dim,):
            raise ValueError(f"{name} vector must have shape ({dim},), got {arr.shape}")
        return _as_spd(np.diag(arr), min_eig=0.0)
    if arr.ndim == 2:
        if arr.shape != (dim, dim):
            raise ValueError(f"{name} matrix must have shape ({dim}, {dim}), got {arr.shape}")
        return _as_spd(arr, min_eig=0.0)
    raise ValueError(f"{name} must be 1D or 2D, got ndim={arr.ndim}")


def _rk4_step(x: np.ndarray, dt: float, params: PendulumParameters) -> np.ndarray:
    k1 = derivatives(x, params)
    k2 = derivatives(x + 0.5 * dt * k1, params)
    k3 = derivatives(x + 0.5 * dt * k2, params)
    k4 = derivatives(x + dt * k3, params)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _integrate_state(
    x: np.ndarray, dt: float, params: PendulumParameters, max_substep: float
) -> np.ndarray:
    if dt <= 0.0:
        return x.copy()
    n_steps = max(1, int(math.ceil(dt / max_substep)))
    h = dt / n_steps
    y = x.copy()
    for _ in range(n_steps):
        y = _rk4_step(y, h, params)
    return y


def _propagate_state_and_stm(
    x: np.ndarray, dt: float, params: PendulumParameters, max_substep: float
) -> tuple[np.ndarray, np.ndarray]:
    """Sub-stepped RK4 integration of state and variational STM ``dPhi/dt = J(x) Phi``."""
    phi = np.eye(4, dtype=np.float64)
    if dt <= 0.0:
        return x.copy(), phi
    n_steps = max(1, int(math.ceil(dt / max_substep)))
    h = dt / n_steps
    y = x.copy()
    for _ in range(n_steps):
        # RK4 for state
        k1 = derivatives(y, params)
        y2 = y + 0.5 * h * k1
        k2 = derivatives(y2, params)
        y3 = y + 0.5 * h * k2
        k3 = derivatives(y3, params)
        y4 = y + h * k3
        k4 = derivatives(y4, params)

        # RK4 for variational equation dPhi/dt = J(x) @ Phi
        j1 = state_jacobian_analytic(y, params)
        m1 = j1 @ phi
        j2 = state_jacobian_analytic(y2, params)
        m2 = j2 @ (phi + 0.5 * h * m1)
        j3 = state_jacobian_analytic(y3, params)
        m3 = j3 @ (phi + 0.5 * h * m2)
        j4 = state_jacobian_analytic(y4, params)
        m4 = j4 @ (phi + h * m3)

        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        phi = phi + (h / 6.0) * (m1 + 2.0 * m2 + 2.0 * m3 + m4)
    return y, phi


def _wrap_state_angles(x: np.ndarray) -> np.ndarray:
    out = x.copy()
    out[0] = float(wrap_angle(out[0]))
    out[2] = float(wrap_angle(out[2]))
    return out


def _state_diff_wrapped(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a - b
    diff[0] = float(wrap_angle(diff[0]))
    diff[2] = float(wrap_angle(diff[2]))
    return diff


def _parse_measurement(
    measurement: np.ndarray | Sequence[float] | None,
    status: SampleStatus,
) -> tuple[np.ndarray | None, tuple[int, ...], tuple[int, ...]]:
    """Parse observation into ``(z, meas_positions, state_indices)``.

    Supports:
    - ``None`` or ``SampleStatus.MISSING`` -> missing.
    - Length-2 measurement ``[theta1, theta2]`` -> state indices ``(0, 2)``.
    - Length-4 measurement ``[theta1, omega1, theta2, omega2]`` -> ``(0, 1, 2, 3)``.
    Individual ``NaN`` entries are excluded for partial updates.
    """
    if measurement is None or status == SampleStatus.MISSING:
        return None, (), ()
    arr = np.asarray(measurement, dtype=np.float64).reshape(-1)
    if arr.size == 2:
        all_state_idx = (0, 2)
    elif arr.size == 4:
        all_state_idx = (0, 1, 2, 3)
    else:
        raise ValueError(f"Measurement must have length 2 or 4, got {arr.size}")

    meas_pos = tuple(i for i in range(arr.size) if math.isfinite(float(arr[i])))
    if not meas_pos:
        return None, (), ()
    state_idx = tuple(all_state_idx[i] for i in meas_pos)
    return arr, meas_pos, state_idx


def _default_measurement_cov(meas_dim: int) -> np.ndarray:
    if meas_dim == 2:
        return np.diag([0.015**2, 0.015**2])
    if meas_dim == 4:
        return np.diag([0.015**2, 0.15**2, 0.015**2, 0.15**2])
    raise ValueError(f"Unsupported measurement dimension: {meas_dim}")


class DoublePendulumEKF:
    """Causal Extended Kalman Filter using analytic double-pendulum Jacobians."""

    def __init__(
        self,
        params: PendulumParameters,
        initial_state: PhysicalState | np.ndarray | None = None,
        initial_cov: np.ndarray | Sequence[float] | None = None,
        process_noise: np.ndarray | Sequence[float] | None = None,
        measurement_noise: np.ndarray | Sequence[float] | None = None,
        *,
        max_substep: float = 0.005,
        wrap_state: bool = True,
    ) -> None:
        if max_substep <= 0.0 or not math.isfinite(max_substep):
            raise ValueError(f"max_substep must be positive and finite, got {max_substep}")
        self.params = params
        self.max_substep = float(max_substep)
        self.wrap_state = bool(wrap_state)

        if initial_state is None:
            self._x = np.zeros(4, dtype=np.float64)
            self._t = 0.0
        elif isinstance(initial_state, PhysicalState):
            self._x = initial_state.as_array()
            self._t = float(initial_state.timestamp)
            if initial_cov is None and initial_state.covariance is not None:
                initial_cov = initial_state.covariance
        else:
            self._x = np.asarray(initial_state, dtype=np.float64).reshape(4).copy()
            self._t = 0.0

        if self.wrap_state:
            self._x = _wrap_state_angles(self._x)

        self._P = _as_spd(
            _normalize_noise_matrix(
                initial_cov, (0.05**2, 0.5**2, 0.05**2, 0.5**2), "initial_cov"
            )
        )
        # Continuous-time process noise rate matrix (scaled by dt during predict)
        self.Q_rate = _normalize_noise_matrix(
            process_noise, (1e-4, 0.25, 1e-4, 0.25), "process_noise"
        )
        self.R_default = (
            None
            if measurement_noise is None
            else np.asarray(measurement_noise, dtype=np.float64)
        )
        self._last_was_missing = False

    @property
    def timestamp(self) -> float:
        return self._t

    @property
    def state_vector(self) -> np.ndarray:
        return self._x.copy()

    @property
    def covariance(self) -> np.ndarray:
        return self._P.copy()

    @property
    def state(self) -> PhysicalState:
        return PhysicalState.from_array(
            self._t, self._x, status=SampleStatus.ESTIMATED, covariance=self._P
        )

    def predict(self, dt: float) -> PhysicalState:
        """Advance state and covariance forward by ``dt >= 0`` seconds."""
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError(f"dt must be finite and non-negative, got {dt}")
        if dt > 0.0:
            x_pred, stm = _propagate_state_and_stm(
                self._x, dt, self.params, self.max_substep
            )
            if self.wrap_state:
                x_pred = _wrap_state_angles(x_pred)
            p_pred = stm @ self._P @ stm.T + self.Q_rate * dt
            self._x = x_pred
            self._P = _as_spd(p_pred)
            self._t += float(dt)
        return self.state

    def update(
        self,
        measurement: np.ndarray | Sequence[float] | None,
        *,
        measurement_cov: np.ndarray | Sequence[float] | None = None,
        status: SampleStatus = SampleStatus.MEASURED,
    ) -> FilterStepResult:
        """Assimilate a measurement at the current timestamp (no-op if missing)."""
        z_full, meas_pos, state_idx = _parse_measurement(measurement, status)
        if z_full is None:
            self._last_was_missing = True
            return FilterStepResult(
                state=self.state,
                innovation=None,
                innovation_cov=None,
                nis=None,
                was_missing=True,
                observed_indices=(),
            )

        meas_dim = z_full.size
        if measurement_cov is not None:
            r_full = _normalize_noise_matrix(
                measurement_cov,
                np.diag(_default_measurement_cov(meas_dim)),
                "measurement_cov",
            )
        elif self.R_default is not None:
            r_full = _normalize_noise_matrix(
                self.R_default,
                np.diag(_default_measurement_cov(meas_dim)),
                "measurement_noise",
            )
        else:
            r_full = _default_measurement_cov(meas_dim)

        pos_idx = list(meas_pos)
        st_idx = list(state_idx)
        z = z_full[pos_idx]
        r = r_full[np.ix_(pos_idx, pos_idx)]

        h = np.zeros((len(st_idx), 4), dtype=np.float64)
        for row, col in enumerate(st_idx):
            h[row, col] = 1.0

        hx = self._x[st_idx]
        innov = z - hx
        for row, col in enumerate(st_idx):
            if col in _ANGLE_INDICES:
                innov[row] = float(wrap_angle(innov[row]))

        s_mat = _as_spd(h @ self._P @ h.T + r)
        # Solve S @ K.T = H @ P.T instead of explicitly inverting S
        k_mat = np.linalg.solve(s_mat, h @ self._P).T

        x_upd = self._x + k_mat @ innov
        if self.wrap_state:
            x_upd = _wrap_state_angles(x_upd)

        i_kh = np.eye(4, dtype=np.float64) - k_mat @ h
        p_upd = i_kh @ self._P @ i_kh.T + k_mat @ r @ k_mat.T

        self._x = x_upd
        self._P = _as_spd(p_upd)
        self._last_was_missing = False

        nis = float(innov @ np.linalg.solve(s_mat, innov))
        return FilterStepResult(
            state=self.state,
            innovation=innov.copy(),
            innovation_cov=s_mat.copy(),
            nis=nis,
            was_missing=False,
            observed_indices=state_idx,
        )

    def step(
        self,
        timestamp: float,
        measurement: np.ndarray | Sequence[float] | None,
        *,
        measurement_cov: np.ndarray | Sequence[float] | None = None,
        status: SampleStatus = SampleStatus.MEASURED,
    ) -> FilterStepResult:
        """Predict to ``timestamp`` and assimilate ``measurement`` (or predict-only)."""
        dt = float(timestamp) - self._t
        if dt < 0.0:
            raise ValueError(
                f"Non-monotonic timestamp: got {timestamp} < current {self._t}"
            )
        self.predict(dt)
        return self.update(measurement, measurement_cov=measurement_cov, status=status)

    def filter_sequence(
        self,
        timestamps: np.ndarray | Sequence[float],
        measurements: np.ndarray | Sequence[np.ndarray | Sequence[float] | None],
        *,
        measurement_covs: Sequence[np.ndarray | None] | None = None,
        statuses: Sequence[SampleStatus] | None = None,
    ) -> FilterResult:
        """Run the causal EKF over a sequence of observations."""
        return _run_filter_sequence(
            self,
            timestamps,
            measurements,
            measurement_covs=measurement_covs,
            statuses=statuses,
            filter_type="EKF",
        )


class DoublePendulumUKF:
    """Causal Unscented Kalman Filter with circular angle means for the double pendulum."""

    def __init__(
        self,
        params: PendulumParameters,
        initial_state: PhysicalState | np.ndarray | None = None,
        initial_cov: np.ndarray | Sequence[float] | None = None,
        process_noise: np.ndarray | Sequence[float] | None = None,
        measurement_noise: np.ndarray | Sequence[float] | None = None,
        *,
        alpha: float = 0.3,
        beta: float = 2.0,
        kappa: float = 0.0,
        max_substep: float = 0.005,
        wrap_state: bool = True,
    ) -> None:
        if alpha <= 0.0 or alpha > 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if max_substep <= 0.0 or not math.isfinite(max_substep):
            raise ValueError(f"max_substep must be positive and finite, got {max_substep}")

        self.params = params
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.kappa = float(kappa)
        self.max_substep = float(max_substep)
        self.wrap_state = bool(wrap_state)

        n = 4
        self._n = n
        self._lambda = (self.alpha**2) * (n + self.kappa) - n
        self._gamma = math.sqrt(n + self._lambda)
        self._wm = np.full(2 * n + 1, 0.5 / (n + self._lambda), dtype=np.float64)
        self._wc = np.full(2 * n + 1, 0.5 / (n + self._lambda), dtype=np.float64)
        self._wm[0] = self._lambda / (n + self._lambda)
        self._wc[0] = self._lambda / (n + self._lambda) + (1.0 - self.alpha**2 + self.beta)

        if initial_state is None:
            self._x = np.zeros(4, dtype=np.float64)
            self._t = 0.0
        elif isinstance(initial_state, PhysicalState):
            self._x = initial_state.as_array()
            self._t = float(initial_state.timestamp)
            if initial_cov is None and initial_state.covariance is not None:
                initial_cov = initial_state.covariance
        else:
            self._x = np.asarray(initial_state, dtype=np.float64).reshape(4).copy()
            self._t = 0.0

        if self.wrap_state:
            self._x = _wrap_state_angles(self._x)

        self._P = _as_spd(
            _normalize_noise_matrix(
                initial_cov, (0.05**2, 0.5**2, 0.05**2, 0.5**2), "initial_cov"
            )
        )
        self.Q_rate = _normalize_noise_matrix(
            process_noise, (1e-4, 0.25, 1e-4, 0.25), "process_noise"
        )
        self.R_default = (
            None
            if measurement_noise is None
            else np.asarray(measurement_noise, dtype=np.float64)
        )
        self._sigma_points_pred: np.ndarray | None = None

    @property
    def timestamp(self) -> float:
        return self._t

    @property
    def state_vector(self) -> np.ndarray:
        return self._x.copy()

    @property
    def covariance(self) -> np.ndarray:
        return self._P.copy()

    @property
    def state(self) -> PhysicalState:
        return PhysicalState.from_array(
            self._t, self._x, status=SampleStatus.ESTIMATED, covariance=self._P
        )

    def _compute_sigma_points(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        spd = _as_spd(p, min_eig=1e-12)
        try:
            chol = np.linalg.cholesky(spd)
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(spd)
            eigvals = np.maximum(eigvals, 1e-12)
            chol = eigvecs @ np.diag(np.sqrt(eigvals))

        scaled = self._gamma * chol
        sigmas = np.empty((2 * self._n + 1, self._n), dtype=np.float64)
        sigmas[0] = x
        for i in range(self._n):
            sigmas[i + 1] = x + scaled[:, i]
            sigmas[i + 1 + self._n] = x - scaled[:, i]
        return sigmas

    def _circular_weighted_mean(self, sigmas: np.ndarray) -> np.ndarray:
        mean = np.zeros(self._n, dtype=np.float64)
        for k in range(self._n):
            if k in _ANGLE_INDICES:
                sin_sum = float(np.dot(self._wm, np.sin(sigmas[:, k])))
                cos_sum = float(np.dot(self._wm, np.cos(sigmas[:, k])))
                mean[k] = math.atan2(sin_sum, cos_sum)
            else:
                mean[k] = float(np.dot(self._wm, sigmas[:, k]))
        return mean

    def predict(self, dt: float) -> PhysicalState:
        """Propagate sigma points forward by ``dt >= 0`` seconds."""
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError(f"dt must be finite and non-negative, got {dt}")
        if dt > 0.0:
            sigmas = self._compute_sigma_points(self._x, self._P)
            sigmas_prop = np.empty_like(sigmas)
            for idx in range(sigmas.shape[0]):
                sigmas_prop[idx] = _integrate_state(
                    sigmas[idx], dt, self.params, self.max_substep
                )
            x_pred = self._circular_weighted_mean(sigmas_prop)
            if not self.wrap_state:
                # Preserve unwrapped continuity relative to previous mean
                for k in _ANGLE_INDICES:
                    x_pred[k] = self._x[k] + float(wrap_angle(x_pred[k] - self._x[k]))
            p_pred = np.zeros((4, 4), dtype=np.float64)
            for idx in range(sigmas_prop.shape[0]):
                dx = _state_diff_wrapped(sigmas_prop[idx], x_pred)
                p_pred += self._wc[idx] * np.outer(dx, dx)
            p_pred += self.Q_rate * dt

            self._x = x_pred
            self._P = _as_spd(p_pred)
            self._sigma_points_pred = sigmas_prop
            self._t += float(dt)
        return self.state

    def update(
        self,
        measurement: np.ndarray | Sequence[float] | None,
        *,
        measurement_cov: np.ndarray | Sequence[float] | None = None,
        status: SampleStatus = SampleStatus.MEASURED,
    ) -> FilterStepResult:
        """Assimilate a measurement using the scaled unscented transform."""
        z_full, meas_pos, state_idx = _parse_measurement(measurement, status)
        if z_full is None:
            return FilterStepResult(
                state=self.state,
                innovation=None,
                innovation_cov=None,
                nis=None,
                was_missing=True,
                observed_indices=(),
            )

        meas_dim = z_full.size
        if measurement_cov is not None:
            r_full = _normalize_noise_matrix(
                measurement_cov,
                np.diag(_default_measurement_cov(meas_dim)),
                "measurement_cov",
            )
        elif self.R_default is not None:
            r_full = _normalize_noise_matrix(
                self.R_default,
                np.diag(_default_measurement_cov(meas_dim)),
                "measurement_noise",
            )
        else:
            r_full = _default_measurement_cov(meas_dim)

        pos_idx = list(meas_pos)
        st_idx = list(state_idx)
        z = z_full[pos_idx]
        r = r_full[np.ix_(pos_idx, pos_idx)]

        sigmas = (
            self._sigma_points_pred
            if self._sigma_points_pred is not None
            else self._compute_sigma_points(self._x, self._P)
        )
        # Re-draw once consumed so consecutive updates use updated P
        self._sigma_points_pred = None

        z_sigmas = sigmas[:, st_idx]
        m = len(st_idx)
        z_pred = np.zeros(m, dtype=np.float64)
        for row, col in enumerate(st_idx):
            if col in _ANGLE_INDICES:
                z_pred[row] = math.atan2(
                    float(np.dot(self._wm, np.sin(z_sigmas[:, row]))),
                    float(np.dot(self._wm, np.cos(z_sigmas[:, row]))),
                )
            else:
                z_pred[row] = float(np.dot(self._wm, z_sigmas[:, row]))

        s_mat = r.copy()
        p_xz = np.zeros((4, m), dtype=np.float64)
        for idx in range(sigmas.shape[0]):
            dz = z_sigmas[idx] - z_pred
            for row, col in enumerate(st_idx):
                if col in _ANGLE_INDICES:
                    dz[row] = float(wrap_angle(dz[row]))
            dx = _state_diff_wrapped(sigmas[idx], self._x)
            s_mat += self._wc[idx] * np.outer(dz, dz)
            p_xz += self._wc[idx] * np.outer(dx, dz)

        s_mat = _as_spd(s_mat)
        k_mat = np.linalg.solve(s_mat, p_xz.T).T

        innov = z - z_pred
        for row, col in enumerate(st_idx):
            if col in _ANGLE_INDICES:
                innov[row] = float(wrap_angle(innov[row]))

        x_upd = self._x + k_mat @ innov
        if self.wrap_state:
            x_upd = _wrap_state_angles(x_upd)
        p_upd = self._P - k_mat @ s_mat @ k_mat.T

        self._x = x_upd
        self._P = _as_spd(p_upd)

        nis = float(innov @ np.linalg.solve(s_mat, innov))
        return FilterStepResult(
            state=self.state,
            innovation=innov.copy(),
            innovation_cov=s_mat.copy(),
            nis=nis,
            was_missing=False,
            observed_indices=state_idx,
        )

    def step(
        self,
        timestamp: float,
        measurement: np.ndarray | Sequence[float] | None,
        *,
        measurement_cov: np.ndarray | Sequence[float] | None = None,
        status: SampleStatus = SampleStatus.MEASURED,
    ) -> FilterStepResult:
        """Predict to ``timestamp`` and assimilate ``measurement`` (or predict-only)."""
        dt = float(timestamp) - self._t
        if dt < 0.0:
            raise ValueError(
                f"Non-monotonic timestamp: got {timestamp} < current {self._t}"
            )
        self.predict(dt)
        return self.update(measurement, measurement_cov=measurement_cov, status=status)

    def filter_sequence(
        self,
        timestamps: np.ndarray | Sequence[float],
        measurements: np.ndarray | Sequence[np.ndarray | Sequence[float] | None],
        *,
        measurement_covs: Sequence[np.ndarray | None] | None = None,
        statuses: Sequence[SampleStatus] | None = None,
    ) -> FilterResult:
        """Run the causal UKF over a sequence of observations."""
        return _run_filter_sequence(
            self,
            timestamps,
            measurements,
            measurement_covs=measurement_covs,
            statuses=statuses,
            filter_type="UKF",
        )


def _run_filter_sequence(
    filt: DoublePendulumEKF | DoublePendulumUKF,
    timestamps: np.ndarray | Sequence[float],
    measurements: np.ndarray | Sequence[np.ndarray | Sequence[float] | None],
    *,
    measurement_covs: Sequence[np.ndarray | None] | None,
    statuses: Sequence[SampleStatus] | None,
    filter_type: str,
) -> FilterResult:
    t_arr = np.asarray(timestamps, dtype=np.float64)
    n = t_arr.size
    if len(measurements) != n:
        raise ValueError(
            f"measurements length ({len(measurements)}) != timestamps length ({n})"
        )
    if measurement_covs is not None and len(measurement_covs) != n:
        raise ValueError("measurement_covs length must match timestamps length")
    if statuses is not None and len(statuses) != n:
        raise ValueError("statuses length must match timestamps length")

    states = np.empty((n, 4), dtype=np.float64)
    covs = np.empty((n, 4, 4), dtype=np.float64)
    missing_mask = np.zeros(n, dtype=bool)
    nis = np.full(n, np.nan, dtype=np.float64)
    phys_states: list[PhysicalState] = []
    innovations: list[np.ndarray | None] = []

    for i in range(n):
        ti = float(t_arr[i])
        if i == 0 and ti != filt.timestamp:
            # Align filter clock to first sample without negative-dt error
            filt._t = ti  # noqa: SLF001
        mcov = None if measurement_covs is None else measurement_covs[i]
        st = SampleStatus.MEASURED if statuses is None else statuses[i]
        res = filt.step(ti, measurements[i], measurement_cov=mcov, status=st)
        states[i] = res.state.as_array()
        covs[i] = filt.covariance
        missing_mask[i] = res.was_missing
        if res.nis is not None:
            nis[i] = res.nis
        phys_states.append(res.state)
        innovations.append(res.innovation)

    return FilterResult(
        timestamps=t_arr.copy(),
        states=states,
        covariances=covs,
        physical_states=phys_states,
        missing_mask=missing_mask,
        nis=nis,
        innovations=innovations,
        filter_type=filter_type,
        metadata={
            "n_samples": n,
            "n_missing": int(np.sum(missing_mask)),
            "wrap_state": filt.wrap_state,
        },
    )
