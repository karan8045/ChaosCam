"""Method C: Rosenstein (1993) experimental time-series largest Lyapunov estimator.

Implements the small-dataset algorithm of Rosenstein, Collins, & De Luca (1993)
with strict scientific-integrity safeguards for real laboratory video data:
- Timestamp validation (monotonicity, finiteness, jitter check).
- Delay selection via Average Mutual Information (AMI).
- Embedding dimension selection via False Nearest Neighbors (FNN).
- Dominant period estimation and Theiler window exclusion.
- KD-tree nearest-neighbor search (``scipy.spatial.cKDTree``).
- Unsaturated exponential-region linear fit (NEVER forcing positive slope).
- Block-bootstrap confidence interval over reference trajectories.
- Explicit nonstationarity (decaying pendulum), noise, short-series, and
  periodicity checks returning ``status="inconclusive"`` with ``exponent=None``
  whenever evidence is insufficient to support a Lyapunov estimate.

IMPORTANT: A positive slope on a noisy or decaying experimental time series is
NOT proof of deterministic chaos. See ``docs/CHAOS_THEORY.md`` for pitfalls.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from chaoscam.chaos.divergence import fit_exponential_region
from chaoscam.contracts.diagnostics import LyapunovResult
from chaoscam.nonlinear.embedding import (
    delay_embed,
    estimate_delay_ami,
    false_nearest_neighbors,
)


def _estimate_mean_period_samples(x: np.ndarray, dt: float) -> float:
    """Estimate dominant oscillation period in samples from the power spectrum."""
    centered = x - np.mean(x)
    n = centered.size
    window = np.hanning(n)
    spec = np.abs(np.fft.rfft(centered * window)) ** 2
    if spec.size <= 2:
        return max(4.0, n / 4.0)
    spec[0] = 0.0  # exclude DC
    peak_idx = int(np.argmax(spec))
    if peak_idx <= 0 or spec[peak_idx] <= 0.0:
        return max(4.0, n / 8.0)
    freqs = np.fft.rfftfreq(n, d=dt)
    f_dom = float(freqs[peak_idx])
    if f_dom <= 0.0:
        return max(4.0, n / 8.0)
    return float(1.0 / (f_dom * dt))


def _estimate_high_freq_noise_ratio(x: np.ndarray) -> float:
    """Rough noise-to-signal amplitude ratio via second-difference estimator.

    For smooth signal ``s(t)`` plus i.i.d. white noise ``eta``, the second
    difference ``d2 = x[t+2] - 2*x[t+1] + x[t]`` has ``Var(d2) ~= 6 * sigma_eta^2``.
    """
    if x.size < 10:
        return 0.0
    sig_std = float(np.std(x))
    if sig_std <= 0.0:
        return float("inf")
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    noise_std = float(np.std(d2) / np.sqrt(6.0))
    return float(noise_std / sig_std)


def _stationarity_amplitude_ratio(x: np.ndarray) -> float:
    """Ratio of final-quarter RMS to first-quarter RMS (detects decaying pendulums)."""
    q = max(4, x.size // 4)
    centered = x - np.mean(x)
    rms_start = float(np.sqrt(np.mean(centered[:q] ** 2)))
    rms_end = float(np.sqrt(np.mean(centered[-q:] ** 2)))
    if rms_start <= 0.0:
        return 1.0 if rms_end <= 0.0 else float("inf")
    return rms_end / rms_start


def rosenstein_lyapunov(
    series: np.ndarray,
    timestamps: np.ndarray | None = None,
    *,
    dt: float | None = None,
    embedding_dim: int | None = None,
    delay_samples: int | None = None,
    max_delay: int | None = None,
    theiler_window: int | None = None,
    max_lag_steps: int | None = None,
    fit_range_s: tuple[float, float] | None = None,
    min_neighbors: int = 25,
    n_bootstrap: int = 200,
    bootstrap_block_size: int | None = None,
    seed: int = 0,
    min_samples: int = 200,
    min_r_squared: float = 0.80,
    min_log_growth: float = 0.6,
    max_noise_ratio: float = 0.20,
    stationarity_bounds: tuple[float, float] = (0.55, 1.80),
    jitter_rel_tol: float = 0.10,
) -> LyapunovResult:
    """Estimate the largest Lyapunov exponent from a scalar experimental time series.

    In ``LyapunovResult``, ``time_series_t`` is the divergence lag time (``s``)
    and ``time_series_lambda`` is the average logarithmic divergence curve
    ``<ln d_j(k)>`` whose unsaturated linear slope is ``lambda_1`` (``1/s``).
    """
    arr = np.asarray(series, dtype=np.float64).ravel()
    warnings_list: list[str] = []

    if arr.size < 16 or not np.all(np.isfinite(arr)):
        return LyapunovResult(
            method="rosenstein",
            exponent=None,
            status="inconclusive",
            notes="Time series is too short (<16 samples) or contains non-finite values.",
            metadata={"n_samples": int(arr.size), "warnings": ["invalid_or_short_series"]},
        )

    # Validate timestamps / sampling interval
    if timestamps is not None:
        ts = np.asarray(timestamps, dtype=np.float64).ravel()
        if ts.size != arr.size:
            return LyapunovResult(
                method="rosenstein",
                exponent=None,
                status="failed",
                notes=f"timestamps length ({ts.size}) does not match series length ({arr.size}).",
            )
        if not np.all(np.isfinite(ts)):
            return LyapunovResult(
                method="rosenstein",
                exponent=None,
                status="failed",
                notes="timestamps contain non-finite values.",
            )
        dts = np.diff(ts)
        if np.any(dts <= 0.0):
            return LyapunovResult(
                method="rosenstein",
                exponent=None,
                status="failed",
                notes="timestamps must be strictly monotonically increasing.",
            )
        eff_dt = float(np.median(dts))
        rel_jitter = float(np.std(dts) / eff_dt) if eff_dt > 0.0 else float("inf")
        if rel_jitter > jitter_rel_tol:
            warnings_list.append(
                f"Non-uniform timestamps detected (rel std={rel_jitter:.3f} > {jitter_rel_tol:.2f}); "
                "uniform resampling is recommended before delay embedding."
            )
    else:
        eff_dt = 1.0 if dt is None else float(dt)
        if eff_dt <= 0.0 or not np.isfinite(eff_dt):
            raise ValueError(f"dt must be finite and positive, got {dt}")
        rel_jitter = 0.0

    # Constant-series check
    sig_std = float(np.std(arr))
    if sig_std <= 1e-12:
        return LyapunovResult(
            method="rosenstein",
            exponent=None,
            status="inconclusive",
            notes="Time series has negligible variance; Lyapunov exponent is undefined.",
            metadata={"n_samples": int(arr.size), "warnings": ["constant_series"]},
        )

    if arr.size < min_samples:
        warnings_list.append(
            f"Series has only {arr.size} samples (< recommended {min_samples}); result is unreliable."
        )

    # Nonstationarity / amplitude-decay check (critical for real damped pendulums)
    stat_ratio = _stationarity_amplitude_ratio(arr)
    is_nonstationary = not (stationarity_bounds[0] <= stat_ratio <= stationarity_bounds[1])
    if is_nonstationary:
        warnings_list.append(
            f"Nonstationary amplitude change detected (end/start RMS ratio={stat_ratio:.2f}; "
            "typical of a decaying damped pendulum)."
        )

    # Noise estimate (second-difference proxy)
    noise_ratio = _estimate_high_freq_noise_ratio(arr)
    is_very_noisy = noise_ratio > max_noise_ratio
    if is_very_noisy:
        warnings_list.append(
            f"High estimated measurement noise (noise/signal ratio={noise_ratio:.3f} > {max_noise_ratio:.2f})."
        )

    # Normalize to zero mean and unit std for numerically well-scaled distances
    x_norm = (arr - np.mean(arr)) / sig_std

    # Delay selection (AMI first local minimum)
    if delay_samples is None:
        eff_max_delay = min(max(10, arr.size // 10), 120) if max_delay is None else int(max_delay)
        ami_res = estimate_delay_ami(x_norm, max_lag=eff_max_delay)
        tau = int(ami_res.delay_samples)
        delay_source = ami_res.criterion
        if not ami_res.found_clear_minimum:
            warnings_list.append("AMI had no clear interior local minimum; delay selection used fallback.")
    else:
        tau = int(delay_samples)
        delay_source = "user_specified"
    if tau < 1:
        raise ValueError(f"delay_samples must be >= 1, got {tau}")

    # Embedding dimension selection (FNN)
    if embedding_dim is None:
        fnn_res = false_nearest_neighbors(x_norm, tau, max_dim=7, fnn_threshold=0.05)
        if fnn_res.recommended_dim is not None:
            m = max(2, int(fnn_res.recommended_dim))
            dim_source = "fnn"
        else:
            # Conservative fallback when FNN does not drop cleanly
            m = 4
            dim_source = "fnn_fallback"
            warnings_list.append(f"FNN did not converge below 5%; fell back to embedding_dim={m}.")
    else:
        m = int(embedding_dim)
        dim_source = "user_specified"
    if m < 2:
        raise ValueError(f"embedding_dim must be >= 2, got {m}")

    # Check embedding feasibility
    n_vec = x_norm.size - (m - 1) * tau
    if n_vec < max(40, min_neighbors + 10):
        return LyapunovResult(
            method="rosenstein",
            exponent=None,
            status="inconclusive",
            notes=(
                f"Embedded trajectory too short ({n_vec} vectors for m={m}, tau={tau}). "
                "Collect longer data or reduce embedding dimension/delay."
            ),
            metadata={
                "n_samples": int(arr.size),
                "embedding_dim": m,
                "delay_samples": tau,
                "warnings": warnings_list,
            },
        )

    emb_res = delay_embed(x_norm, dimension=m, delay_samples=tau)
    emb = emb_res.embedded

    # Dominant mean period and Theiler window
    mean_period_samples = _estimate_mean_period_samples(x_norm, eff_dt)
    mean_period_s = mean_period_samples * eff_dt
    if theiler_window is None:
        w = int(max(tau, min(n_vec // 4, round(mean_period_samples))))
    else:
        w = max(0, int(theiler_window))
    if w >= n_vec // 2:
        w = max(1, n_vec // 6)
        warnings_list.append(f"Theiler window clamped to {w} samples due to finite series length.")

    # Choose maximum divergence tracking horizon
    if max_lag_steps is None:
        k_max = int(min(n_vec // 4, max(20, round(3.0 * mean_period_samples))))
    else:
        k_max = int(max_lag_steps)
    k_max = max(5, min(k_max, n_vec - 10))

    usable_n = n_vec - k_max
    if usable_n < min_neighbors:
        return LyapunovResult(
            method="rosenstein",
            exponent=None,
            status="inconclusive",
            notes=f"Insufficient reference points ({usable_n}) after reserving horizon k_max={k_max}.",
            metadata={
                "n_samples": int(arr.size),
                "embedding_dim": m,
                "delay_samples": tau,
                "theiler_window": w,
                "k_max": k_max,
                "warnings": warnings_list,
            },
        )

    # Nearest-neighbor search with Theiler exclusion (search over all usable points)
    tree = cKDTree(emb[:usable_n])
    k_query = min(usable_n, max(16, 2 * w + 12))
    dists, nbrs = tree.query(emb[:usable_n], k=k_query)
    if k_query == 1:
        dists = dists[:, np.newaxis]
        nbrs = nbrs[:, np.newaxis]

    pair_i: list[int] = []
    pair_j: list[int] = []
    for i in range(usable_n):
        d_row = dists[i]
        n_row = nbrs[i]
        for col in range(d_row.size):
            j = int(n_row[col])
            if abs(i - j) > w and d_row[col] > 1e-10:
                pair_i.append(i)
                pair_j.append(j)
                break

    if len(pair_i) < min_neighbors:
        return LyapunovResult(
            method="rosenstein",
            exponent=None,
            status="inconclusive",
            notes=(
                f"Found only {len(pair_i)} valid nearest-neighbor pairs outside Theiler window W={w} "
                f"(< min_neighbors={min_neighbors})."
            ),
            metadata={
                "n_pairs": len(pair_i),
                "embedding_dim": m,
                "delay_samples": tau,
                "theiler_window": w,
                "warnings": warnings_list,
            },
        )

    idx_i = np.asarray(pair_i, dtype=np.int64)
    idx_j = np.asarray(pair_j, dtype=np.int64)
    n_pairs = int(idx_i.size)

    # Track log distances for every pair across lags k = 0 .. k_max
    # Shape: (n_pairs, k_max + 1)
    log_d = np.empty((n_pairs, k_max + 1), dtype=np.float64)
    tiny = 1e-12
    for k in range(k_max + 1):
        diff_k = emb[idx_i + k] - emb[idx_j + k]
        dist_k = np.sqrt(np.sum(diff_k * diff_k, axis=1))
        log_d[:, k] = np.log(np.maximum(dist_k, tiny))

    div_curve = np.mean(log_d, axis=0)
    lag_t = np.arange(k_max + 1, dtype=np.float64) * eff_dt

    # Skip lag 0 during automatic fit to avoid single-step noise-floor jumps masquerading as growth
    if fit_range_s is not None:
        fit_t_start, fit_t_end = float(fit_range_s[0]), float(fit_range_s[1])
        fit_res = fit_exponential_region(
            lag_t,
            div_curve,
            t_start=fit_t_start,
            t_end=fit_t_end,
            min_points=6,
        )
    else:
        fit_res = fit_exponential_region(
            lag_t[1:],
            div_curve[1:],
            min_points=8,
            saturation_fraction=0.80,
        )

    raw_slope = fit_res.slope
    r_sq = fit_res.r_squared
    dyn_range = float(fit_res.metadata.get("dynamic_range_log", 0.0))

    # Block-bootstrap CI over reference trajectories j inside the same fit window
    ci: tuple[float, float] | None = None
    if fit_res.t_start is not None and fit_res.t_end is not None and n_bootstrap > 0:
        win_mask = (lag_t >= fit_res.t_start) & (lag_t <= fit_res.t_end)
        t_win = lag_t[win_mask]
        if t_win.size >= 4:
            dt_c = t_win - np.mean(t_win)
            s_tt = float(np.dot(dt_c, dt_c))
            if s_tt > 0.0:
                # Slope contribution for each pair is linear in its log_d row!
                pair_slopes = (log_d[:, win_mask] @ dt_c) / s_tt
                rng = np.random.default_rng(seed)
                b_size = (
                    max(1, min(n_pairs // 5, max(5, int(round(mean_period_samples / 2.0)))))
                    if bootstrap_block_size is None
                    else max(1, int(bootstrap_block_size))
                )
                n_blocks = max(1, int(np.ceil(n_pairs / b_size)))
                boot_means = np.empty(n_bootstrap, dtype=np.float64)
                for b_idx in range(n_bootstrap):
                    starts = rng.integers(0, max(1, n_pairs - b_size + 1), size=n_blocks)
                    sample_idx = np.concatenate([np.arange(s, s + b_size) for s in starts])[:n_pairs]
                    boot_means[b_idx] = float(np.mean(pair_slopes[sample_idx]))
                ci = (float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975)))

    # Check for pronounced periodic dips in the divergence curve (hallmark of periodic orbits)
    curve_span = float(np.max(div_curve) - np.min(div_curve))
    running_max = np.maximum.accumulate(div_curve)
    max_pullback = float(np.max(running_max - div_curve))
    shows_periodic_return = curve_span > 0.1 and (max_pullback / curve_span) > 0.55

    # Honest decision logic — never force positive or claim chaos from weak/noisy slopes
    issues: list[str] = []
    if arr.size < min_samples:
        issues.append(f"short series ({arr.size} < {min_samples})")
    if is_nonstationary:
        issues.append(f"nonstationary/decaying signal (ratio={stat_ratio:.2f})")
    if is_very_noisy:
        issues.append(f"high noise (ratio={noise_ratio:.3f})")
    if rel_jitter > jitter_rel_tol:
        issues.append(f"high timestamp jitter ({rel_jitter:.3f})")
    if raw_slope is None or r_sq is None:
        issues.append("fit window insufficient")
    else:
        if r_sq < min_r_squared:
            issues.append(f"poor linearity (R^2={r_sq:.3f} < {min_r_squared:.2f})")
        if raw_slope > 0.0 and dyn_range < min_log_growth:
            issues.append(
                f"insufficient exponential growth span ({dyn_range:.2f} < {min_log_growth:.2f} nats)"
            )
        if shows_periodic_return:
            issues.append("divergence curve folds back downward (periodic/quasi-periodic signature)")
        if raw_slope > 0.0 and ci is not None and ci[0] <= 0.0:
            issues.append("95% bootstrap CI overlaps zero")
        if raw_slope <= 0.0:
            issues.append(f"non-positive slope ({raw_slope:.4f} 1/s)")

    if not issues and raw_slope is not None:
        status = "converged"
        exponent: float | None = float(raw_slope)
        notes = (
            f"Rosenstein estimate lambda_1 = {exponent:.4f} 1/s "
            f"(R^2={r_sq:.3f}, 95% CI [{ci[0]:.4f}, {ci[1]:.4f}] if available; "
            f"m={m}, tau={tau}, W={w}, pairs={n_pairs}). "
            "Note: Experimental time-series slopes require independent validation against model physics."
        )
        if ci is not None:
            notes = (
                f"Rosenstein estimate lambda_1 = {exponent:.4f} 1/s "
                f"(R^2={r_sq:.3f}, 95% CI [{ci[0]:.4f}, {ci[1]:.4f}]; "
                f"m={m}, tau={tau}, W={w}, pairs={n_pairs}). "
                "Experimental slopes are suggestive, not standalone proof of chaos."
            )
    else:
        status = "inconclusive"
        exponent = None
        raw_str = "None" if raw_slope is None else f"{raw_slope:.4f} 1/s"
        notes = (
            f"Rosenstein estimate inconclusive (raw slope={raw_str}). "
            f"Reasons: {'; '.join(issues)}."
        )

    return LyapunovResult(
        method="rosenstein",
        exponent=exponent,
        spectrum=None,
        time_series_t=lag_t,
        time_series_lambda=div_curve,
        status=status,
        confidence_interval=ci,
        units="1/s",
        notes=notes,
        metadata={
            "raw_exponent": raw_slope,
            "r_squared": r_sq,
            "dynamic_range_log": dyn_range,
            "residuals": fit_res.residuals,
            "fit_t_start": fit_res.t_start,
            "fit_t_end": fit_res.t_end,
            "fit_status": fit_res.status,
            "embedding_dim": m,
            "embedding_dim_source": dim_source,
            "delay_samples": tau,
            "delay_source": delay_source,
            "theiler_window": w,
            "mean_period_s": mean_period_s,
            "n_pairs": n_pairs,
            "dt": eff_dt,
            "timestamp_rel_jitter": rel_jitter,
            "stationarity_ratio": stat_ratio,
            "noise_ratio": noise_ratio,
            "periodic_return_detected": shows_periodic_return,
            "time_series_type": "log_divergence_curve",
            "warnings": warnings_list,
            "issues": issues,
        },
    )
