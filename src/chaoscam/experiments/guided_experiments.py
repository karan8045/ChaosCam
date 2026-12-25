"""Catalog of all 10 guided ChaosCam experiments (Experiments A through J)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from chaoscam.contracts.parameters import GRAVITY_PRESETS, ModelType, PendulumParameters


@dataclass(frozen=True)
class ExperimentSpec:
    """Complete scientific protocol specification for a guided experiment."""

    id: str
    code: str
    title: str
    subtitle: str
    category: str
    objective: str
    required_materials: tuple[str, ...]
    setup_instructions: tuple[str, ...]
    theory_summary: str
    equations: tuple[str, ...]
    procedure_steps: tuple[str, ...]
    expected_behavior: str
    error_sources: tuple[str, ...]
    limitations: tuple[str, ...]
    recommended_params: PendulumParameters
    recommended_state0: tuple[float, float, float, float]  # [theta1, omega1, theta2, omega2]
    recommended_duration_s: float
    recommended_fps: int
    key_metrics: tuple[str, ...]
    supports_simulation_only: bool = True
    supports_physical_video: bool = True


_STANDARD_PHYSICAL_MATERIALS = (
    "Assembled ChaosCam double pendulum (Design A or Design B)",
    "Printed color tracking markers P0 (Blue), P1 (Green), P2 (Red)",
    "Printed 10 cm calibration ruler or 4-point perspective target sheet",
    "Rigid tripod / clamp mount and camera (>= 60 fps, manual exposure preferred)",
    "Matte neutral backdrop and flicker-free diffuse lighting",
)


EXPERIMENTS: dict[str, ExperimentSpec] = {
    "A": ExperimentSpec(
        id="A",
        code="EXP_A_SMALL_ANGLE",
        title="Small-Angle Coupled Oscillations & Normal Modes",
        subtitle="Linear regime validation against analytical eigenvalues",
        category="linear_mechanics",
        objective=(
            "Verify spatial calibration, angle sign conventions, and Lagrangian dynamics "
            "in the small-angle regime (|theta| < 0.25 rad) by comparing measured beat "
            "and normal-mode frequencies against analytical normal-mode predictions."
        ),
        required_materials=_STANDARD_PHYSICAL_MATERIALS + ("Digital caliper or steel ruler",),
        setup_instructions=(
            "Level the pivot support and place the camera square to the swing plane.",
            "Calibrate scale using the 10 cm ruler or 4-point perspective target.",
            "Ensure marker centerlines align with the physical bearing axes.",
        ),
        theory_summary=(
            "For small angles, sin(theta) ≈ theta and cos(theta) ≈ 1 linearize the "
            "double pendulum into a two-degree-of-freedom coupled harmonic oscillator. "
            "General low-energy motion is a superposition of a slow in-phase mode and "
            "a faster anti-phase mode, producing classic amplitude beating."
        ),
        equations=(
            "M q_ddot + K q = 0",
            "det(K - omega^2 M) = 0  (for equal point masses, equal L: omega_± = sqrt(g/L * (2 ± sqrt(2))))",
            "theta1(t) ≈ A cos(omega_- t) + B cos(omega_+ t)",
        ),
        procedure_steps=(
            "Record a baseline frame with the pendulum hanging vertically at rest to verify P0 and vertical reference.",
            "Displace the pendulum gently to theta1 ≈ 0.15 rad, theta2 ≈ 0.15 rad (in-phase mode) and release cleanly without push.",
            "Record 15–20 s of motion and inspect the FFT/peak spectrum of theta1(t) and theta2(t).",
            "Repeat with theta1 ≈ +0.15 rad, theta2 ≈ -0.15 rad (anti-phase mode).",
            "Repeat displacing only the upper or lower arm to observe coupled energy beating.",
        ),
        expected_behavior=(
            "Smooth, near-sinusoidal traces with minimal phase drift, two sharp spectral peaks "
            "matching omega_- and omega_+, and negligible divergence between simulation and measurement "
            "over several oscillation periods."
        ),
        error_sources=(
            "Residual release velocity (pushing instead of dropping from rest)",
            "Incorrect pivot-to-joint length measurement shifting eigenfrequencies as L^(-1/2)",
            "Bearing stiction distorting low-amplitude turnarounds",
            "Rigid-arm inertia lowering both normal-mode frequencies compared with the point-mass prediction",
        ),
        limitations=(
            "Small-angle linearization breaks down above roughly 0.3 rad (~17 deg).",
            "Low-amplitude noise dominates if camera pixels_per_meter is below ~300 px/m.",
        ),
        recommended_params=PendulumParameters(
            m1=0.10, m2=0.10, L1=0.25, L2=0.25, g=GRAVITY_PRESETS["Earth"],
            c1=0.0, c2=0.0, model_type=ModelType.POINT_MASS,
        ),
        recommended_state0=(0.15, 0.0, 0.0, 0.0),
        recommended_duration_s=15.0,
        recommended_fps=60,
        key_metrics=("dominant_freq_hz", "mode_freq_error_pct", "rmse_theta_rad", "amplitude_decay_rate"),
    ),
    "B": ExperimentSpec(
        id="B",
        code="EXP_B_ENERGY_BUDGET",
        title="Energy Conservation & Dissipation Budget",
        subtitle="Separating numerical drift from physical friction losses",
        category="energetics",
        objective=(
            "Track kinetic (translational + rotational), gravitational potential, and total "
            "mechanical energy E(t) = T + V over time. Verify numerical conservation in "
            "undamped simulations and compare experimental energy decay against viscous dissipation."
        ),
        required_materials=_STANDARD_PHYSICAL_MATERIALS + ("Kitchen/lab scale (0.1 g resolution)",),
        setup_instructions=(
            "Weigh each link assembly separately and record m1, m2 in kilograms.",
            "Set V = 0 at the horizontal plane through upper pivot P0.",
            "Use shutter speed <= 1/250 s to limit velocity-estimation blur at the swing bottom.",
        ),
        theory_summary=(
            "In a conservative Lagrangian system, total energy E(t) = T(q, q_dot) + V(q) "
            "is strictly constant. With viscous upper-pivot damping c1 and relative lower-joint "
            "damping c2, mechanical energy decreases monotonically at the instantaneous rate "
            "dE/dt = -c1*omega1^2 - c2*(omega2 - omega1)^2."
        ),
        equations=(
            "E = T_trans + T_rot + V",
            "V = -m1 g r1 cos(theta1) - m2 g (L1 cos(theta1) + r2 cos(theta2))",
            "dE/dt = -c1 * omega1^2 - c2 * (omega2 - omega1)^2  (viscous only)",
        ),
        procedure_steps=(
            "Run an undamped DOP853 simulation to confirm numerical relative drift stays < 1e-8.",
            "Release the physical pendulum from a medium angle (~1.0 rad) and record until amplitude noticeably decays.",
            "Plot T(t), V(t), and E(t) together; inspect energy spikes during fast passages.",
            "Compare measured E(t) against the integrated viscous power dissipation budget.",
        ),
        expected_behavior=(
            "T and V exchange out of phase with smooth, nearly monotonic decay in E(t) for real hardware. "
            "Spikes in reconstructed E(t) indicate velocity differentiation noise, motion blur, or scale error."
        ),
        error_sources=(
            "Finite-difference amplification of marker localization noise when computing omega1, omega2",
            "Out-of-plane swing transferring energy into unmodeled lateral kinetic energy",
            "Dry Coulomb bearing friction causing steeper decay at low speeds than pure viscous damping",
            "Aerodynamic quadratic drag dominating at high angular speeds",
        ),
        limitations=(
            "A 2D monocular camera cannot observe out-of-plane kinetic energy.",
            "Accurate absolute joules require measured masses and, for physical rods, rigid-body inertia.",
        ),
        recommended_params=PendulumParameters(
            m1=0.12, m2=0.10, L1=0.25, L2=0.25, g=GRAVITY_PRESETS["Earth"],
            c1=0.002, c2=0.001, model_type=ModelType.RIGID_BODY,
        ),
        recommended_state0=(1.2, 0.0, 0.8, 0.0),
        recommended_duration_s=20.0,
        recommended_fps=120,
        key_metrics=("initial_energy_j", "max_energy_drift_j", "relative_drift", "dissipation_residual_j"),
    ),
    "C": ExperimentSpec(
        id="C",
        code="EXP_C_MODEL_COMPARISON",
        title="Point-Mass vs. Rigid-Body Model Comparison",
        subtitle="Why real ruler/rod pendulums cannot be treated as massless strings",
        category="modeling",
        objective=(
            "Quantitatively compare ideal point-mass predictions (r=L, I=0) against "
            "distributed-mass rigid-body predictions (measured r_i, I_i) on identical initial "
            "conditions and physical hardware."
        ),
        required_materials=_STANDARD_PHYSICAL_MATERIALS + (
            "Precision balance scale",
            "Knife-edge balance stand (for center-of-mass r_i measurement)",
            "Stopwatch / video timer (for single-link compound period inertia measurement)",
        ),
        setup_instructions=(
            "Measure each arm's mass m_i, pivot-to-pivot length L_i, and center-of-mass distance r_i.",
            "Measure each arm's moment of inertia I_i about its COM using small-angle single-link swing timing.",
            "Verify uniform-rod defaults (r=L/2, I=mL^2/12) only if arms have negligible end hardware.",
        ),
        theory_summary=(
            "A rigid rod carries rotational kinetic energy (1/2) I_i omega_i^2 and feels gravity "
            "at r_i < L_i rather than at the tip L_i. For a uniform rod of length L, its effective "
            "simple-pendulum length is (2/3) L — meaning a point-mass model at L predicts a "
            "period ~22.5% too slow even before nonlinear coupling amplifies the error."
        ),
        equations=(
            "T_i = (1/2) m_i ||v_com,i||^2 + (1/2) I_i omega_i^2",
            "I_pivot = m g r (T_0 / (2 pi))^2  =>  I_com = I_pivot - m r^2",
            "Uniform rod effective length: L_eff = I_pivot / (m r) = (2/3) L",
        ),
        procedure_steps=(
            "Measure L1, L2, m1, m2, r1, r2, and I1, I2 for the physical double pendulum.",
            "Start from identical state0 (~0.8–1.5 rad) and integrate both POINT_MASS and RIGID_BODY models.",
            "Compare forecast RMSE and oscillation frequency against the tracked real trajectory.",
            "Verify limiting case: setting r1=L1, r2=L2, I1=I2=0 reproduces POINT_MASS identically.",
        ),
        expected_behavior=(
            "POINT_MASS rapidly drifts out of phase with real ruler/rod hardware within 1–2 swings, "
            "whereas RIGID_BODY remains synchronized significantly longer."
        ),
        error_sources=(
            "Ignoring bolt/bearing mass concentrated at joints (shifts r_i away from L/2)",
            "Including attached arm 2 mass when measuring arm 1 alone",
            "Timing too few cycles during compound-pendulum inertia calibration",
        ),
        limitations=(
            "Bearing housing mass on the lower joint couples to both arms unless decomposed carefully.",
            "Even an exact rigid-body model still diverges eventually in chaotic high-energy regimes.",
        ),
        recommended_params=PendulumParameters(
            m1=0.10, m2=0.10, L1=0.25, L2=0.25, g=GRAVITY_PRESETS["Earth"],
            c1=0.0, c2=0.0, model_type=ModelType.RIGID_BODY,
        ),
        recommended_state0=(1.0, 0.0, 1.0, 0.0),
        recommended_duration_s=10.0,
        recommended_fps=60,
        key_metrics=("point_mass_rmse_rad", "rigid_body_rmse_rad", "phase_drift_rate", "freq_shift_pct"),
    ),
    "D": ExperimentSpec(
        id="D",
        code="EXP_D_BUTTERFLY_EFFECT",
        title="Sensitive Dependence & The Butterfly Effect",
        subtitle="Exponential divergence of nearly identical high-energy states",
        category="chaos",
        objective=(
            "Demonstrate deterministic sensitive dependence on initial conditions by launching "
            "twin trajectories separated by a tiny angular perturbation (e.g., 1e-4 to 1e-2 rad) "
            "and measuring the divergence curve ||delta x(t)|| on a logarithmic scale."
        ),
        required_materials=_STANDARD_PHYSICAL_MATERIALS + (
            "Optional mechanical release jig with repeatable stop pin",
        ),
        setup_instructions=(
            "Use a high-energy starting pose near or above horizontal (e.g. theta1 = theta2 = 2.0 rad).",
            "For physical repeats, record two consecutive releases from the same release stop.",
            "Keep lighting, frame rate, and calibration fixed across both runs.",
        ),
        theory_summary=(
            "In a chaotic regime, an infinitesimal separation ||delta(0)|| grows exponentially "
            "as ||delta(t)|| ≈ ||delta(0)|| exp(lambda_1 t) until it saturates at the attractor "
            "diameter (~pi rad). Because both trajectories obey the exact same deterministic ODE, "
            "divergence arises from phase-space stretching, not randomness."
        ),
        equations=(
            "||delta(t)|| ≈ ||delta(0)|| * exp(lambda_1 * t)  (pre-saturation)",
            "t_predict ≈ (1 / lambda_1) * ln(tolerance / ||delta(0)||)",
        ),
        procedure_steps=(
            "Run twin simulations starting at state0 and state0 + [1e-4, 0, 0, 0].",
            "Plot tip distance d(t) = ||r2_a(t) - r2_b(t)|| on both linear and semilog axes.",
            "Identify the linear-slope region on the semilog plot before saturation.",
            "Repeat with two carefully matched physical releases and compare the physical repeatability error.",
        ),
        expected_behavior=(
            "Trajectories overlap visually for several characteristic times, then rapidly separate "
            "and become completely uncorrelated — often flipping in opposite directions."
        ),
        error_sources=(
            "Uncontrolled hand tremor during physical release exceeding the target delta_theta",
            "Numerical solver tolerance too loose (can mimic artificial divergence)",
            "Air currents or table vibrations perturbing one run relative to the other",
        ),
        limitations=(
            "Real hardware cannot achieve 1e-4 rad release repeatability without a precision latch.",
            "Once ||delta(t)|| reaches attractor size, separation stops growing and oscillates.",
        ),
        recommended_params=PendulumParameters(
            m1=0.10, m2=0.10, L1=0.25, L2=0.25, g=GRAVITY_PRESETS["Earth"],
            c1=0.0, c2=0.0, model_type=ModelType.POINT_MASS,
        ),
        recommended_state0=(2.0944, 0.0, 2.0944, 0.0),  # 120 deg, 120 deg
        recommended_duration_s=15.0,
        recommended_fps=120,
        key_metrics=("initial_sep_rad", "saturation_time_s", "slope_estimate_inv_s", "tip_max_sep_m"),
    ),
    "E": ExperimentSpec(
        id="E",
        code="EXP_E_PREDICTABILITY_HORIZON",
        title="Predictability Horizon vs. Initial Uncertainty",
        subtitle="Quantifying 'How far into the future can physics see?'",
        category="prediction",
        objective=(
            "Issue frozen, zero-future-leakage open-loop forecasts from real or synthetic "
            "states and measure how the predictability horizon H(epsilon) scales with energy, "
            "initial state covariance, and error tolerance."
        ),
        required_materials=_STANDARD_PHYSICAL_MATERIALS,
        setup_instructions=(
            "Run EKF/state estimation up to origin_time t0 to freeze the initial state and covariance.",
            "Disable future observations when evaluating open-loop forecasts.",
        ),
        theory_summary=(
            "Even a perfect model has a finite forecast horizon when initial state error sigma_0 > 0 "
            "in a chaotic system. The horizon scales only logarithmically with measurement precision: "
            "cutting initial error by 10x adds only ln(10)/lambda_1 seconds of reliable prediction."
        ),
        equations=(
            "H(eps) = inf { t - t0 : ||r2_pred(t) - r2_obs(t)|| > eps }",
            "H(eps) ≈ (1 / lambda_1) * ln(eps / sigma_0)",
        ),
        procedure_steps=(
            "Freeze forecasts at several origin times covering both calm and vigorous motion.",
            "Generate an ensemble of perturbed forecasts sampled from the origin covariance.",
            "Measure RMSE(t) and the exact first crossing time of tolerance eps (e.g., 0.05 m).",
            "Plot H(eps) versus sigma_0 on a semilog-x axis to observe logarithmic scaling.",
        ),
        expected_behavior=(
            "Low-energy forecasts stay accurate for tens of seconds, while high-energy chaotic "
            "forecasts break down within a few seconds despite identical camera calibration."
        ),
        error_sources=(
            "Parameter bias (L, r, I, c1, c2) dominating over initial-state uncertainty",
            "Overconfident origin covariance underestimating ensemble spread",
            "Future data leakage if smoother outputs are accidentally used as forecast origins",
        ),
        limitations=(
            "Single-trajectory horizons vary strongly depending on local phase-space stretching.",
            "Comparing across experiments requires reporting both eps and energy level E.",
        ),
        recommended_params=PendulumParameters(
            m1=0.10, m2=0.10, L1=0.25, L2=0.25, g=GRAVITY_PRESETS["Earth"],
            c1=0.001, c2=0.001, model_type=ModelType.RIGID_BODY,
        ),
        recommended_state0=(2.2, 0.0, 1.8, 0.0),
        recommended_duration_s=12.0,
        recommended_fps=120,
        key_metrics=("horizon_s", "rmse_m", "mae_m", "ensemble_calibration_coverage"),
    ),
    "F": ExperimentSpec(
        id="F",
        code="EXP_F_LYAPUNOV",
        title="Maximum Lyapunov Exponent Estimation",
        subtitle="Benettin & variational QR (model) vs. Rosenstein (experimental)",
        category="chaos",
        objective=(
            "Estimate the maximal Lyapunov exponent lambda_1 (in s^-1) using variational QR "
            "and Benettin renormalization on the dynamical equations, and compare against "
            "Rosenstein delay-embedding reconstruction on observed time series with honest "
            "inconclusive-result reporting."
        ),
        required_materials=_STANDARD_PHYSICAL_MATERIALS,
        setup_instructions=(
            "Record at least 30–60 s of low-damping high-energy motion if attempting Rosenstein estimation.",
            "Ensure timestamp jitter is minimal and constant frame rate (CFR) is maintained.",
        ),
        theory_summary=(
            "The Lyapunov spectrum measures average exponential divergence/convergence rates "
            "along orthogonal tangent-space directions. A conservative Hamiltonian double pendulum "
            "satisfies symplectic pairing (sum lambda_i = 0: [+, 0, 0, -] when chaotic). "
            "Noisy, short, or rapidly decaying videos cannot reliably resolve lambda_1 and must "
            "report status='inconclusive'."
        ),
        equations=(
            "lambda_1 = lim_{t->inf} (1/t) * sum_k ln(||delta_k|| / ||delta_0||)",
            "Conservative spectrum symmetry: lambda_1 + lambda_2 + lambda_3 + lambda_4 = 0",
        ),
        procedure_steps=(
            "Run variational QR integration in a high-energy conservative regime until lambda_1 converges.",
            "Verify Benettin two-trajectory renormalization agrees within confidence interval.",
            "Verify a small-angle regular regime yields lambda_1 ≈ 0 (non-chaotic).",
            "Run Rosenstein delay embedding on synthetic/real time series and inspect scaling-region linearity.",
        ),
        expected_behavior=(
            "High-energy conservative motion converges to a positive lambda_1 (~1–3 s^-1 for L=0.25 m); "
            "small-angle motion approaches 0; damped or noisy physical clips correctly flag 'inconclusive'."
        ),
        error_sources=(
            "Energy dissipation causing apparent trajectories to collapse toward the fixed point",
            "Tracking dropouts or interpolation artifacts contaminating nearest-neighbor pairs",
            "Insufficient trajectory length (too few characteristic times)",
            "Inappropriate embedding dimension m or delay tau in Rosenstein analysis",
        ),
        limitations=(
            "Lyapunov exponents are strictly asymptotic quantities; finite-time estimates carry variance.",
            "Experimental Rosenstein estimates on real damped hardware are typically lower bounds or inconclusive.",
        ),
        recommended_params=PendulumParameters(
            m1=0.10, m2=0.10, L1=0.25, L2=0.25, g=GRAVITY_PRESETS["Earth"],
            c1=0.0, c2=0.0, model_type=ModelType.POINT_MASS,
        ),
        recommended_state0=(2.5, 0.0, 2.5, 0.0),
        recommended_duration_s=60.0,
        recommended_fps=120,
        key_metrics=("lyapunov_lambda1_inv_s", "spectrum_sum", "ci_width_inv_s", "status"),
    ),
    "G": ExperimentSpec(
        id="G",
        code="EXP_G_PHASE_SPACE_POINCARE",
        title="Phase-Space Portraits & Poincaré Sections",
        subtitle="Visualizing KAM tori, resonance islands, and chaotic seas",
        category="nonlinear_dynamics",
        objective=(
            "Construct 2D phase portraits (theta_i, omega_i) and Poincaré surface-of-section "
            "slices (e.g., theta1 = 0 with omega1 > 0) across increasing energy levels to "
            "observe the transition from orderly quasi-periodic motion to widespread chaos."
        ),
        required_materials=("ChaosCam desktop simulation engine (optional physical long run)",),
        setup_instructions=(
            "Run conservative integrations for long durations (60–300 s) with DOP853 or implicit midpoint.",
            "Collect section crossings by linear/cubic interpolation of exact zero crossings.",
        ),
        theory_summary=(
            "A conservative double pendulum inhabits a 3D energy hypersurface inside 4D phase space. "
            "Slicing this surface with a transversal plane (theta1 = 0, omega1 > 0) reduces "
            "quasi-periodic tori to closed 1D curves and chaotic trajectories to area-filling point clouds."
        ),
        equations=(
            "Sigma = { (theta2, omega2) : theta1 = 0 mod 2pi, omega1 > 0, E = E_0 }",
        ),
        procedure_steps=(
            "Compute Poincaré sections at low energy (quasi-periodic regime).",
            "Increase initial energy gradually through the transition regime.",
            "Launch multiple initial conditions on the same energy surface E_0.",
            "Compare structured closed rings (invariant tori) against scattered chaotic seas.",
        ),
        expected_behavior=(
            "Low energy forms clean closed ovals; intermediate energy exhibits mixed islands "
            "surrounded by scattered dust; high energy fills broad regions of the (theta2, omega2) plane."
        ),
        error_sources=(
            "Damping destroying Hamiltonian area preservation on long runs",
            "Coarse time sampling missing or inaccurately interpolating section crossings",
            "Energy drift causing the trajectory to wander off the target surface E_0",
        ),
        limitations=(
            "Physical pendulums rarely stay near constant energy long enough to populate dense Poincaré maps.",
        ),
        recommended_params=PendulumParameters(
            m1=0.10, m2=0.10, L1=0.25, L2=0.25, g=GRAVITY_PRESETS["Earth"],
            c1=0.0, c2=0.0, model_type=ModelType.POINT_MASS,
        ),
        recommended_state0=(1.8, 0.0, 1.2, 0.0),
        recommended_duration_s=120.0,
        recommended_fps=120,
        key_metrics=("num_crossings", "energy_drift_j", "phase_area_spread"),
        supports_simulation_only=True,
        supports_physical_video=True,
    ),
    "H": ExperimentSpec(
        id="H",
        code="EXP_H_PARAMETER_ID",
        title="System Identification & Parameter Calibration",
        subtitle="Inferring damping, inertia, and center of mass from real video",
        category="estimation",
        objective=(
            "Estimate uncertain physical parameters (c1, c2, optional Coulomb friction, r_i, I_i, "
            "or effective g) from a training segment and validate honestly on a held-out future segment."
        ),
        required_materials=_STANDARD_PHYSICAL_MATERIALS,
        setup_instructions=(
            "Calibrate pixel scale carefully before attempting parameter identification.",
            "Record at least one low-energy decay clip (for damping & inertia) and one medium-energy clip.",
        ),
        theory_summary=(
            "Nonlinear least-squares or shooting optimization fits simulated trajectories to "
            "observed angles. Holding out a validation segment detects overfitting and tests "
            "whether identified parameters generalize beyond the fitted window."
        ),
        equations=(
            "theta_hat = argmin_p sum_k || wrap(theta_obs(t_k) - theta_sim(t_k; p)) ||^2",
        ),
        procedure_steps=(
            "Split tracked video into a calibration segment (first 50–60%) and a held-out validation segment.",
            "Fix directly measured lengths L1, L2 and masses m1, m2 first; fit c1, c2.",
            "Inspect parameter uncertainty / correlation matrix for identifiability.",
            "Refit with rigid-body model enabled and compare held-out validation RMSE.",
        ),
        expected_behavior=(
            "Damping coefficients c1, c2 converge consistently across multiple runs, and held-out "
            "RMSE drops sharply compared with uncalibrated default parameters."
        ),
        error_sources=(
            "Non-identifiability: mass scaling (m1, m2) together leaves conservative dynamics unchanged",
            "Overfitting local minima inside chaotic high-energy windows",
            "Unmodeled out-of-plane swing absorbed as fake viscous damping",
        ),
        limitations=(
            "Absolute mass cannot be identified purely from kinematics without force/torque measurement.",
        ),
        recommended_params=PendulumParameters(
            m1=0.10, m2=0.10, L1=0.25, L2=0.25, g=GRAVITY_PRESETS["Earth"],
            c1=0.002, c2=0.001, model_type=ModelType.RIGID_BODY,
        ),
        recommended_state0=(0.9, 0.0, 0.4, 0.0),
        recommended_duration_s=20.0,
        recommended_fps=120,
        key_metrics=("fit_rmse_rad", "val_rmse_rad", "c1_fit", "c2_fit"),
    ),
    "I": ExperimentSpec(
        id="I",
        code="EXP_I_GRAVITY_SANDBOX",
        title="Gravity Sandbox & Dimensionless Scaling Laws",
        subtitle="Comparing Earth, Moon, Mars, and Jupiter via tau = sqrt(L/g)",
        category="scaling",
        objective=(
            "Explore how gravitational acceleration g rescales time without altering "
            "dimensionless trajectory geometry in conservative double pendulums."
        ),
        required_materials=("ChaosCam desktop simulation engine (simulation-only gravity sweep)",),
        setup_instructions=(
            "Select identical geometry (L1, L2, m1, m2) and initial angles with zero initial velocities.",
            "Sweep g across GRAVITY_PRESETS: Moon (1.62), Mars (3.72076), Earth (9.80665), Jupiter (24.79) m/s^2.",
        ),
        theory_summary=(
            "Under zero damping and zero initial angular velocity, nondimensionalizing time by "
            "tau = sqrt(L1 / g) removes g completely from the equations of motion. Therefore, "
            "the tip traces the exact same spatial curve on the Moon as on Jupiter — only "
            "sqrt(24.79 / 1.62) ≈ 3.91 times slower."
        ),
        equations=(
            "t_star = t / sqrt(L1 / g)",
            "T_planet / T_Earth = sqrt(g_Earth / g_planet)",
            "lambda_planet / lambda_Earth = sqrt(g_planet / g_Earth)",
        ),
        procedure_steps=(
            "Simulate identical initial angles (omega1 = omega2 = 0) across Moon, Mars, Earth, and Jupiter.",
            "Overlay spatial trajectories (x2, y2) to confirm geometric invariance.",
            "Plot theta1 against dimensionless time t* = t * sqrt(g / L1) and verify curve collapse.",
            "Enable viscous damping c1, c2 to observe how dissipation breaks pure gravity scaling.",
        ),
        expected_behavior=(
            "Conservative trajectories collapse identically when plotted against t*, while "
            "Lyapunov exponents scale cleanly as sqrt(g)."
        ),
        error_sources=(
            "Leaving non-zero initial angular velocity omega0 unscaled across gravity presets",
            "Comparing damped trajectories without rescaling damping coefficients appropriately",
        ),
        limitations=(
            "Simulated gravity scaling cannot be physically tested in a tabletop Earth laboratory.",
        ),
        recommended_params=PendulumParameters(
            m1=0.10, m2=0.10, L1=0.25, L2=0.25, g=GRAVITY_PRESETS["Moon"],
            c1=0.0, c2=0.0, model_type=ModelType.POINT_MASS,
        ),
        recommended_state0=(2.0, 0.0, 1.5, 0.0),
        recommended_duration_s=20.0,
        recommended_fps=60,
        key_metrics=("characteristic_time_s", "collapse_rmse_rad", "lyapunov_scale_ratio"),
        supports_simulation_only=True,
        supports_physical_video=False,
    ),
    "J": ExperimentSpec(
        id="J",
        code="EXP_J_ARROW_OF_TIME",
        title="The Arrow of Time (Time-Reversal & Irreversibility)",
        subtitle="Forward integration, velocity inversion, and return-error diagnostics",
        category="irreversibility",
        objective=(
            "Test time-reversal symmetry of the double pendulum equations by integrating forward "
            "for duration T, instantaneously negating angular velocities (omega -> -omega), and "
            "integrating forward again for duration T. Contrast conservative exact return against "
            "damped dissipation and microscopic perturbation."
        ),
        required_materials=("ChaosCam desktop simulation engine (physical analogy via damped video)",),
        setup_instructions=(
            "Use a high-accuracy solver (DOP853, rtol <= 1e-9, atol <= 1e-11) or symplectic implicit midpoint.",
            "Select a vigorous initial state so chaotic stretching amplifies any perturbation.",
        ),
        theory_summary=(
            "Hamiltonian mechanics without friction is strictly time-reversible under the involution "
            "(theta, omega) -> (theta, -omega). In theory, reversing velocities returns the pendulum "
            "to its exact starting configuration (after re-flipping velocities back). In reality, "
            "two arrows of time break symmetry: (1) thermodynamic irreversibility via damping/friction, "
            "and (2) practical irreversibility via exponential amplification of microscopic perturbations "
            "or floating-point rounding."
        ),
        equations=(
            "R(theta1, omega1, theta2, omega2) = (theta1, -omega1, theta2, -omega2)",
            "Conservative ideal: R(Phi_T(R(Phi_T(x0)))) = x0",
            "Perturbed chaotic error: ||x_ret - x0|| ≈ ||delta|| * exp(lambda_1 * T)",
        ),
        procedure_steps=(
            "Case 1 (Conservative): Integrate forward T seconds, negate velocities, integrate forward T seconds; verify return error ≈ solver tolerance.",
            "Case 2 (Damped): Add viscous damping c1, c2 > 0; repeat reversal and inspect both position error and energy loss.",
            "Case 3 (Perturbed): Keep c1 = c2 = 0, add a tiny perturbation delta_theta (e.g., 1e-4 rad) at the turnaround instant; watch exponential failure to return.",
            "Re-flip final velocities and compare the full 4D state error and tip position error across all three cases.",
        ),
        expected_behavior=(
            "Conservative unperturbed return lands squarely back on x0 (sub-millimeter / micro-radian error). "
            "Damped return undershoots because friction continues removing energy on the return leg. "
            "Perturbed chaotic return diverges dramatically despite exact energy conservation."
        ),
        error_sources=(
            "Using low-accuracy integration (e.g., Euler or coarse RK4), which destroys reversibility even without damping",
            "Forgetting to re-flip velocities before computing the 4D state return error",
            "Ignoring angle wrap-around modulo 2*pi when comparing theta1, theta2",
        ),
        limitations=(
            "True velocity reversal cannot be performed instantaneously on a physical pendulum without external impulse.",
        ),
        recommended_params=PendulumParameters(
            m1=0.10, m2=0.10, L1=0.25, L2=0.25, g=GRAVITY_PRESETS["Earth"],
            c1=0.0, c2=0.0, model_type=ModelType.POINT_MASS,
        ),
        recommended_state0=(2.1, 0.0, 1.6, 0.0),
        recommended_duration_s=4.0,
        recommended_fps=120,
        key_metrics=(
            "position_return_error_m",
            "angle_return_error_rad",
            "velocity_return_error_rads",
            "full_state_return_error",
            "energy_drift_j",
        ),
        supports_simulation_only=True,
        supports_physical_video=False,
    ),
}


def get_experiment(exp_id: str) -> ExperimentSpec:
    """Retrieve a guided experiment specification by letter ID (``'A'``–``'J'``)."""
    key = exp_id.strip().upper()
    if key not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment ID '{exp_id}'. Valid IDs: {', '.join(sorted(EXPERIMENTS))}")
    return EXPERIMENTS[key]


def list_experiments() -> list[ExperimentSpec]:
    """Return all guided experiments ordered A through J."""
    return [EXPERIMENTS[k] for k in sorted(EXPERIMENTS)]
