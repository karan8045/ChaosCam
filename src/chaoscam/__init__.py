"""ChaosCam: Predict When Motion Becomes Unpredictable.

An experimental computational physics desktop platform for observing a physical
double pendulum, reconstructing its dynamical state, synchronizing Lagrangian
simulations, forecasting future motion, and investigating deterministic chaos.
"""

__version__ = "1.0.0"
__app_name__ = "ChaosCam"
__tagline__ = "How far into the future can physics see?"

from chaoscam import contracts, core

__all__ = ["__version__", "__app_name__", "__tagline__", "contracts", "core"]
