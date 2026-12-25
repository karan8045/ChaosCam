"""Domain-specific exception hierarchy for ChaosCam."""


class ChaosCamError(Exception):
    """Base exception for all ChaosCam errors."""


class CaptureError(ChaosCamError):
    """Camera or video acquisition error."""


class TrackingError(ChaosCamError):
    """Marker detection or tracking failure."""


class CalibrationError(ChaosCamError):
    """Invalid spatial or camera calibration."""


class NumericalInstabilityError(ChaosCamError):
    """Solver divergence, ill-conditioned mass matrix, or nonfinite state."""


class ForecastIntegrityError(ChaosCamError):
    """Attempted mutation or future-information leakage in a forecast."""


class StorageError(ChaosCamError):
    """Experiment persistence or export failure."""
