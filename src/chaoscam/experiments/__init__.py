"""Guided experimental protocols, Arrow-of-Time reversal, and experiment management."""

from chaoscam.experiments.experiment_manager import ExperimentManager, ExperimentRun
from chaoscam.experiments.guided_experiments import (
    EXPERIMENTS,
    ExperimentSpec,
    get_experiment,
    list_experiments,
)
from chaoscam.experiments.reverse_time import (
    ReverseTimeCaseResult,
    ReverseTimeComparison,
    compare_arrow_of_time,
    run_reverse_time_experiment,
)

__all__ = [
    "EXPERIMENTS",
    "ExperimentManager",
    "ExperimentRun",
    "ExperimentSpec",
    "ReverseTimeCaseResult",
    "ReverseTimeComparison",
    "compare_arrow_of_time",
    "get_experiment",
    "list_experiments",
    "run_reverse_time_experiment",
]
