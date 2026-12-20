"""Closed-loop Bayesian optimisation of electrolyte recipes for ionic conductivity."""

from .data import Measurements, append_suggestions, load_measurements
from .optimizer import BayesianOptimizer
from .space import Continuous, DesignSpace, MixtureComponent
from .virtual_lab import VirtualLab

__version__ = "0.1.0"
__all__ = [
    "BayesianOptimizer", "Continuous", "DesignSpace", "Measurements",
    "MixtureComponent", "VirtualLab", "append_suggestions", "load_measurements",
]
