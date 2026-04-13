"""
uncertainty_toolkit
===================
Plug-and-play uncertainty estimation and adaptive inference for PyTorch classifiers.
"""

from .aleatoric import AleatoricEstimator, AleatoricResult
from .base import UncertaintyEstimator
from .epistemic import EpistemicEstimator, EpistemicResult
from .router import RouterModel, RoutingResult, UncertaintyRouter, routing_performance_table
from .selective import SelectivePredictionResult, SelectivePredictor

__all__ = [
    "AleatoricEstimator",
    "AleatoricResult",
    "EpistemicEstimator",
    "EpistemicResult",
    "RouterModel",
    "RoutingResult",
    "SelectivePredictionResult",
    "SelectivePredictor",
    "UncertaintyEstimator",
    "UncertaintyRouter",
    "routing_performance_table",
]

__version__ = "0.1.0"
