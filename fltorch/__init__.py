"""Forward-mode Laplacians and damped Gauss-Newton optimisation for PyTorch."""

from .features import (
    BoundaryLayerFeatures,
    BoxEnvelope,
    FourierFeatures,
    FourierTimeEmbedding,
    Sin,
    mlp,
)
from .laplacian import Derivatives, Jet, as_complex, forward_laplacian, forward_operator
from .optim import DampedSystem, LevenbergMarquardt, StepInfo, WindowResult, fit_sequential

__version__ = "0.1.0"

__all__ = [
    "BoundaryLayerFeatures",
    "BoxEnvelope",
    "DampedSystem",
    "Derivatives",
    "FourierFeatures",
    "FourierTimeEmbedding",
    "Jet",
    "LevenbergMarquardt",
    "Sin",
    "StepInfo",
    "WindowResult",
    "as_complex",
    "fit_sequential",
    "forward_laplacian",
    "forward_operator",
    "mlp",
]
