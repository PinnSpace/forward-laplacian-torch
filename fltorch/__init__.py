"""Forward-mode Laplacians and damped Gauss-Newton optimisation for PyTorch.

Run ``python -m fltorch.guide`` for the decision table and
``python -m fltorch.guide tuning`` for detailed tuning recommendations.
"""

from .cuda import capture_laplacian
from .features import (
    AffineModel,
    BoundaryLayerFeatures,
    BoxEnvelope,
    FourierFeatures,
    FourierTimeEmbedding,
    ModifiedMLP,
    PairFeatures,
    RWFLinear,
    Sin,
    mlp,
)
from .laplacian import Derivatives, Jet, as_complex, forward_laplacian, forward_operator
from .optim import (
    DampedSystem,
    LevenbergMarquardt,
    StepInfo,
    WindowResult,
    balance_blocks,
    fit_sequential,
)

__version__ = "0.4.1"

__all__ = [
    "AffineModel",
    "BoundaryLayerFeatures",
    "BoxEnvelope",
    "DampedSystem",
    "Derivatives",
    "FourierFeatures",
    "FourierTimeEmbedding",
    "Jet",
    "LevenbergMarquardt",
    "ModifiedMLP",
    "PairFeatures",
    "RWFLinear",
    "Sin",
    "StepInfo",
    "WindowResult",
    "as_complex",
    "balance_blocks",
    "capture_laplacian",
    "fit_sequential",
    "forward_laplacian",
    "forward_operator",
    "mlp",
]
