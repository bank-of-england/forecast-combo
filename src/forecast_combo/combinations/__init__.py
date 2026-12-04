"""Methods for estimating forecast combination weights."""

from .static_combinations import (
    average,
    constrained_least_squares,
    huber_weights,
    least_squares,
    mae_weights,
    mse_weights,
    rmse_weights,
)
from .trimming import trim_by_mse

__all__ = [
    "trim_by_mse",
    "average",
    "least_squares",
    "constrained_least_squares",
    "rmse_weights",
    "mse_weights",
    "mae_weights",
    "huber_weights",
]
