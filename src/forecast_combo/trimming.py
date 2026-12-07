"""Configuration for trimming the worst models from a combination stage."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrimSpec:
    """Define how many of the best models a trimmed stage keeps.

    A stage with ``M`` models keeps
    ``min(M, max(min_models_keep, ceil(keep_pct * M)))`` of them, ranked by MSE.

    Attributes
    ----------
    min_models_keep : int
        Minimum number of models to keep. Must be an integer of at least 1.
    keep_pct : float
        Share of models to keep, in ``(0, 1]``.

    Examples
    --------
    >>> TrimSpec().n_keep(5)
    3
    >>> TrimSpec(min_models_keep=2, keep_pct=0.25).n_keep(5)
    2
    """

    min_models_keep: int = 1
    keep_pct: float = 0.5

    def __post_init__(self) -> None:
        """Check both fields when the object is created."""
        if isinstance(self.min_models_keep, bool) or not isinstance(self.min_models_keep, (int, np.integer)):
            raise TypeError(f"min_models_keep must be an integer, got {type(self.min_models_keep).__name__}")
        if self.min_models_keep < 1:
            raise ValueError(f"min_models_keep must be at least 1, got {self.min_models_keep}")
        if isinstance(self.keep_pct, bool) or not isinstance(self.keep_pct, (int, float, np.number)):
            raise TypeError(f"keep_pct must be a number, got {type(self.keep_pct).__name__}")
        if not 0 < self.keep_pct <= 1:
            raise ValueError(f"keep_pct must be in the interval (0, 1], got {self.keep_pct}")

    def n_keep(self, n_models: int) -> int:
        """Return how many of ``n_models`` models to keep."""
        return min(n_models, max(int(self.min_models_keep), math.ceil(self.keep_pct * n_models)))
