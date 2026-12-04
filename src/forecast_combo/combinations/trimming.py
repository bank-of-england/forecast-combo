"""Trim the worst performing models from a combination stage."""

import numpy as np

from .._validation import apply_window, validate_discount_param, validate_forecast_matrix, validate_nonempty_sample
from ..trimming import TrimSpec


def trim_by_mse(
    X: np.ndarray,
    y: np.ndarray,
    trim_spec: TrimSpec,
    window_size: int | None = None,
    discount_param: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rank models by discounted MSE and select the best ones.

    Parameters
    ----------
    X : np.ndarray
        Forecast matrix with one column per model.
    y : np.ndarray
        Target values.
    trim_spec : TrimSpec
        Rule that sets how many models to keep.
    window_size : int | None
        Number of trailing observations used for ranking.
    discount_param : float
        Exponential discount factor in ``(0, 1]``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Boolean ``kept`` mask, ``mse`` per model, and 1-based ``rank`` per model
        (1 is best). Ties are broken by column order.
    """
    validate_forecast_matrix(X, y)
    validate_nonempty_sample(y)
    validate_discount_param(discount_param)
    X, y = apply_window(X, y, window_size)

    discount = discount_param ** np.arange(len(y) - 1, -1, -1)
    mse = np.mean(discount[:, None] * (y[:, None] - X) ** 2, axis=0)

    order = np.argsort(mse, kind="stable")
    rank = np.empty(len(mse), dtype=int)
    rank[order] = np.arange(1, len(mse) + 1)
    kept = rank <= trim_spec.n_keep(X.shape[1])
    return kept, mse, rank
