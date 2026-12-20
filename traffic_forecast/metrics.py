"""Compute errors in mph over observed targets and every forecast horizon."""

import numpy as np


class ForecastErrors:
    def __init__(self, horizon_steps: int) -> None:
        self.count = np.zeros(horizon_steps, dtype=np.int64)
        self.absolute = np.zeros(horizon_steps, dtype=np.float64)
        self.squared = np.zeros(horizon_steps, dtype=np.float64)

    def update(
        self, predictions: np.ndarray, targets: np.ndarray, mask: np.ndarray
    ) -> None:
        errors = np.where(mask, predictions - targets, 0)
        self.count += mask.sum(axis=(0, 2))
        self.absolute += np.abs(errors).sum(axis=(0, 2), dtype=np.float64)
        self.squared += np.square(errors).sum(axis=(0, 2), dtype=np.float64)

    def summarize(self, interval_minutes: int) -> dict[str, float]:
        total = int(self.count.sum())
        if not total:
            raise ValueError("No observed targets are available for evaluation.")
        results = {
            "mae_mph": float(self.absolute.sum() / total),
            "rmse_mph": float(np.sqrt(self.squared.sum() / total)),
        }
        for index, count in enumerate(self.count):
            if count:
                minutes = (index + 1) * interval_minutes
                results[f"mae_{minutes}min_mph"] = float(self.absolute[index] / count)
        return results


def persistence(history: np.ndarray, median: np.ndarray, steps: int) -> np.ndarray:
    """Repeat each sensor's last observed speed or its training-set median."""
    available = np.isfinite(history) & (history > 0)
    reverse_index = available[:, ::-1, :].argmax(axis=1)
    latest = np.take_along_axis(
        history, (history.shape[1] - reverse_index - 1)[:, None, :], axis=1
    )[:, 0, :]
    prediction = np.where(available.any(axis=1), latest, median)
    return np.broadcast_to(prediction[:, None, :], (len(history), steps, len(median)))
