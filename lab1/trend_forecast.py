"""Least-squares trend fitting and extrapolation for time series."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrendResult:
    coefficients: np.ndarray
    trend: np.ndarray
    forecast: np.ndarray
    r2: float
    median: float
    variance: float
    std: float


def _design_matrix(n: int) -> np.ndarray:
    F = np.ones((n, 3))
    for i in range(n):
        F[i, 1] = float(i)
        F[i, 2] = float(i * i)
    return F


def lsm_fit(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    Yin = np.asarray(y, dtype=float).reshape(n, 1)
    F = _design_matrix(n)
    C = np.linalg.inv(F.T.dot(F)).dot(F.T).dot(Yin)
    return C, F.dot(C)


def lsm_forecast(y: np.ndarray, steps_ahead: int) -> tuple[np.ndarray, np.ndarray]:
    C, _ = lsm_fit(y)
    total = len(y) + steps_ahead
    extended = np.zeros((total, 1))
    for i in range(total):
        extended[i, 0] = C[0, 0] + C[1, 0] * i + C[2, 0] * i * i
    return C, extended


def r2_score(observed: np.ndarray, predicted: np.ndarray) -> float:
    obs = np.asarray(observed, dtype=float).flatten()
    pred = np.asarray(predicted, dtype=float).flatten()
    ss_res = np.sum((obs - pred) ** 2)
    ss_tot = np.sum((obs - obs.mean()) ** 2)
    return float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot


def stat_characteristics(y: np.ndarray, label: str) -> dict[str, float]:
    _, trend = lsm_fit(y)
    residuals = np.asarray(y, dtype=float).flatten() - trend.flatten()
    median = float(np.median(residuals))
    variance = float(np.var(residuals))
    std = float(np.sqrt(variance))
    print(f"  [stats]  {label}: n={len(y)} median={median:.3f} var={variance:.3f} std={std:.3f}")
    return {"median": median, "variance": variance, "std": std}


def analyze_series(y: list[int] | np.ndarray, steps_ahead: int,
                    label: str = "series") -> TrendResult:
    y_arr = np.asarray(y, dtype=float)
    C, trend = lsm_fit(y_arr)
    _, forecast = lsm_forecast(y_arr, steps_ahead)
    r2 = r2_score(y_arr, trend)
    stats = stat_characteristics(y_arr, label)
    print(f"  [trend]  {label}: y(t) = {C[0,0]:.3f} + {C[1,0]:.3f}*t + {C[2,0]:.3f}*t^2  R^2={r2:.3f}")
    return TrendResult(
        coefficients=C.flatten(),
        trend=trend.flatten(),
        forecast=forecast.flatten(),
        r2=r2,
        median=stats["median"],
        variance=stats["variance"],
        std=stats["std"],
    )
