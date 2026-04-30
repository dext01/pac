"""Naive baselines for comparison with LSTM."""
import numpy as np


def seasonal_naive(history: np.ndarray, horizon: int, season: int = 52) -> np.ndarray:
    """Predict y_t = y_{t-season}. Falls back to last `horizon` values if too short."""
    if len(history) >= season:
        base = history[-season:]
        # repeat tile and trim
        reps = (horizon + season - 1) // season
        out = np.tile(base, reps)[:horizon]
    else:
        out = np.tile(history[-min(len(history), horizon):], horizon)[:horizon]
    return out.astype(float)


def moving_average(history: np.ndarray, horizon: int, window: int = 4) -> np.ndarray:
    """Predict each future point as moving avg of last `window` history values."""
    if len(history) == 0:
        return np.zeros(horizon)
    avg = float(history[-window:].mean())
    return np.full(horizon, avg)


def trend_extrapolation(history: np.ndarray, horizon: int, lookback: int = 26) -> np.ndarray:
    """Linear regression extrapolation over last `lookback` points."""
    if len(history) < 2:
        return np.full(horizon, float(history.mean()) if len(history) else 0)
    h = history[-lookback:] if len(history) >= lookback else history
    x = np.arange(len(h))
    a, b = np.polyfit(x, h, 1)
    fx = np.arange(len(h), len(h) + horizon)
    return np.clip(a * fx + b, 0, None)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mask = y_true > 50
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.sum() else float("nan")
    # SMAPE — symmetric, robust to zeros
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape = float(np.mean(np.abs(y_true - y_pred) / np.where(denom == 0, 1, denom)) * 100)
    # R²
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2),
            "MAPE_%": round(mape, 2), "SMAPE_%": round(smape, 2),
            "R2": round(r2, 4)}
