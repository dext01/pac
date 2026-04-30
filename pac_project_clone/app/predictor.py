"""
Demand forecast predictor.
- Models are cached in memory after first load.
- Confidence intervals via MC Dropout (30 forward passes).
- Iterative forecasting for horizons > model's forecast_horizon.
"""
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import pandas as pd
import torch
import joblib

from model.lstm_model import DemandLSTM
from model.train import build_features

MODEL_DIR = PROJECT_ROOT / "model" / "saved"
DATA_DIR = PROJECT_ROOT / "data"

# In-memory model cache: {category: (model, scaler, cfg)}
_cache: dict = {}


def _load_model(category: str):
    if category in _cache:
        return _cache[category]

    cfg_path = MODEL_DIR / f"{category}_config.json"
    weights_path = MODEL_DIR / f"{category}_best.pt"
    scaler_path = MODEL_DIR / f"{category}_scaler.joblib"

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model not trained for '{category}'. Run: python model/train.py"
        )

    with open(cfg_path) as f:
        cfg = json.load(f)

    model = DemandLSTM(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        forecast_horizon=cfg["forecast_horizon"],
    )
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()

    scaler = joblib.load(scaler_path)
    _cache[category] = (model, scaler, cfg)
    return model, scaler, cfg


def _enable_dropout(model):
    """Keep dropout active at inference for MC Dropout."""
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()


def _mc_predict(model, x: torch.Tensor, n_iter: int = 30) -> tuple:
    """Returns (mean, std) arrays of shape (horizon,)."""
    model.eval()
    _enable_dropout(model)
    with torch.no_grad():
        preds = torch.stack([model(x) for _ in range(n_iter)])  # (n_iter, 1, horizon)
    model.eval()
    mean = preds.mean(0).squeeze(0).numpy()
    std = preds.std(0).squeeze(0).numpy()
    return mean, std


def forecast(category: str, horizon: int = 12, mc_iter: int = 30) -> dict:
    """
    Generate demand forecast with confidence intervals.

    Returns:
      category, horizon, granularity,
      dates: ISO strings,
      predicted: mean forecast (clipped ≥ 0),
      lower_80 / upper_80: 80% confidence interval,
      history_dates / history_sales: last 24 weeks,
      metrics: MAE / RMSE / MAPE from training eval
    """
    model, scaler, cfg = _load_model(category)
    seq_len = cfg["seq_len"]
    model_horizon = cfg["forecast_horizon"]

    df = pd.read_csv(DATA_DIR / "weekly_sales.csv", parse_dates=["date"])
    df = df[df["category"] == category].sort_values("date").reset_index(drop=True)

    features_all, _, _ = build_features(df, scaler=scaler, fit_scaler=False)

    last_date = df["date"].max()
    trend_offset = 1.0  # future trend starts after training ends

    # Iterative forecast: chain model calls if horizon > model_horizon
    all_mean, all_std = [], []
    buf = list(features_all[-seq_len:])  # seed window

    future_idx = 0
    steps_done = 0

    while steps_done < horizon:
        chunk = min(model_horizon, horizon - steps_done)
        x = torch.tensor(np.array(buf[-seq_len:]), dtype=torch.float32).unsqueeze(0)

        mean_s, std_s = _mc_predict(model, x, n_iter=mc_iter)
        mean_s, std_s = mean_s[:chunk], std_s[:chunk]

        # Build future dates for this chunk to get time features
        future_dates = pd.date_range(
            last_date + pd.Timedelta(weeks=1 + future_idx),
            periods=chunk, freq="W-MON"
        )
        time_feats = time_features_for_dates(
            future_dates, trend_offset=trend_offset + future_idx / 52, trend_len=52
        )

        # Extend buffer with mean prediction + time features
        for i in range(chunk):
            feat_row = np.concatenate([[mean_s[i]], time_feats[i]])
            buf.append(feat_row)

        all_mean.extend(mean_s.tolist())
        all_std.extend(std_s.tolist())
        steps_done += chunk
        future_idx += chunk

    all_mean = np.array(all_mean)
    all_std = np.array(all_std)

    # Inverse transform
    predicted = scaler.inverse_transform(all_mean.reshape(-1, 1)).flatten().clip(0)
    # Scale std back (MinMaxScaler: std_inv = std * (max - min))
    scale_range = float(scaler.data_max_[0] - scaler.data_min_[0])
    std_inv = all_std * scale_range
    z80 = 1.282
    lower = np.clip(predicted - z80 * std_inv, 0, None)
    upper = predicted + z80 * std_inv

    future_all_dates = pd.date_range(
        last_date + pd.Timedelta(weeks=1), periods=horizon, freq="W-MON"
    )

    hist_df = df.tail(24)

    metrics_path = MODEL_DIR / f"{category}_metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    return {
        "category": category,
        "horizon": horizon,
        "granularity": "weekly",
        "dates": [d.strftime("%Y-%m-%d") for d in future_all_dates],
        "predicted": [round(float(v), 2) for v in predicted],
        "lower_80": [round(float(v), 2) for v in lower],
        "upper_80": [round(float(v), 2) for v in upper],
        "history_dates": hist_df["date"].dt.strftime("%Y-%m-%d").tolist(),
        "history_sales": hist_df["sales"].round(2).tolist(),
        "metrics": metrics,
    }


def test_evaluation(category: str) -> dict:
    """Load saved test-set evaluation results (actual vs predicted)."""
    path = MODEL_DIR / f"{category}_test_eval.json"
    if not path.exists():
        raise FileNotFoundError(f"Test evaluation not found for '{category}'")
    return json.loads(path.read_text())


def available_categories() -> list:
    meta_path = MODEL_DIR / "meta.json"
    if not meta_path.exists():
        return []
    return list(json.loads(meta_path.read_text()).keys())


def all_metrics() -> dict:
    path = MODEL_DIR / "all_metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def training_history(category: str) -> dict:
    path = MODEL_DIR / f"{category}_history.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())
