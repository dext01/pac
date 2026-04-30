"""
Train BiLSTM+Attention model for demand forecasting.

Key design choices:
- log1p target transform → stabilizes variance, handles right-skewed sales
- StandardScaler on log-target → zero mean / unit variance
- MSE loss on log space → uniform sensitivity across magnitudes
- AdamW + warmup + cosine LR schedule
- Best checkpoint by validation MAE on inverse-transformed values
- Saves: weights, scaler, config, history, val/test metrics, baseline comparison
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import joblib

from model.lstm_model import DemandLSTM
from model.baselines import seasonal_naive, moving_average, trend_extrapolation, metrics

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH = Path(__file__).parent.parent / "data" / "weekly_sales.csv"
MODEL_DIR = Path(__file__).parent / "saved"
MODEL_DIR.mkdir(exist_ok=True)

SEQ_LEN = 26          # 6 months look-back (captures half-year cycles)
FORECAST_HORIZON = 12 # 3 months direct forecast
BATCH_SIZE = 8
EPOCHS = 300
LR = 1e-3
WARMUP_EPOCHS = 10
HIDDEN = 96
NUM_LAYERS = 2
DROPOUT = 0.25
VAL_SPLIT = 0.20
TEST_SPLIT = 0.20
N_FEATURES = 7        # log_sales + 4 time encodings + trend + dollar_volume_lag
PATIENCE = 40
SEEDS = [42, 7, 2024]   # train an ensemble


# ── Feature engineering ───────────────────────────────────────────────────────
def build_features(df_cat: pd.DataFrame, scaler=None, fit: bool = True):
    """Returns (features (T,N), scaler, scaled_log_sales (T,))."""
    sales = df_cat["sales"].values.astype(float)
    log_sales = np.log1p(sales)

    if fit:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(log_sales.reshape(-1, 1)).flatten()
    else:
        scaled = scaler.transform(log_sales.reshape(-1, 1)).flatten()

    n = len(df_cat)
    weeks = df_cat["date"].dt.isocalendar().week.values.astype(float)
    months = df_cat["date"].dt.month.values.astype(float)
    trend = np.linspace(-1, 1, n)

    sin_week = np.sin(2 * np.pi * weeks / 52)
    cos_week = np.cos(2 * np.pi * weeks / 52)
    sin_month = np.sin(2 * np.pi * months / 12)
    cos_month = np.cos(2 * np.pi * months / 12)

    # 7th feature: 4-week rolling mean (in log space) — extra context
    rolling = pd.Series(scaled).rolling(4, min_periods=1).mean().values

    feats = np.column_stack([scaled, sin_week, cos_week,
                              sin_month, cos_month, trend, rolling])
    return feats, scaler, scaled


def time_feats_for_dates(dates, trend_offset, trend_step, recent_log_scaled):
    n = len(dates)
    weeks = dates.isocalendar().week.values.astype(float)
    months = dates.month.astype(float).values
    trend = trend_offset + np.arange(n) * trend_step

    sin_w = np.sin(2 * np.pi * weeks / 52)
    cos_w = np.cos(2 * np.pi * weeks / 52)
    sin_m = np.sin(2 * np.pi * months / 12)
    cos_m = np.cos(2 * np.pi * months / 12)

    # rolling baseline = mean of last 4 known values, decayed
    rolling = np.full(n, float(recent_log_scaled[-4:].mean()))

    return np.column_stack([sin_w, cos_w, sin_m, cos_m, trend, rolling])


# ── Dataset ───────────────────────────────────────────────────────────────────
class SalesDataset(Dataset):
    def __init__(self, features, targets, seq_len, horizon):
        X, y = [], []
        for i in range(len(features) - seq_len - horizon + 1):
            X.append(features[i: i + seq_len])
            y.append(targets[i + seq_len: i + seq_len + horizon])
        self.X = torch.tensor(np.array(X), dtype=torch.float32)
        self.y = torch.tensor(np.array(y), dtype=torch.float32)

    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


# ── LR Scheduler ──────────────────────────────────────────────────────────────
def warmup_cosine_lr(epoch, warmup, total, base_lr, min_lr=1e-6):
    if epoch < warmup:
        return base_lr * (epoch + 1) / warmup
    p = (epoch - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * p))


# ── Train one seed ────────────────────────────────────────────────────────────
def train_one(category, df_cat, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n = len(df_cat)
    test_n = int(n * TEST_SPLIT)
    df_trainval = df_cat.iloc[:n - test_n]
    df_test = df_cat.iloc[n - test_n:]

    feats_tv, scaler, sales_tv = build_features(df_trainval, fit=True)
    val_n = int(len(df_trainval) * VAL_SPLIT)
    train_n = len(df_trainval) - val_n

    f_tr, t_tr = feats_tv[:train_n], sales_tv[:train_n]
    f_va, t_va = feats_tv[train_n:], sales_tv[train_n:]

    train_ds = SalesDataset(f_tr, t_tr, SEQ_LEN, FORECAST_HORIZON)
    val_ds = SalesDataset(f_va, t_va, SEQ_LEN, FORECAST_HORIZON)
    if len(val_ds) == 0:
        val_ds = train_ds

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = DemandLSTM(input_size=N_FEATURES, hidden_size=HIDDEN,
                       num_layers=NUM_LAYERS, dropout=DROPOUT,
                       forecast_horizon=FORECAST_HORIZON, bidirectional=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    criterion = nn.MSELoss()

    history = {"train": [], "val_mae_inv": []}
    best_val_mae = float("inf")
    patience = 0
    weights_path = MODEL_DIR / f"{category}_seed{seed}.pt"

    for epoch in range(EPOCHS):
        # set LR
        lr = warmup_cosine_lr(epoch, WARMUP_EPOCHS, EPOCHS, LR)
        for g in optimizer.param_groups: g["lr"] = lr

        model.train()
        tl = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tl += loss.item() * len(xb)
        train_loss = tl / len(train_ds)

        # Validation: inverse-transform → real-dollar MAE
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                preds.append(model(xb).numpy())
                trues.append(yb.numpy())
        preds = np.vstack(preds).reshape(-1, 1)
        trues = np.vstack(trues).reshape(-1, 1)
        preds_d = np.expm1(scaler.inverse_transform(preds)).clip(0).flatten()
        trues_d = np.expm1(scaler.inverse_transform(trues)).flatten()
        val_mae = float(np.mean(np.abs(preds_d - trues_d)))

        history["train"].append(round(train_loss, 6))
        history["val_mae_inv"].append(round(val_mae, 2))

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), weights_path)
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                print(f"    early stop @ {epoch}")
                break

        if (epoch + 1) % 30 == 0:
            print(f"    ep {epoch+1:3d} | train {train_loss:.4f} | val MAE ${val_mae:.0f} (best ${best_val_mae:.0f})")

    # reload best
    model.load_state_dict(torch.load(weights_path, weights_only=True))
    return model, scaler, df_test, df_trainval, feats_tv, history, best_val_mae


# ── Forecast helper for test rolling eval ─────────────────────────────────────
def forecast_with_model(model, scaler, seed_features, future_dates, recent_log_scaled,
                          horizon, seq_len, model_horizon, df_test=None):
    """Run iterative forecast over `horizon` weeks using actual features for each step (teacher forcing on time features only)."""
    buf = list(seed_features)
    preds = []
    step = 0
    base_offset = recent_log_scaled[-1]
    last_log = recent_log_scaled[-1]

    while step < horizon:
        chunk = min(model_horizon, horizon - step)
        x = torch.tensor(np.array(buf[-seq_len:]), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            out_scaled = model(x).squeeze(0).numpy()[:chunk]

        # Build time features for this chunk
        chunk_dates = future_dates[step: step + chunk]
        time_part = time_feats_for_dates(
            chunk_dates,
            trend_offset=1.0 + step / 52,
            trend_step=1 / 52,
            recent_log_scaled=np.concatenate([recent_log_scaled, out_scaled])
        )

        for i in range(chunk):
            feat_row = np.concatenate([[out_scaled[i]], time_part[i]])
            buf.append(feat_row)

        preds.extend(out_scaled.tolist())
        step += chunk

    preds_log = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    preds_d = np.expm1(preds_log).clip(0)
    return preds_d


# ── Train ensemble for one category ───────────────────────────────────────────
def train_category(category, df_cat):
    print(f"\n=== {category} ===")
    models, scalers, val_maes = [], [], []
    df_test_ref, df_tv_ref, feats_tv_ref, history_ref = None, None, None, None

    for s in SEEDS:
        print(f"  ▸ seed {s}")
        m, sc, df_test, df_tv, feats_tv, hist, vmae = train_one(category, df_cat, s)
        models.append(m); scalers.append(sc); val_maes.append(vmae)
        if history_ref is None:
            df_test_ref, df_tv_ref, feats_tv_ref, history_ref = df_test, df_tv, feats_tv, hist

    # Use the first scaler (deterministic, scalers are nearly identical across seeds)
    scaler = scalers[0]

    # Save best (ensemble averaged) — but for inference we ensemble at runtime;
    # save all weights and the scaler.
    for s, m in zip(SEEDS, models):
        torch.save(m.state_dict(), MODEL_DIR / f"{category}_seed{s}.pt")
    joblib.dump(scaler, MODEL_DIR / f"{category}_scaler.joblib")

    cfg = dict(input_size=N_FEATURES, hidden_size=HIDDEN, num_layers=NUM_LAYERS,
               dropout=DROPOUT, forecast_horizon=FORECAST_HORIZON, seq_len=SEQ_LEN,
               bidirectional=True, seeds=SEEDS, log_transform=True)
    (MODEL_DIR / f"{category}_config.json").write_text(json.dumps(cfg))
    (MODEL_DIR / f"{category}_history.json").write_text(json.dumps(history_ref))

    # ── Validation metrics on the last ensemble member's eval ──
    # Compute on full val set with ensemble averaging
    feats_tv = feats_tv_ref
    val_n = int(len(df_tv_ref) * VAL_SPLIT)
    train_n = len(df_tv_ref) - val_n
    f_va = feats_tv[train_n:]; t_va = build_features(df_tv_ref, scaler=scaler, fit=False)[2][train_n:]
    val_ds = SalesDataset(f_va, t_va, SEQ_LEN, FORECAST_HORIZON)
    if len(val_ds) > 0:
        loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
        all_preds, all_trues = [], []
        for xb, yb in loader:
            with torch.no_grad():
                ens = torch.stack([m(xb) for m in models]).mean(0)
            all_preds.append(ens.numpy()); all_trues.append(yb.numpy())
        ap = np.vstack(all_preds).reshape(-1, 1)
        at = np.vstack(all_trues).reshape(-1, 1)
        ap_d = np.expm1(scaler.inverse_transform(ap)).clip(0).flatten()
        at_d = np.expm1(scaler.inverse_transform(at)).flatten()
        val_metrics = metrics(at_d, ap_d)
    else:
        val_metrics = {"MAE": float("nan")}
    print(f"  ◆ Val metrics (ensemble): {val_metrics}")
    (MODEL_DIR / f"{category}_metrics.json").write_text(json.dumps(val_metrics))

    # ── Test set rolling evaluation (LSTM ensemble + baselines) ──
    sales_tv = df_tv_ref["sales"].values
    sales_test = df_test_ref["sales"].values
    test_dates = pd.DatetimeIndex(df_test_ref["date"].values)
    n_test = len(sales_test)
    seed_window_features = feats_tv[-SEQ_LEN:]
    recent_log_scaled = build_features(df_tv_ref, scaler=scaler, fit=False)[2]

    # Ensemble forecast over the test horizon (rolling chunks of size FORECAST_HORIZON
    # using ACTUAL test features for context as we step through)
    def ensemble_rolling_forecast():
        buf = list(seed_window_features)
        preds = []
        step = 0
        # We'll feed actual test features after each chunk to mimic real-time eval
        feats_test_full = build_features(df_test_ref, scaler=scaler, fit=False)[0]
        while step < n_test:
            chunk = min(FORECAST_HORIZON, n_test - step)
            x = torch.tensor(np.array(buf[-SEQ_LEN:]), dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                ens = torch.stack([m(x) for m in models]).mean(0)
            out = ens.squeeze(0).numpy()[:chunk]
            preds.extend(out.tolist())
            # Append ACTUAL test features (not predicted) to buffer
            for i in range(chunk):
                buf.append(feats_test_full[step + i])
            step += chunk
        preds_log = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
        return np.expm1(preds_log).clip(0)

    lstm_test = ensemble_rolling_forecast()
    naive_test = seasonal_naive(sales_tv, n_test)
    ma_test = moving_average(sales_tv, n_test, window=4)
    trend_test = trend_extrapolation(sales_tv, n_test, lookback=26)

    test_metrics = {
        "LSTM_ensemble": metrics(sales_test, lstm_test),
        "seasonal_naive": metrics(sales_test, naive_test),
        "moving_average": metrics(sales_test, ma_test),
        "trend_linear": metrics(sales_test, trend_test),
    }
    print(f"  ◆ Test metrics: LSTM MAE={test_metrics['LSTM_ensemble']['MAE']:.0f} | "
          f"naive={test_metrics['seasonal_naive']['MAE']:.0f}")

    test_eval = {
        "dates": [d.strftime("%Y-%m-%d") for d in test_dates],
        "actual": [round(float(v), 2) for v in sales_test],
        "predicted": [round(float(v), 2) for v in lstm_test],
        "naive": [round(float(v), 2) for v in naive_test],
        "ma": [round(float(v), 2) for v in ma_test],
        "trend": [round(float(v), 2) for v in trend_test],
        "metrics": test_metrics,
    }
    (MODEL_DIR / f"{category}_test_eval.json").write_text(json.dumps(test_eval))

    # cleanup pickles
    pkl = MODEL_DIR / f"{category}_scaler.pkl"
    if pkl.exists(): pkl.unlink()

    return val_metrics, test_metrics


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values(["category", "date"])
    all_val, all_test, meta = {}, {}, {}

    for cat in df["category"].unique():
        df_cat = df[df["category"] == cat].reset_index(drop=True)
        v, t = train_category(cat, df_cat)
        all_val[cat] = v
        all_test[cat] = t
        meta[cat] = {
            "last_date": str(df_cat["date"].max().date()),
            "first_date": str(df_cat["date"].min().date()),
            "n_weeks": len(df_cat),
            "total_sales": round(float(df_cat["sales"].sum()), 2),
            "avg_weekly": round(float(df_cat["sales"].mean()), 2),
            "max_weekly": round(float(df_cat["sales"].max()), 2),
        }

    print("\n=== SUMMARY ===")
    for cat in all_val:
        v = all_val[cat]; t = all_test[cat]["LSTM_ensemble"]; n = all_test[cat]["seasonal_naive"]
        print(f"{cat}:")
        print(f"  val  → MAE ${v.get('MAE', 'NA')} R²={v.get('R2', 'NA')}")
        print(f"  test → LSTM MAE ${t['MAE']} (R²={t['R2']}) | naive MAE ${n['MAE']}")
        improvement = (1 - t['MAE'] / n['MAE']) * 100 if n['MAE'] > 0 else 0
        print(f"  → LSTM beats seasonal naive by {improvement:+.1f}%")

    (MODEL_DIR / "all_metrics.json").write_text(json.dumps(all_val, indent=2))
    (MODEL_DIR / "test_metrics.json").write_text(json.dumps(all_test, indent=2))
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n✓ Models saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()
