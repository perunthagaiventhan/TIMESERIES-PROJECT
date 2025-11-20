# advanced_attention_timeseries.py
"""
Advanced Time Series Forecasting with Attention-based LSTM and Optuna tuning
Project target: match "Advanced Time Series Forecasting with Deep Learning and Attention Mechanisms"
Reference screenshot (local): /mnt/data/Screenshot (32).png

Usage:
    python advanced_attention_timeseries.py

Dependencies:
    pip install torch optuna pandas numpy scikit-learn matplotlib statsmodels joblib
"""
import os
import math
import random
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings("ignore")

# reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import optuna
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# ------------------------------
# 1) Data generator (same style)
# ------------------------------
def generate_dataset(n=2000, seed=SEED, save_path="./timeseries_dataset.csv"):
    np.random.seed(seed)
    date_index = pd.date_range(start="2000-01-01", periods=n, freq="D")
    trend = 0.0005 * np.arange(n)
    seasonal_yearly = 2.0 * np.sin(2 * np.pi * np.arange(n) / 365.25)
    seasonal_weekly = 0.5 * np.sin(2 * np.pi * np.arange(n) / 7.0)
    ar_component = np.zeros(n)
    phi = [0.6, -0.2]
    for t in range(2, n):
        ar_component[t] = phi[0] * ar_component[t-1] + phi[1] * ar_component[t-2]
    exog1 = 0.8 * np.sin(2 * np.pi * np.arange(n) / 90.0) + 0.2 * np.random.normal(size=n)
    exog2 = np.cos(2 * np.pi * np.arange(n) / 30.0) + 0.1 * np.random.normal(size=n)
    exog3 = np.random.normal(scale=0.5, size=n)
    noise = np.random.normal(scale=0.8, size=n)
    target = 3.0 + trend + seasonal_yearly + seasonal_weekly + 1.5 * ar_component + 0.7 * exog1 - 0.4 * exog2 + 0.3 * exog3 + noise

    max_lag = 14
    lags = {f"lag_{lag}": pd.Series(target).shift(lag).fillna(method="bfill").values for lag in range(1, max_lag+1)}

    df = pd.DataFrame({
        "timestamp": date_index,
        "target": target,
        "exog1": exog1,
        "exog2": exog2,
        "exog3": exog3,
        "trend": trend,
        "seasonal_yearly": seasonal_yearly,
        "seasonal_weekly": seasonal_weekly
    })
    for k, v in lags.items():
        df[k] = v
    df.to_csv(save_path, index=False)
    print(f"Dataset saved to: {save_path}")
    return df

# ------------------------------
# 2) PyTorch Sequence Dataset
# ------------------------------
class SequenceDataset(Dataset):
    def __init__(self, df, feature_cols, target_col='target', seq_len=30):
        self.feature_cols = feature_cols
        self.seq_len = seq_len
        self.X = df[feature_cols].values.astype(np.float32)
        self.y = df[target_col].values.astype(np.float32)

    def __len__(self):
        return len(self.y) - self.seq_len

    def __getitem__(self, idx):
        x = self.X[idx: idx + self.seq_len]
        y = self.y[idx + self.seq_len]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# ------------------------------
# 3) Models: LSTM baseline & LSTM+Attention
# ------------------------------
class LSTMBase(nn.Module):
    def __init__(self, n_features, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size//2, 1)
        )
    def forward(self, x):
        # x: batch, seq_len, features
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # last time step
        out = self.fc(out)
        return out.squeeze(1)

class AttentionLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.context_vector = nn.Parameter(torch.randn(hidden_size))

    def forward(self, lstm_outputs):
        # lstm_outputs: batch, seq_len, hidden
        # compute attention scores
        u = torch.tanh(self.proj(lstm_outputs))  # (batch, seq_len, hidden)
        # context vector attention
        scores = torch.matmul(u, self.context_vector)  # (batch, seq_len)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (batch, seq_len, 1)
        weighted = lstm_outputs * weights  # (batch, seq_len, hidden)
        rep = weighted.sum(dim=1)  # (batch, hidden)
        return rep, weights.squeeze(-1)

class LSTMAttention(nn.Module):
    def __init__(self, n_features, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=dropout)
        self.att = AttentionLayer(hidden_size)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size//2, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)  # (batch, seq_len, hidden)
        rep, att_weights = self.att(out)  # (batch, hidden), (batch, seq_len)
        out = self.fc(rep)
        return out.squeeze(1), att_weights

# ------------------------------
# Utility: train / evaluate
# ------------------------------
def train_epoch(model, loader, optimizer, loss_fn, device='cpu', attention=False):
    model.train()
    losses = []
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad()
        if attention:
            preds, _ = model(xb)
        else:
            preds = model(xb)
        loss = loss_fn(preds, yb)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return np.mean(losses)

def evaluate_model(model, loader, device='cpu', attention=False):
    model.eval()
    preds_all = []
    y_all = []
    att_all = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            if attention:
                preds, attw = model(xb)
                att_all.append(attw.cpu().numpy())
            else:
                preds = model(xb)
            preds_all.append(preds.cpu().numpy())
            y_all.append(yb.cpu().numpy())
    preds_all = np.concatenate(preds_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    att_all = np.concatenate(att_all, axis=0) if len(att_all) else None
    rmse = math.sqrt(mean_squared_error(y_all, preds_all))
    mae = mean_absolute_error(y_all, preds_all)
    return rmse, mae, preds_all, y_all, att_all

# ------------------------------
# Permutation importance for sequence model (regressor-level)
# ------------------------------
def permutation_importance_sequence_torch(model, X_test, y_test, feat_idx, seq_len, device='cpu', n_repeats=20, seed=None, attention=False):
    rng = np.random.RandomState(seed)
    # X_test is numpy array (n_samples, seq_len, n_features)
    baseline_preds = model(torch.tensor(X_test, dtype=torch.float32).to(device))[0].detach().cpu().numpy() if attention else model(torch.tensor(X_test, dtype=torch.float32).to(device)).detach().cpu().numpy()
    base_rmse = math.sqrt(mean_squared_error(y_test, baseline_preds))
    deltas = []
    for _ in range(n_repeats):
        Xp = X_test.copy()
        # permute values across samples for that feature (preserves time ordering inside sample)
        # we want to permute across axis=0 for each time step
        permuted = rng.permutation(Xp[:, :, feat_idx].reshape(-1))
        # simpler: permute across samples but keep time dimension structure: shuffle rows in that feature column
        Xp[:, :, feat_idx] = rng.permutation(Xp[:, :, feat_idx])
        if attention:
            perm_preds = model(torch.tensor(Xp, dtype=torch.float32).to(device))[0].detach().cpu().numpy()
        else:
            perm_preds = model(torch.tensor(Xp, dtype=torch.float32).to(device)).detach().cpu().numpy()
        perm_rmse = math.sqrt(mean_squared_error(y_test, perm_preds))
        deltas.append(perm_rmse - base_rmse)
    return float(np.mean(deltas)), float(np.std(deltas)), float(base_rmse)

# ------------------------------
# SARIMA and ETS robust baseline
# ------------------------------
def sarima_forecast(train_series, test_steps, order=(2,0,1), seasonal_order=(1,1,1,7), maxiter=50):
    # note: seasonal_period use 7 to keep faster; original yearly 365 can be heavy
    try:
        model = sm.tsa.statespace.SARIMAX(train_series, order=order, seasonal_order=seasonal_order,
                                          enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False, maxiter=maxiter)
        fc = res.get_forecast(steps=test_steps).predicted_mean
        return fc
    except Exception as e:
        print("SARIMA failed:", e)
        return None

def ets_forecast(train_series, test_steps):
    try:
        model = ExponentialSmoothing(train_series, trend='add', seasonal='add', seasonal_periods=7)
        res = model.fit(optimized=True)
        fc = res.forecast(steps=test_steps)
        return fc
    except Exception as e:
        print("ETS failed:", e)
        return None

# ------------------------------
# Residual diagnostics
# ------------------------------
def plot_residuals(y_true, y_pred, fname='residuals.png'):
    res = y_true - y_pred
    fig, axes = plt.subplots(1,3, figsize=(15,4))
    axes[0].plot(res); axes[0].set_title('Residuals (time)')
    axes[1].hist(res, bins=30); axes[1].set_title('Residuals hist')
    axes[2].plot(pd.Series(res).rolling(7).mean()); axes[2].set_title('Residuals rolling mean (7)')
    plt.tight_layout(); plt.savefig(fname); plt.close()

# ------------------------------
# Optuna objective for attention model
# ------------------------------
def objective_attention(trial, train_loader, val_loader, n_features, device):
    # hyperparams
    hidden_size = trial.suggest_categorical('hidden_size', [32, 64, 128])
    num_layers = trial.suggest_int('num_layers', 1, 3)
    dropout = trial.suggest_float('dropout', 0.0, 0.5)
    lr = trial.suggest_loguniform('lr', 1e-4, 1e-2)
    epochs = trial.suggest_int('epochs', 30, 120, step=10)

    model = LSTMAttention(n_features=n_features, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    best_val = float('inf')
    for ep in range(1, epochs+1):
        train_epoch(model, train_loader, optimizer, loss_fn, device, attention=True)
        val_rmse, _, _, _, _ = evaluate_model(model, val_loader, device, attention=True)
        # pruning possibility
        trial.report(val_rmse, ep)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
        if val_rmse < best_val:
            best_val = val_rmse
    return best_val

# ------------------------------
# Full pipeline
# ------------------------------
def run_pipeline(csv_path='./timeseries_dataset.csv', seq_len=30, test_size=0.2, device='cpu'):
    # generate or load
    if not os.path.exists(csv_path):
        df = generate_dataset(save_path=csv_path)
    else:
        df = pd.read_csv(csv_path, parse_dates=['timestamp'])

    feature_cols = [c for c in df.columns if c not in ['timestamp', 'target']]
    n = len(df)
    test_n = int(n * test_size)
    train_val_n = n - test_n
    val_n = int(train_val_n * 0.1)
    train_n = train_val_n - val_n

    train_df = df.iloc[:train_n].copy()
    val_df = df.iloc[train_n:train_n+val_n].copy()
    test_df = df.iloc[train_n+val_n:].copy()

    scaler = StandardScaler().fit(train_df[feature_cols].values)
    for d in [train_df, val_df, test_df]:
        d[feature_cols] = scaler.transform(d[feature_cols].values)

    train_ds = SequenceDataset(train_df, feature_cols, seq_len=seq_len)
    val_ds = SequenceDataset(val_df, feature_cols, seq_len=seq_len)
    test_ds = SequenceDataset(test_df, feature_cols, seq_len=seq_len)

    batch_size = 64
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    n_features = len(feature_cols)

    # 1) Baseline LSTM (train quick for baseline)
    baseline = LSTMBase(n_features=n_features, hidden_size=64, num_layers=2, dropout=0.2).to(device)
    opt_b = torch.optim.AdamW(baseline.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for epoch in range(25):
        train_epoch(baseline, train_loader, opt_b, loss_fn, device, attention=False)
    base_rmse, base_mae, base_preds, base_y, _ = evaluate_model(baseline, test_loader, device, attention=False)
    print(f"Baseline LSTM (no-att) Test RMSE: {base_rmse:.4f}, MAE: {base_mae:.4f}")

    # 2) Attention LSTM with Optuna tuning
    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction='minimize', sampler=sampler)
    # objective wrapper
    def opt_obj(trial):
        return objective_attention(trial, train_loader, val_loader, n_features, device)
    study.optimize(opt_obj, n_trials=20, timeout=None)
    print("Optuna best params:", study.best_trial.params)

    # train final attention model with best params on train+val
    best = study.best_trial.params
    final_model = LSTMAttention(n_features=n_features,
                                hidden_size=best.get('hidden_size',64),
                                num_layers=best.get('num_layers',2),
                                dropout=best.get('dropout',0.2)).to(device)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=best.get('lr',1e-3))
    loss_fn = nn.MSELoss()
    # create combined train+val loader
    trainval_df = pd.concat([train_df, val_df]).reset_index(drop=True)
    trainval_ds = SequenceDataset(trainval_df, feature_cols, seq_len=seq_len)
    trainval_loader = DataLoader(trainval_ds, batch_size=batch_size, shuffle=True)
    for epoch in range(best.get('epochs',50)):
        train_epoch(final_model, trainval_loader, optimizer, loss_fn, device, attention=True)

    att_rmse, att_mae, att_preds, att_y, att_weights = evaluate_model(final_model, test_loader, device, attention=True)
    print(f"Attention LSTM Test RMSE: {att_rmse:.4f}, MAE: {att_mae:.4f}")

    # Save models and scaler and study
    torch.save(baseline.state_dict(), "baseline_lstm.pth")
    torch.save(final_model.state_dict(), "attention_lstm.pth")
    joblib.dump(scaler, "scaler.save")
    joblib.dump(study, "optuna_attention_study.pkl")

    # 3) Baselines SARIMA and ETS on raw target
    train_series = df['target'].iloc[:train_n+val_n]
    test_steps = len(test_df) - seq_len  # align forecast horizon like sequence target
    sarima_pred = sarima_forecast(train_series.values, test_steps=test_steps)
    sarima_rmse = None
    if sarima_pred is not None:
        sarima_y = df['target'].iloc[train_n+val_n+seq_len:train_n+val_n+seq_len+test_steps].values
        sarima_rmse = math.sqrt(mean_squared_error(sarima_y, sarima_pred))
        print("SARIMA RMSE (approx):", sarima_rmse)
    ets_pred = ets_forecast(train_series.values, test_steps=test_steps)
    ets_rmse = None
    if ets_pred is not None:
        ets_y = df['target'].iloc[train_n+val_n+seq_len:train_n+val_n+seq_len+test_steps].values
        ets_rmse = math.sqrt(mean_squared_error(ets_y, ets_pred))
        print("ETS RMSE (approx):", ets_rmse)

    # 4) Residual diagnostics for attention model
    plot_residuals(att_y, att_preds, fname='residuals_attention.png')

    # 5) Permutation importance for each regressor feature in feature_cols
    # Build X_test numpy for whole test loader (ordered)
    X_test = []
    y_test = []
    for xb, yb in test_loader:
        X_test.append(xb.numpy())
        y_test.append(yb.numpy())
    X_test = np.concatenate(X_test, axis=0)
    y_test = np.concatenate(y_test, axis=0)
    importances = {}
    for i, feat in enumerate(feature_cols):
        mean_delta, std_delta, base_rmse = permutation_importance_sequence_torch(final_model, X_test, y_test, i, seq_len, device=device, n_repeats=30, seed=SEED, attention=True)
        importances[feat] = {'delta_rmse_mean': mean_delta, 'delta_rmse_std': std_delta, 'base_rmse': base_rmse}
    print("Permutation importances:", importances)

    # 6) Save results summary + README
    results = {
        'baseline_lstm_rmse': base_rmse,
        'attention_lstm_rmse': att_rmse,
        'attention_lstm_mae': att_mae,
        'sarima_rmse': sarima_rmse,
        'ets_rmse': ets_rmse,
        'optuna_best_params': study.best_trial.params,
        'permutation_importances': importances
    }
    with open('results_summary.json', 'w') as f:
        json.dump(results, f, indent=2)

    readme = f\"\"\"# Advanced Time Series Forecasting with Attention LSTM
Project reference screenshot (local): /mnt/data/Screenshot (32).png

This repo contains:
- Synthetic multivariate dataset (trend, weekly/yearly seasonality, AR component, exogenous regressors).
- Baseline: LSTM (no attention).
- Attention model: LSTM + attention mechanism across timesteps.
- Optuna hyperparameter tuning for attention model (TPE sampler).
- Residual diagnostics, permutation importance (repeated), saved models and results_summary.json.

Top optuna params: {study.best_trial.params}
Permutation importances (delta RMSE): {importances}

Artifacts:
- baseline_lstm.pth
- attention_lstm.pth
- optuna_attention_study.pkl
- scaler.save
- results_summary.json
- residuals_attention.png

\"\"\"
    with open('README.md', 'w') as f:
        f.write(readme)

    print("Pipeline finished. Artifacts saved in current directory.")
    return results

# ------------------------------
# Run if main
# ------------------------------
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)
    results = run_pipeline(csv_path='./timeseries_dataset.csv', seq_len=30, test_size=0.2, device=device)
    print(results)
