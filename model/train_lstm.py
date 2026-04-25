#!/usr/bin/env python3
"""
PyTorch LSTM for parking wait-time prediction.

Input:  sliding window of the T most recent PARK events (engineered features).
Model:  2-layer LSTM with a linear regression head.
Loss:   Huber (delta=5.0) — robust to the rare 30-60 min outlier waits.
"""
import os
import sys
import time
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.feature_engineer import FEATURE_COLS, TARGET_COL, PEAK_COL
from model.dataset import LazySeqDataset

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RENDERS = os.path.join(_BASE, 'renders')
os.makedirs(RENDERS, exist_ok=True)

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'

# Hyperparameters
T = 60
HIDDEN = 128
N_LAYERS = 2
DROPOUT = 0.2
EPOCHS = 100
BATCH = 256
LR = 1e-3
PATIENCE = 15


class ParkingLSTM(nn.Module):
    def __init__(self, input_size, hidden=HIDDEN, n_layers=N_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, n_layers,
                            batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)               # (B, T, H)
        return self.head(out[:, -1, :]).squeeze(1)   # last step -> scalar


def train():
    features_path = os.path.join(_BASE, 'data', 'features.csv')
    print(f"Loading features from {features_path}...")
    df = pd.read_csv(features_path)
    print(f"  {len(df):,} rows | device={DEVICE}")

    feats = df[FEATURE_COLS].values.astype(np.float32)
    tgts  = df[TARGET_COL].values.astype(np.float32)
    peaks = df[PEAK_COL].values.astype(np.float32)
    hours = df['hour'].values.astype(np.float32)

    # Normalise once; keep stats for inference
    f_mean  = feats.mean(0, keepdims=True)
    f_std   = feats.std(0, keepdims=True) + 1e-8
    feats_n = (feats - f_mean) / f_std
    del feats

    # Time-ordered 80/20 split
    split = int(len(feats_n) * 0.8)

    tr_ds  = LazySeqDataset(feats_n[:split], tgts[:split],  peaks[:split],  hours[:split],  T)
    val_ds = LazySeqDataset(feats_n[split:], tgts[split:],  peaks[split:],  hours[split:],  T)

    tr_loader  = DataLoader(tr_ds,  batch_size=BATCH, shuffle=True,  num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=512,   shuffle=False, num_workers=0)

    y_val, peak_val, hours_val = val_ds.get_labels()

    model    = ParkingLSTM(input_size=feats_n.shape[1]).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"LSTM params: {n_params:,}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.HuberLoss(delta=5.0)

    best_val_mae = float('inf')
    best_path    = os.path.join(_BASE, 'model', '_lstm_best.pt')
    no_improve   = 0
    t0 = time.time()

    print(f"Training LSTM for up to {EPOCHS} epochs (patience={PATIENCE})...\n")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        model.eval()
        preds_list = []
        with torch.no_grad():
            for xb, _ in val_loader:
                preds_list.append(model(xb.to(DEVICE)).cpu().numpy())
        preds   = np.clip(np.concatenate(preds_list), 0.5, 90.0)
        val_mae = mean_absolute_error(y_val, preds)
        scheduler.step(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), best_path)
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch:3d}/{EPOCHS}  val_MAE={val_mae:.3f}  "
                  f"best={best_val_mae:.3f}  lr={lr_now:.2e}  ({time.time() - t0:.0f}s)")

        if no_improve >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
            break

    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
    os.remove(best_path)

    model.eval()
    preds_list = []
    with torch.no_grad():
        for xb, _ in val_loader:
            preds_list.append(model(xb.to(DEVICE)).cpu().numpy())
    preds = np.clip(np.concatenate(preds_list), 0.5, 90.0)

    from model.train_gbt import _print_and_plot
    _print_and_plot(preds, y_val, peak_val, hours_val, 'LSTM')

    save_path = os.path.join(_BASE, 'model', 'lstm_model.pt')
    meta_path = os.path.join(_BASE, 'model', 'lstm_meta.pkl')
    torch.save(model.state_dict(), save_path)
    with open(meta_path, 'wb') as f:
        pickle.dump({
            'f_mean': f_mean, 'f_std': f_std,
            'feat_cols': FEATURE_COLS, 'T': T,
            'hidden': HIDDEN, 'n_layers': N_LAYERS,
        }, f)
    print(f"\nModel saved -> {save_path}")
    return model


if __name__ == '__main__':
    train()
