#!/usr/bin/env python3
"""
PyTorch Transformer encoder for parking wait-time prediction.

Input:  sliding window of the T most recent PARK events (engineered features).
Model:  linear projection -> sinusoidal positional encoding -> 2-layer encoder
        -> regression head.
Loss:   Huber (delta=5.0) — robust to the rare 30-60 min outlier waits.

Architecture based on "Attention Is All You Need" (Vaswani et al., 2017).
The dt_since_last_event feature is included so the model can distinguish
dense peak-hour bursts from sparse off-peak events.
"""
import os
import sys
import time
import math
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

_BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RENDERS = os.path.join(_BASE, 'renders')
os.makedirs(RENDERS, exist_ok=True)
DEVICE  = 'mps' if torch.backends.mps.is_available() else 'cpu'

# Hyperparameters
T        = 30
D_MODEL  = 64
N_HEADS  = 4
N_LAYERS = 2
D_FF     = 256
DROPOUT  = 0.1
EPOCHS   = 100
BATCH    = 128
LR       = 3e-4
WD       = 1e-4
PATIENCE = 15


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class ParkingTransformer(nn.Module):
    def __init__(self, input_size, d_model=D_MODEL, n_heads=N_HEADS,
                 n_layers=N_LAYERS, d_ff=D_FF, dropout=DROPOUT):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_enc    = PositionalEncoding(d_model, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_ff, dropout=dropout,
            batch_first=True, norm_first=True, activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        x = self.pos_enc(self.input_proj(x))
        x = self.encoder(x)
        return self.head(x[:, -1, :]).squeeze(1)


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

    model    = ParkingTransformer(input_size=feats_n.shape[1]).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Transformer params: {n_params:,}\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.05)
    criterion = nn.HuberLoss(delta=5.0)

    best_val_mae = float('inf')
    best_path    = os.path.join(_BASE, 'model', '_transformer_best.pt')
    no_improve   = 0
    t0 = time.time()

    print(f"Training Transformer for up to {EPOCHS} epochs (patience={PATIENCE})...\n")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        preds_list = []
        with torch.no_grad():
            for xb, _ in val_loader:
                preds_list.append(model(xb.to(DEVICE)).cpu().numpy())
        preds   = np.clip(np.concatenate(preds_list), 0.5, 90.0)
        val_mae = mean_absolute_error(y_val, preds)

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
            print(f"\n  Early stopping at epoch {epoch}")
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
    _print_and_plot(preds, y_val, peak_val, hours_val, 'Transformer')

    save_path = os.path.join(_BASE, 'model', 'transformer_model.pt')
    meta_path = os.path.join(_BASE, 'model', 'transformer_meta.pkl')
    torch.save(model.state_dict(), save_path)
    with open(meta_path, 'wb') as f:
        pickle.dump({
            'f_mean': f_mean, 'f_std': f_std,
            'feat_cols': FEATURE_COLS, 'T': T,
            'd_model': D_MODEL, 'n_heads': N_HEADS,
            'n_layers': N_LAYERS, 'd_ff': D_FF,
        }, f)
    print(f"\nModel saved -> {save_path}")
    return model


if __name__ == '__main__':
    train()
