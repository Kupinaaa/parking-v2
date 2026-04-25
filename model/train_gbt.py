#!/usr/bin/env python3
"""
LightGBM model for parking wait-time prediction.
Tabular baseline — flat feature vector per PARK event, no sequence needed.

Literature: Gradient-boosted trees are the industry standard for ETA/wait-time
prediction in queueing systems (Uber Forecasting, DiDi dispatching research).
"""
import os, sys
import numpy as np
import pandas as pd
import pickle
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.feature_engineer import FEATURE_COLS, TARGET_COL, PEAK_COL, load_and_engineer

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RENDERS_DIR = os.path.join(_BASE, 'renders')
os.makedirs(RENDERS_DIR, exist_ok=True)


def train():
    # ── Load features ────────────────────────────────────────────────────────
    features_path = os.path.join(_BASE, 'data', 'features.csv')
    if not os.path.exists(features_path):
        event_log_path = os.path.join(_BASE, 'data', 'event_log.csv')
        df = load_and_engineer(event_log_path)
        df.to_csv(features_path, index=False)
    else:
        df = pd.read_csv(features_path)
        print(f"Loaded {len(df)} feature rows from {features_path}")

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values
    peak = df[PEAK_COL].values

    # Time-ordered 80/20 split — no shuffling
    split = int(len(X) * 0.8)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    peak_val    = peak[split:]

    print(f"Train: {len(X_tr):,}  Val: {len(X_val):,}")

    # ── Train ────────────────────────────────────────────────────────────────
    tr_data  = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURE_COLS)
    val_data = lgb.Dataset(X_val, label=y_val, reference=tr_data)

    params = {
        'objective':        'huber',
        'alpha':            0.9,          # Huber delta
        'metric':           'mae',
        'learning_rate':    0.05,
        'num_leaves':       127,
        'max_depth':        7,
        'min_child_samples': 20,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq':     5,
        'reg_alpha':        0.1,
        'reg_lambda':       0.1,
        'verbose':          -1,
    }

    print("\nTraining LightGBM...")
    callbacks = [lgb.early_stopping(60, verbose=False), lgb.log_evaluation(100)]
    model = lgb.train(
        params,
        tr_data,
        num_boost_round=1200,
        valid_sets=[val_data],
        callbacks=callbacks,
    )

    # ── Evaluate ─────────────────────────────────────────────────────────────
    preds = np.clip(model.predict(X_val), 0.5, 90.0)
    _print_and_plot(preds, y_val, peak_val, df['hour'].values[split:], 'LightGBM')

    # ── Save ─────────────────────────────────────────────────────────────────
    model_path = os.path.join(_BASE, 'model', 'lgbm_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nModel saved → {model_path}")

    return model


def _print_and_plot(preds, y_val, peak_val, hours_val, model_name):
    PEAK_HOURS = {8, 9, 17, 18}
    mask_pk  = peak_val == 1
    mask_off = peak_val == 0

    mae_all = mean_absolute_error(y_val, preds)
    mae_pk  = mean_absolute_error(y_val[mask_pk],  preds[mask_pk])  if mask_pk.any()  else 0.0
    mae_off = mean_absolute_error(y_val[mask_off], preds[mask_off]) if mask_off.any() else 0.0
    mean_pk  = y_val[mask_pk].mean()  if mask_pk.any()  else 1.0
    mean_off = y_val[mask_off].mean() if mask_off.any() else 1.0

    corr_pk  = float(np.corrcoef(y_val[mask_pk],  preds[mask_pk])[0, 1])  if mask_pk.sum() > 1  else 0.0
    corr_off = float(np.corrcoef(y_val[mask_off], preds[mask_off])[0, 1]) if mask_off.sum() > 1 else 0.0

    print(f"\n{'='*58}")
    print(f"  {model_name} Results")
    print(f"{'='*58}")
    print(f"  {'':12}  {'MAE':>8}  {'rel%':>8}  {'corr':>8}")
    print(f"  {'-'*44}")
    print(f"  {'Overall':12}  {mae_all:>8.2f}  {'':>8}")
    print(f"  {'Peak':12}  {mae_pk:>8.2f}  {mae_pk/mean_pk*100:>7.1f}%  {corr_pk:>8.3f}")
    print(f"  {'Off-peak':12}  {mae_off:>8.2f}  {mae_off/mean_off*100:>7.1f}%  {corr_off:>8.3f}")
    print(f"{'='*58}")

    # ── Plot 1: Actual vs Predicted (peak) ───────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor('#0f0f1a')

    ax = axes[0]
    ax.set_facecolor('#1a1a2e')
    pk_act  = y_val[mask_pk]
    pk_pred = preds[mask_pk]
    err_pct = np.abs(pk_pred - pk_act) / np.maximum(pk_act, 1.0) * 100
    sc = ax.scatter(pk_act, pk_pred, c=err_pct, cmap='RdYlGn_r',
                    alpha=0.3, s=8, vmin=0, vmax=100)
    plt.colorbar(sc, ax=ax, label='Relative Error (%)')
    lim = max(pk_act.max(), pk_pred.max()) + 2
    ax.plot([0, lim], [0, lim], '--', color='white', alpha=0.6, lw=1.5)
    ax.set_xlabel('Actual (min)', color='white'); ax.set_ylabel('Predicted (min)', color='white')
    ax.set_title(f'{model_name} — Peak Hours\nMAE={mae_pk:.2f} min | corr={corr_pk:.3f}',
                 color='white')
    ax.tick_params(colors='white')
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    for sp in ['bottom','left']: ax.spines[sp].set_color('#555')

    # ── Plot 2: MAE by hour ──────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor('#1a1a2e')
    hour_ints = hours_val.astype(int)
    hours_unique = sorted(set(hour_ints))
    mae_by_h = []
    for h in hours_unique:
        m = (hour_ints == h)
        mae_by_h.append(mean_absolute_error(y_val[m], preds[m]) if m.any() else 0.0)
    colors = ['#e74c3c' if h in PEAK_HOURS else '#3498db' for h in hours_unique]
    ax2.bar(hours_unique, mae_by_h, color=colors, edgecolor='white', linewidth=0.4, alpha=0.9)
    ax2.set_xlabel('Hour of Day', color='white'); ax2.set_ylabel('MAE (min)', color='white')
    ax2.set_title(f'{model_name} — MAE by Hour\nRed = peak hours', color='white')
    ax2.tick_params(colors='white')
    for sp in ['top','right']: ax2.spines[sp].set_visible(False)
    for sp in ['bottom','left']: ax2.spines[sp].set_color('#555')

    plt.tight_layout()
    prefix = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    out = os.path.join(RENDERS_DIR, f'{prefix}_eval.png')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0f0f1a')
    plt.close()
    print(f"  Plot saved → {out}")


if __name__ == '__main__':
    train()
