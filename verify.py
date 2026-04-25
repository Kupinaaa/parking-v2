#!/usr/bin/env python3
"""
End-to-end verification for parking-v2.
Loads all three trained models, evaluates on the same val set,
prints a PASS/FAIL comparison table, and generates a distribution plot.
"""
import os, sys, pickle
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.feature_engineer import FEATURE_COLS, TARGET_COL, PEAK_COL

_BASE   = os.path.dirname(os.path.abspath(__file__))
RENDERS = os.path.join(_BASE, 'renders'); os.makedirs(RENDERS, exist_ok=True)

# ── Success targets ────────────────────────────────────────────────────────────
TARGETS = {
    'peak_mae':     2.0,    # MAE on peak-hour predictions (min)
    'offpeak_mae':  4.0,    # MAE on off-peak predictions (min) — harder due to variance
    'peak_rel_pct': 70.0,   # relative error % (MAE / mean_actual × 100)
    'peak_corr':    0.70,   # Pearson r between actual and predicted (peak)
}


def evaluate_lgbm(X_val, y_val, peak_val, hours_val):
    path = os.path.join(_BASE, 'model', 'lgbm_model.pkl')
    with open(path, 'rb') as f:
        model = pickle.load(f)
    preds = np.clip(model.predict(X_val), 0.5, 90.0)
    return preds


def evaluate_sequence_model(name, feats_n, y_val, split):
    """Load a PyTorch sequence model and run direct batch inference (no DataLoader)."""
    import torch
    meta_path  = os.path.join(_BASE, 'model', f'{name}_meta.pkl')
    model_path = os.path.join(_BASE, 'model', f'{name}_model.pt')

    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)

    T      = meta['T']
    device = 'cpu'   # use CPU for inference to avoid MPS memory overhead

    if name == 'lstm':
        from model.train_lstm import ParkingLSTM
        model = ParkingLSTM(input_size=len(FEATURE_COLS),
                            hidden=meta['hidden'], n_layers=meta['n_layers'])
    else:
        from model.train_transformer import ParkingTransformer
        model = ParkingTransformer(input_size=len(FEATURE_COLS),
                                   d_model=meta['d_model'], n_heads=meta['n_heads'],
                                   n_layers=meta['n_layers'], d_ff=meta['d_ff'])

    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.eval()

    # Normalise with this model's own stats
    f_mean = meta['f_mean']
    f_std  = meta['f_std']
    feats_norm = ((feats_n - f_mean) / f_std).astype(np.float32)

    # Build all val sequences in one shot using stride tricks (no Python loop).
    # seqs[i] = feats_norm[split + i - T : split + i]  for i in 0..n_val-1
    n_val = len(y_val)
    F     = feats_norm.shape[1]
    from numpy.lib.stride_tricks import as_strided

    # Window covering everything we need: rows [split-T .. split+n_val-1]
    window = np.ascontiguousarray(feats_norm[split - T : split + n_val])  # (T+n_val, F)
    row_bytes  = window.strides[0]   # = F * 4
    elem_bytes = window.strides[1]   # = 4
    # seqs[i, t, f] = window[i + t, f]  ← correct sliding window
    seqs = as_strided(window, shape=(n_val, T, F),
                      strides=(row_bytes, row_bytes, elem_bytes))
    seqs = np.ascontiguousarray(seqs, dtype=np.float32)  # materialise once

    all_preds = []
    batch = 512
    with torch.no_grad():
        for s in range(0, n_val, batch):
            xb = torch.from_numpy(seqs[s:s + batch])
            all_preds.append(model(xb).numpy())

    return np.clip(np.concatenate(all_preds), 0.5, 90.0)


def metrics(preds, y_val, peak_val):
    mask_pk  = peak_val == 1
    mask_off = peak_val == 0
    mae_all  = mean_absolute_error(y_val, preds)
    mae_pk   = mean_absolute_error(y_val[mask_pk],  preds[mask_pk])  if mask_pk.any()  else 0.0
    mae_off  = mean_absolute_error(y_val[mask_off], preds[mask_off]) if mask_off.any() else 0.0
    mean_pk  = float(y_val[mask_pk].mean())  if mask_pk.any()  else 1.0
    mean_off = float(y_val[mask_off].mean()) if mask_off.any() else 1.0
    corr_pk  = float(np.corrcoef(y_val[mask_pk], preds[mask_pk])[0, 1]) if mask_pk.sum() > 1 else 0.0
    return dict(mae_all=mae_all, mae_pk=mae_pk, mae_off=mae_off,
                mean_pk=mean_pk, mean_off=mean_off, corr_pk=corr_pk,
                rel_pk=mae_pk / mean_pk * 100)


def check(val, target, lower_is_better=True):
    ok = (val <= target) if lower_is_better else (val >= target)
    return 'PASS ✓' if ok else 'FAIL ✗'


def make_distribution_plot(results, y_val, peak_val):
    """Overlay actual vs predicted wait-time distributions."""
    mask_pk  = peak_val == 1
    mask_off = peak_val == 0

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0f0f1a')
    bins = np.linspace(0, 30, 60)
    colors_model = {'LightGBM': '#f39c12', 'LSTM': '#3498db', 'Transformer': '#e74c3c'}

    for ax, mask, title in zip(axes, [mask_pk, mask_off], ['Peak Hours', 'Off-Peak']):
        ax.set_facecolor('#1a1a2e')
        ax.hist(y_val[mask], bins=bins, alpha=0.5, color='white',
                label='Actual', density=True, histtype='stepfilled')
        for mname, preds in results.items():
            ax.hist(preds[mask], bins=bins, alpha=0.7,
                    color=colors_model.get(mname, 'grey'),
                    label=mname, density=True, histtype='step', linewidth=2)
        ax.set_title(title, color='white', fontsize=13)
        ax.set_xlabel('Wait time (min)', color='white')
        ax.set_ylabel('Density', color='white')
        ax.tick_params(colors='white')
        ax.legend(facecolor='#2a2a3e', edgecolor='none', labelcolor='white')
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)
        for sp in ['bottom', 'left']:
            ax.spines[sp].set_color('#555')

    plt.suptitle('Actual vs Predicted Wait-Time Distribution', color='white',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    out = os.path.join(RENDERS, 'distribution_comparison.png')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0f0f1a')
    plt.close()
    print(f"Distribution plot → {out}")


def main():
    # ── Load features ──────────────────────────────────────────────────────────
    features_path = os.path.join(_BASE, 'data', 'features.csv')
    df = pd.read_csv(features_path)

    feats_raw = df[FEATURE_COLS].values.astype(np.float32)
    y_all     = df[TARGET_COL].values.astype(np.float32)
    peak_all  = df[PEAK_COL].values.astype(np.float32)

    split     = int(len(df) * 0.8)
    X_val     = feats_raw[split:]
    y_val     = y_all[split:]
    peak_val  = peak_all[split:]
    hours_val = df['hour'].values.astype(np.float32)[split:]

    print(f"\nValidation set: {len(y_val):,} samples "
          f"({peak_val.sum():.0f} peak / {(1-peak_val).sum():.0f} off-peak)")

    # ── Run all models ─────────────────────────────────────────────────────────
    model_preds = {}

    print("\nEvaluating LightGBM...")
    model_preds['LightGBM'] = evaluate_lgbm(X_val, y_val, peak_val, hours_val)

    print("Evaluating LSTM...")
    model_preds['LSTM'] = evaluate_sequence_model('lstm', feats_raw, y_val, split)

    print("Evaluating Transformer...")
    model_preds['Transformer'] = evaluate_sequence_model('transformer', feats_raw, y_val, split)

    # ── Compute metrics ────────────────────────────────────────────────────────
    all_metrics = {name: metrics(preds, y_val, peak_val)
                   for name, preds in model_preds.items()}

    # ── Print comparison table ─────────────────────────────────────────────────
    header = f"\n{'='*72}\n  Model Comparison — Parking Wait-Time Prediction\n{'='*72}"
    print(header)
    print(f"  {'Model':<14} {'Peak MAE':>9} {'Off MAE':>9} {'Peak rel%':>10} "
          f"{'Peak corr':>10} {'Overall':>9}")
    print(f"  {'-'*66}")
    for name, m in all_metrics.items():
        print(f"  {name:<14} {m['mae_pk']:>9.2f} {m['mae_off']:>9.2f} "
              f"{m['rel_pk']:>9.1f}% {m['corr_pk']:>10.3f} {m['mae_all']:>9.2f}")

    # ── PASS / FAIL against targets ────────────────────────────────────────────
    print(f"\n{'='*72}\n  PASS / FAIL  (targets: peak MAE<{TARGETS['peak_mae']}, "
          f"off-peak MAE<{TARGETS['offpeak_mae']}, rel%<{TARGETS['peak_rel_pct']}, corr>{TARGETS['peak_corr']})\n{'='*72}")
    print(f"  {'Model':<14} {'Peak MAE':>14} {'Off-peak MAE':>14} "
          f"{'Peak rel%':>12} {'Peak corr':>12}")
    print(f"  {'-'*66}")
    for name, m in all_metrics.items():
        print(f"  {name:<14} "
              f"{check(m['mae_pk'],  TARGETS['peak_mae']):>14} "
              f"{check(m['mae_off'], TARGETS['offpeak_mae']):>14} "
              f"{check(m['rel_pk'],  TARGETS['peak_rel_pct']):>12} "
              f"{check(m['corr_pk'], TARGETS['peak_corr'], lower_is_better=False):>12}")
    print(f"{'='*72}\n")

    # ── Distribution plot ──────────────────────────────────────────────────────
    make_distribution_plot(model_preds, y_val, peak_val)

    # ── Simulation stats ───────────────────────────────────────────────────────
    parking_path = os.path.join(_BASE, 'data', 'parking_events_v3.csv')
    if os.path.exists(parking_path):
        pev = pd.read_csv(parking_path)
        print(f"Simulation stats (200-day dataset):")
        for peak in [0, 1]:
            sub = pev[pev.peak_hour == peak]
            t   = sub['time_to_park']
            lbl = 'PEAK   ' if peak else 'OFF-PEAK'
            print(f"  {lbl}: n={len(sub):6,}  mean={t.mean():5.1f}  "
                  f"p50={t.median():5.1f}  p75={t.quantile(.75):5.1f}  "
                  f"p90={t.quantile(.9):5.1f}  max={t.max():5.1f} min")

    print("\nDone. All renders saved to:", RENDERS)


if __name__ == '__main__':
    main()
