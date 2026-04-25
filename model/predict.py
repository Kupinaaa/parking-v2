#!/usr/bin/env python3
"""
ParkingPredictor — unified inference interface for all three trained models.

Usage:
    from model.predict import ParkingPredictor
    predictor = ParkingPredictor(model='lgbm')   # or 'lstm' / 'transformer'
    minutes = predictor.predict(event_log_df)     # DataFrame of recent events
"""
import os, sys, pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.feature_engineer import FEATURE_COLS, engineer_features

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ParkingPredictor:
    """
    Load a trained model and predict wait time (minutes) for the next arriving car.

    Parameters
    ----------
    model : str
        One of 'lgbm', 'lstm', 'transformer'
    """

    def __init__(self, model: str = 'lgbm'):
        self.model_name = model
        self._model = None
        self._meta  = None
        self._T     = None
        self._load(model)

    def _load(self, name):
        if name == 'lgbm':
            path = os.path.join(_BASE, 'model', 'lgbm_model.pkl')
            with open(path, 'rb') as f:
                self._model = pickle.load(f)

        elif name in ('lstm', 'transformer'):
            import torch
            meta_path  = os.path.join(_BASE, 'model', f'{name}_meta.pkl')
            model_path = os.path.join(_BASE, 'model', f'{name}_model.pt')
            with open(meta_path, 'rb') as f:
                self._meta = pickle.load(f)
            self._T = self._meta['T']

            if name == 'lstm':
                from model.train_lstm import ParkingLSTM
                m = ParkingLSTM(
                    input_size=len(FEATURE_COLS),
                    hidden=self._meta['hidden'],
                    n_layers=self._meta['n_layers'],
                )
            else:
                from model.train_transformer import ParkingTransformer
                m = ParkingTransformer(
                    input_size=len(FEATURE_COLS),
                    d_model=self._meta['d_model'],
                    n_heads=self._meta['n_heads'],
                    n_layers=self._meta['n_layers'],
                    d_ff=self._meta['d_ff'],
                )
            device = 'mps' if torch.backends.mps.is_available() else 'cpu'
            m.load_state_dict(torch.load(model_path, map_location=device))
            m.eval()
            m.to(device)
            self._model  = m
            self._device = device
        else:
            raise ValueError(f"Unknown model: {name}. Choose 'lgbm', 'lstm', or 'transformer'.")

        print(f"Loaded {name} model.")

    def predict(self, event_log_df: pd.DataFrame) -> float:
        """
        Predict the wait time (minutes) for the next car arriving NOW,
        given a DataFrame of recent events (from EventLogger.to_dataframe()).

        Returns a float: predicted minutes to park.
        """
        features_df = engineer_features(event_log_df)
        if len(features_df) == 0:
            return 1.0  # no history → assume fast park

        if self.model_name == 'lgbm':
            X = features_df[FEATURE_COLS].values[-1:].astype(np.float32)
            pred = float(np.clip(self._model.predict(X)[0], 0.5, 90.0))

        else:
            import torch
            T = self._T
            feats = features_df[FEATURE_COLS].values.astype(np.float32)
            f_mean = self._meta['f_mean']
            f_std  = self._meta['f_std']
            feats_n = (feats - f_mean) / f_std

            if len(feats_n) < T:
                # Pad with zeros at the start
                pad = np.zeros((T - len(feats_n), feats_n.shape[1]), dtype=np.float32)
                feats_n = np.vstack([pad, feats_n])

            seq = torch.tensor(feats_n[-T:][np.newaxis], dtype=torch.float32).to(self._device)
            with torch.no_grad():
                pred = float(np.clip(self._model(seq).cpu().numpy()[0], 0.5, 90.0))

        return round(pred, 2)

    def predict_batch(self, features_df: pd.DataFrame) -> np.ndarray:
        """
        Batch predict from an already-engineered features DataFrame.
        One prediction per row (flat, not sequence).
        For sequence models, uses a sliding window.
        """
        if self.model_name == 'lgbm':
            X = features_df[FEATURE_COLS].values.astype(np.float32)
            return np.clip(self._model.predict(X), 0.5, 90.0)

        import torch
        T = self._T
        feats   = features_df[FEATURE_COLS].values.astype(np.float32)
        f_mean  = self._meta['f_mean']
        f_std   = self._meta['f_std']
        feats_n = (feats - f_mean) / f_std

        seqs, valid_idx = [], []
        for i in range(len(feats_n)):
            if i < T:
                pad = np.zeros((T - i, feats_n.shape[1]), dtype=np.float32)
                seq = np.vstack([pad, feats_n[:i + 1]]) if i > 0 else np.vstack([pad, feats_n[i:i+1]])
            else:
                seq = feats_n[i - T:i]
            seqs.append(seq)
            valid_idx.append(i)

        X_tensor = torch.tensor(np.array(seqs), dtype=torch.float32)
        preds = []
        bs = 512
        self._model.eval()
        with torch.no_grad():
            for start in range(0, len(X_tensor), bs):
                xb = X_tensor[start:start + bs].to(self._device)
                preds.append(self._model(xb).cpu().numpy())
        return np.clip(np.concatenate(preds), 0.5, 90.0)
