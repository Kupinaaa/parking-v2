"""Shared dataset utilities for sequence models."""
import numpy as np
import torch
from torch.utils.data import Dataset


class LazySeqDataset(Dataset):
    """
    Sliding-window sequence dataset that builds windows on the fly.

    Sequences are never all materialised at once — only one window of shape
    (T, F) is created per __getitem__ call. This keeps peak RAM at O(N*F)
    rather than O(N*T*F), which matters for large T on a laptop.

    Parameters
    ----------
    feats_n : np.ndarray, shape (N, F)
        Pre-normalised feature matrix.
    targets : np.ndarray, shape (N,)
        Target values (time-to-park in minutes).
    peaks : np.ndarray, shape (N,)
        Binary peak-hour flag (used for evaluation only).
    hours : np.ndarray, shape (N,)
        Hour of day (used for evaluation only).
    T : int
        Lookback window length.
    """

    def __init__(self, feats_n: np.ndarray, targets: np.ndarray,
                 peaks: np.ndarray, hours: np.ndarray, T: int):
        self.feats_n = feats_n
        self.targets = targets
        self.peaks = peaks
        self.hours = hours
        self.T = T
        self.N = len(targets)

    def __len__(self):
        return max(0, self.N - self.T)

    def __getitem__(self, i):
        idx = i + self.T
        seq = self.feats_n[i:idx]   # view, not a copy
        return (
            torch.from_numpy(seq.copy()),
            torch.tensor(self.targets[idx], dtype=torch.float32),
        )

    def get_labels(self):
        """Return (targets, peaks, hours) aligned with __getitem__ indices."""
        return self.targets[self.T:], self.peaks[self.T:], self.hours[self.T:]
