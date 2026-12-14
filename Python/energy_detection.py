"""Energy Detection baseline for spectrum sensing."""

import numpy as np


class EnergyDetector:

    def __init__(self, n_segments: int = 64, noise_uncertainty_db: float = 0.0):
        """
        n_segments: number of feature rows to use (1..64, using first n_segments
                    rows of the energy feature column as the test statistic).
        noise_uncertainty_db: simulate noise power uncertainty for threshold shift.
        """
        self.n_segments = n_segments
        self.noise_uncertainty_db = noise_uncertainty_db
        self._energies_h0 = None
        self._energies_h1 = None

    def _compute_energy(self, feat: np.ndarray) -> np.ndarray:
        """feat: (N, 64, 4) or (N, 64) → mean energy over first n_segments rows."""
        if feat.ndim == 3:
            e = feat[:, :, 0]          # (N, 64) energy feature column
        else:
            e = feat                   # (N, 64) already
        n = min(self.n_segments, e.shape[1])
        energy = np.mean(e[:, :n], axis=1)   # (N,)
        if self.noise_uncertainty_db > 0:
            factor = 10 ** (self.noise_uncertainty_db / 10)
            rng = np.random.default_rng(0)
            energy = energy * rng.uniform(1.0 / factor, factor, size=energy.shape)
        return energy

    def fit(self, feat_h0: np.ndarray, feat_h1: np.ndarray):
        """Compute energy statistics from feature arrays."""
        self._energies_h0 = self._compute_energy(feat_h0)
        self._energies_h1 = self._compute_energy(feat_h1)

    def detect_at_pfa(self, pfa: float = 0.1) -> float:
        """Return Pd at given Pfa."""
        thresh = np.percentile(self._energies_h0, (1 - pfa) * 100)
        return float(np.mean(self._energies_h1 > thresh))

    def roc_curve(self, n_thresh: int = 500) -> tuple:
        """Return (fpr, tpr) arrays sweeping thresholds."""
        all_e = np.concatenate([self._energies_h0, self._energies_h1])
        thresholds = np.linspace(all_e.min() * 0.99, all_e.max() * 1.01, n_thresh)
        fprs = np.array([np.mean(self._energies_h0 > t) for t in thresholds])
        tprs = np.array([np.mean(self._energies_h1 > t) for t in thresholds])
        return fprs, tprs
