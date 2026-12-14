"""Reproducible, trial-grouped cooperative sensing simulation.

Features have layout E, Welch PSD, and two cyclic-autocorrelation spectra.
The CS estimates are Python approximations, so retrain SmallConNet here.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import welch

ROOT = Path(__file__).resolve().parent / 'cooperative_data'
SNRS = (-20, -15, -10, -5, 0, 5)
MAX_USERS = 8
PROFILES = {
    'smoke': {'snrs': (-10,), 'train': 4, 'cal': 8, 'test': 8},
    'quick': {'snrs': SNRS, 'train': 40, 'cal': 100, 'test': 100},
    'full': {'snrs': SNRS, 'train': 1000, 'cal': 1000, 'test': 1000},
}

def source_waveform(rng: np.random.Generator, modulation: int) -> np.ndarray:
    """Unit-power QPSK/8PSK, 8 samples/symbol, smoothed pulses."""
    phase = rng.integers(0, modulation, 160) * (2 * np.pi / modulation)
    samples = np.repeat(np.exp(1j * phase), 8)
    pulse = np.array([1, 2, 3, 4, 3, 2, 1], dtype=np.float64)
    pulse /= pulse.sum()
    waveform = np.convolve(samples, pulse, mode='same')
    return waveform / np.sqrt(np.mean(np.abs(waveform) ** 2))

def receiver_signal(source: np.ndarray, snr: int, rng: np.random.Generator) -> np.ndarray:
    """Independent two-path block Rayleigh channel and real AWGN."""
    h = (rng.standard_normal(2) + 1j * rng.standard_normal(2)) / np.sqrt(2)
    faded = (h[0] * source + 0.35 * h[1] * np.r_[np.zeros(2), source[:-2]])
    faded /= np.sqrt(1 + 0.35**2)
    noise_std = np.sqrt(0.5 / 10 ** (snr / 10))
    return (faded.real + rng.normal(0, noise_std, source.size)).astype(np.float64)

def energy_feature(y: np.ndarray) -> np.ndarray:
    """Block energies: the only feature Energy Detection needs."""
    return np.mean(y.reshape(64, 20) ** 2, axis=1)

def observation_features(y: np.ndarray) -> np.ndarray:
    """Compute all 64x4 features from one 1280-sample observation."""
    if y.shape != (1280,):
        raise ValueError('Expected 1280 received samples')
    energy = energy_feature(y)
    z = (y - y.mean()) / (y.std() + 1e-8)
    _, psd = welch(z, fs=100, window='hann', nperseg=126, noverlap=63, nfft=126)
    cyclic0 = np.abs(np.fft.rfft(z * z))[1:641].reshape(64, 10).max(axis=1) / len(z)
    cyclic1 = np.abs(np.fft.rfft(z[:-1] * z[1:], n=len(z)))[1:641].reshape(64, 10).max(axis=1) / len(z)
    feat = np.column_stack((energy, psd * 100, cyclic0, cyclic1)).astype(np.float32)
    if feat.shape != (64, 4) or not np.isfinite(feat).all():
        raise ValueError('Invalid cooperative features')
    return feat

def make_split(snr: int, n: int, users: int, include_h1: bool,
               first_id: int, rng: np.random.Generator) -> dict:
    h0 = np.empty((n, users, 64, 4), dtype=np.float32)
    h1 = np.empty_like(h0) if include_h1 else np.empty((0, users, 64, 4), dtype=np.float32)
    feature_seconds = 0.0
    noise_std = np.sqrt(0.5 / 10 ** (snr / 10))
    for trial in range(n):
        source = source_waveform(rng, 4 if trial % 2 == 0 else 8)
        for user in range(users):
            noise = rng.normal(0, noise_std, source.size)
            start = time.perf_counter()
            h0[trial, user] = observation_features(noise)
            feature_seconds += time.perf_counter() - start
            if include_h1:
                received = receiver_signal(source, snr, rng)
                start = time.perf_counter()
                h1[trial, user] = observation_features(received)
                feature_seconds += time.perf_counter() - start
    return {'h0': h0, 'h1': h1,
            'trial_ids': np.arange(first_id, first_id + n, dtype=np.int32),
            'feature_seconds': np.array(feature_seconds)}

def generate(profile: str = 'full', seed: int = 2026, overwrite: bool = False) -> Path:
    config = PROFILES[profile]
    folder = ROOT / profile
    folder.mkdir(parents=True, exist_ok=True)
    expected = [folder / f'snr_{snr}' / f'{split}.npz'
                for snr in config['snrs'] for split in ('train', 'cal', 'test')]
    if not overwrite and any(path.exists() for path in expected) and not all(path.exists() for path in expected):
        raise RuntimeError('Incomplete cooperative dataset; rerun with --regenerate-data')
    rng = np.random.default_rng(seed)
    for snr in config['snrs']:
        snr_dir = folder / f'snr_{snr}'
        snr_dir.mkdir(exist_ok=True)
        first_id = 1
        for split, users, include_h1 in (('train', 1, True), ('cal', MAX_USERS, False),
                                          ('test', MAX_USERS, True)):
            path = snr_dir / f'{split}.npz'
            n = config[split]
            # Reuse only a complete profile; partial profiles are rejected above.
            if path.exists() and not overwrite:
                first_id += n
                continue
            print(f'Generate {profile} SNR={snr:+d} {split}: {n} trials, {users} users', flush=True)
            np.savez_compressed(path, **make_split(snr, n, users, include_h1, first_id, rng))
            first_id += n
    metadata = {'profile': profile, 'snrs': list(config['snrs']),
                'train_per_class': config['train'], 'cal_h0': config['cal'],
                'test_per_class': config['test'], 'max_users': MAX_USERS, 'seed': seed,
                'feature_layout': ['energy', 'welch_psd', 'cyclic_lag0', 'cyclic_lag1'],
                'signal': 'QPSK/8PSK shared within H1 trial; independent two-path Rayleigh and AWGN'}
    (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return folder

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=PROFILES, default='full')
    parser.add_argument('--regenerate', action='store_true')
    args = parser.parse_args()
    generate(args.profile, overwrite=args.regenerate)
