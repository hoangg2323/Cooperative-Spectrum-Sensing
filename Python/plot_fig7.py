"""Reproduce paper Figure 7: Pd and Pf vs SNR for QPSK and 8PSK separately.

In features.m, odd indices (i=1,3,5,...) → QPSK, even indices (i=2,4,6,...) → 8PSK.
Signal1_i = H1 (signal present), Signal0_i = H0 (noise only).
"""

import os, glob as glob_mod
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat

from ConNet import ConNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(ROOT, 'MATLAB', 'dataset')
RESULTS = os.path.join(ROOT, 'results')
SNR_VALS = list(range(-20, 6))
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.mdl')


def load_snr_by_mod(snr: int):
    """Return (qpsk_h1, qpsk_h0, psk8_h1, psk8_h0) as float32 (N,64,4) arrays."""
    def read_files(folder, tag, indices):
        feats = []
        for i in indices:
            p = os.path.join(DATASET, folder, f'SNR_{snr}_{tag}_{i}.mat')
            if os.path.exists(p):
                feats.append(loadmat(p)['feature'].astype(np.float32))
        return np.array(feats, np.float32) if feats else np.empty((0, 64, 4), np.float32)

    # Discover available indices from signal1 folder
    all_h1 = sorted(glob_mod.glob(os.path.join(DATASET, 'signal1', f'SNR_{snr}_Signal1_*.mat')))
    indices = []
    for p in all_h1:
        base = os.path.basename(p)
        idx = int(base.rsplit('_', 1)[-1].replace('.mat', ''))
        indices.append(idx)

    odd  = [i for i in indices if i % 2 == 1]  # QPSK
    even = [i for i in indices if i % 2 == 0]  # 8PSK

    return (read_files('signal1', 'Signal1', odd),
            read_files('signal0', 'Signal0', odd),
            read_files('signal1', 'Signal1', even),
            read_files('signal0', 'Signal0', even))


def predict(model, feats, device):
    """Return predicted labels (0 or 1) for each sample."""
    if len(feats) == 0:
        return np.array([], dtype=np.int64)
    x = torch.from_numpy(feats).unsqueeze(1).to(device)
    x = torch.log1p(x)
    x = (x - x.mean(dim=(2, 3), keepdim=True)) / (x.std(dim=(2, 3), keepdim=True) + 1e-8)
    model.eval()
    with torch.no_grad():
        out = model(x)
        return out.argmax(dim=1).cpu().numpy()


def main():
    os.makedirs(RESULTS, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    net = ConNet()
    net.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    net = net.to(device).eval()
    print('Model loaded.')

    pd_qpsk, pd_8psk = [], []
    pf_qpsk, pf_8psk = [], []

    for snr in SNR_VALS:
        q1, q0, p1, p0 = load_snr_by_mod(snr)

        # QPSK
        if len(q1) > 0:
            pd_qpsk.append(np.mean(predict(net, q1, device) == 1))
        else:
            pd_qpsk.append(np.nan)

        if len(q0) > 0:
            pf_qpsk.append(np.mean(predict(net, q0, device) == 1))
        else:
            pf_qpsk.append(np.nan)

        # 8PSK
        if len(p1) > 0:
            pd_8psk.append(np.mean(predict(net, p1, device) == 1))
        else:
            pd_8psk.append(np.nan)

        if len(p0) > 0:
            pf_8psk.append(np.mean(predict(net, p0, device) == 1))
        else:
            pf_8psk.append(np.nan)

        print(f'SNR={snr:+3d} | Pd QPSK={pd_qpsk[-1]:.3f} 8PSK={pd_8psk[-1]:.3f} '
              f'| Pf QPSK={pf_qpsk[-1]:.3f} 8PSK={pf_8psk[-1]:.3f}')

    snr = np.array(SNR_VALS)
    pd_q = np.array(pd_qpsk) * 100
    pd_p = np.array(pd_8psk) * 100
    pf_q = np.array(pf_qpsk) * 100
    pf_p = np.array(pf_8psk) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Pd vs SNR
    ax1.plot(snr, pd_q, '-o', color='tab:blue',  label='QPSK',  linewidth=2, markersize=4)
    ax1.plot(snr, pd_p, '-s', color='tab:orange', label='8PSK', linewidth=2, markersize=4)
    ax1.set_xlabel('SNR (dB)', fontsize=12)
    ax1.set_ylabel('Probability of Detection (%)', fontsize=12)
    ax1.set_title('Probability of Detection vs SNR', fontsize=13)
    ax1.set_xlim(-20, 5)
    ax1.set_ylim(0, 105)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Right: Pf vs SNR
    ax2.plot(snr, pf_q, '-o', color='tab:blue',  label='QPSK',  linewidth=2, markersize=4)
    ax2.plot(snr, pf_p, '-s', color='tab:orange', label='8PSK', linewidth=2, markersize=4)
    ax2.set_xlabel('SNR (dB)', fontsize=12)
    ax2.set_ylabel('Probability of False Alarm (%)', fontsize=12)
    ax2.set_title('Probability of False Alarm vs SNR', fontsize=13)
    ax2.set_xlim(-20, 5)
    ax2.set_ylim(0, 105)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.suptitle('Figure 7: ConNet — QPSK vs 8PSK', fontsize=14)
    plt.tight_layout()
    out = os.path.join(RESULTS, 'fig7_pd_pf_qpsk_8psk.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f'\nSaved: {out}')


if __name__ == '__main__':
    main()
