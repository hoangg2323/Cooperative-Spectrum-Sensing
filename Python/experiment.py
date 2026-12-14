"""Experiment runner: ConNet vs SmallConNet vs Energy Detection.

Run after training:
    python Python/Train_CovNet.py
    python Python/Train_SmallConNet.py
Then:
    python experiment.py
"""

import json, os, sys, time, glob as glob_mod
import numpy as np
import torch
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ConNet import ConNet
from models.small_connet import SmallConNet
from energy_detection import EnergyDetector

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET  = os.path.join(ROOT, 'MATLAB', 'dataset')
RESULTS  = os.path.join(ROOT, 'results')
SNR_VALS = list(range(-20, 6))
PFA      = 0.1


# ── data loading ─────────────────────────────────────────────────────────────

def load_snr(snr: int) -> tuple:
    """Return (feat_h1, feat_h0) as float32 arrays (N, 64, 4)."""
    h1 = sorted(glob_mod.glob(os.path.join(DATASET, 'signal1', f'SNR_{snr}_Signal1_*.mat')))
    h0 = sorted(glob_mod.glob(os.path.join(DATASET, 'signal0', f'SNR_{snr}_Signal0_*.mat')))

    def read(files):
        feats = []
        for f in files:
            d = loadmat(f)
            feats.append(d['feature'].astype(np.float32))   # (64, 4)
        return np.array(feats, np.float32)                   # (N, 64, 4)

    return read(h1), read(h0)


# ── DL helpers ────────────────────────────────────────────────────────────────

def normalize(x: torch.Tensor) -> torch.Tensor:
    """Apply same log1p + per-sample z-score as SignalDataLoader."""
    x = torch.log1p(x)
    m = x.mean(dim=(2, 3), keepdim=True)
    s = x.std(dim=(2, 3), keepdim=True) + 1e-8
    return (x - m) / s


def scores(model, feats, device):
    x = torch.from_numpy(feats).unsqueeze(1).to(device)
    x = normalize(x)
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(x), 1)[:, 1].cpu().numpy()


def roc(s0, s1, n=500):
    lo = min(s0.min(), s1.min()) * 0.99
    hi = max(s0.max(), s1.max()) * 1.01
    T = np.linspace(lo, hi, n)
    return (np.array([np.mean(s0 > t) for t in T]),
            np.array([np.mean(s1 > t) for t in T]))


def pd_at(fprs, tprs, pfa=PFA):
    return float(tprs[int(np.argmin(np.abs(fprs - pfa)))])


# ── model loading ─────────────────────────────────────────────────────────────

def load_model(name, device):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'model.mdl' if name == 'connet' else 'model_small.mdl')
    if not os.path.exists(path):
        raise FileNotFoundError(f'Missing {path} — run training first')
    net = ConNet() if name == 'connet' else SmallConNet()
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return net.to(device).eval()


# ── experiments ───────────────────────────────────────────────────────────────

def exp_pd_vs_snr(models, device):
    print('\n[1/4] Pd vs SNR...')
    res = {n: [] for n in models}
    res['ed'] = []
    res['snr'] = SNR_VALS
    for snr in SNR_VALS:
        f1, f0 = load_snr(snr)
        if not len(f1) or not len(f0):
            for n in models: res[n].append(None)
            res['ed'].append(None); continue

        ed = EnergyDetector(64); ed.fit(f0, f1)
        res['ed'].append(ed.detect_at_pfa(PFA))

        for n, m in models.items():
            fprs, tprs = roc(scores(m, f0, device), scores(m, f1, device))
            res[n].append(pd_at(fprs, tprs))

        print(f'  SNR={snr:+3d} | ED={res["ed"][-1]:.3f}' +
              ''.join(f' | {n}={res[n][-1]:.3f}' for n in models))
    return res


def exp_roc(models, device, snr_list=(-10, -5, 0)):
    print(f'\n[2/4] ROC curves at SNR={snr_list}...')
    res = {}
    for snr in snr_list:
        f1, f0 = load_snr(snr)
        k = str(snr); res[k] = {}
        ed = EnergyDetector(64); ed.fit(f0, f1)
        fprs, tprs = ed.roc_curve()
        res[k]['ed'] = {'fpr': fprs.tolist(), 'tpr': tprs.tolist()}
        for n, m in models.items():
            fprs, tprs = roc(scores(m, f0, device), scores(m, f1, device))
            res[k][n] = {'fpr': fprs.tolist(), 'tpr': tprs.tolist()}
        print(f'  SNR={snr:+3d} done')
    return res


def exp_window(models, device, snr=-10):
    """Compare ED at different n_segments (16, 32, 64) vs ConNet at fixed SNR."""
    print(f'\n[3/4] Window size at SNR={snr}...')
    f1, f0 = load_snr(snr)
    connet_pd = None
    if 'connet' in models:
        fprs, tprs = roc(scores(models['connet'], f0, device),
                         scores(models['connet'], f1, device))
        connet_pd = pd_at(fprs, tprs)
    res = {'window_sizes': [], 'ed': [], 'connet': []}
    for ws in (16, 32, 64):
        ed = EnergyDetector(ws); ed.fit(f0, f1)
        pd_ed = ed.detect_at_pfa(PFA)
        res['window_sizes'].append(ws)
        res['ed'].append(pd_ed)
        res['connet'].append(connet_pd)
        print(f'  N={ws}: ED={pd_ed:.3f}  ConNet={connet_pd:.3f}')
    return res


def exp_noise_unc(models, device, snr=-5):
    """Show effect of ±1 dB noise uncertainty on ED vs DL models."""
    print(f'\n[4/4] Noise uncertainty +/-1 dB at SNR={snr}...')
    f1, f0 = load_snr(snr)
    res = {}
    ed0 = EnergyDetector(64, 0.0); ed0.fit(f0, f1); res['ed_baseline'] = ed0.detect_at_pfa(PFA)
    ed1 = EnergyDetector(64, 1.0); ed1.fit(f0, f1); res['ed_uncertainty'] = ed1.detect_at_pfa(PFA)
    rng = np.random.default_rng(42)
    for n, m in models.items():
        fprs, tprs = roc(scores(m, f0, device), scores(m, f1, device))
        res[f'{n}_baseline'] = pd_at(fprs, tprs)
        # perturb features by ±10% (≈±1 dB amplitude uncertainty)
        sf1 = (1 + rng.uniform(-0.1, 0.1, f1.shape)).astype(np.float32)
        sf0 = (1 + rng.uniform(-0.1, 0.1, f0.shape)).astype(np.float32)
        fprs, tprs = roc(scores(m, f0 * sf0, device), scores(m, f1 * sf1, device))
        res[f'{n}_uncertainty'] = pd_at(fprs, tprs)
    print(' ', {k: f'{v:.3f}' for k, v in res.items()})
    return res


def exp_benchmark(models, device, n=1000):
    print('\n[Benchmark] Inference time...')
    f1, _ = load_snr(0)
    sample = f1[:1]
    res = {}
    for name, m in models.items():
        x = torch.from_numpy(sample).unsqueeze(1).to(device)
        for _ in range(20):
            with torch.no_grad(): m(x)
        t0 = time.perf_counter()
        for _ in range(n):
            with torch.no_grad(): m(x)
        ms = (time.perf_counter() - t0) / n * 1000
        params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        res[name] = {'params': params, 'ms_per_sample': round(ms, 4)}
        print(f'  {name:<15}: {params:>7,} params  {ms:.4f} ms')
    dummy = np.random.randn(64).astype(np.float32)[None, :]
    t0 = time.perf_counter()
    for _ in range(n): np.mean(dummy)
    ms_ed = (time.perf_counter() - t0) / n * 1000
    res['ed'] = {'params': 0, 'ms_per_sample': round(ms_ed, 6)}
    print(f'  {"ed":<15}: {0:>7,} params  {ms_ed:.6f} ms')
    return res


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    models = {}
    for name in ('connet', 'small_connet'):
        try:
            models[name] = load_model(name, device)
            p = sum(x.numel() for x in models[name].parameters() if x.requires_grad)
            print(f'Loaded {name}: {p:,} params')
        except FileNotFoundError as e:
            print(f'WARNING: {e}')

    if not models:
        print('ERROR: no models found. Train first.'); return

    def save(name, obj):
        p = os.path.join(RESULTS, name)
        json.dump(obj, open(p, 'w'), indent=2)
        print(f'  Saved: {p}')

    save('pd_vs_snr.json',        exp_pd_vs_snr(models, device))
    save('roc_curves.json',       exp_roc(models, device))
    save('window_size.json',      exp_window(models, device))
    save('noise_uncertainty.json', exp_noise_unc(models, device))
    save('benchmark.json',        exp_benchmark(models, device))
    print(f'\nDone. Results in {RESULTS}')


if __name__ == '__main__':
    main()
