"""Generate all required plots from experiment.py JSON outputs.

Produces (in results/):
  - roc_curves.png          (ROC at 3 SNR conditions)
  - pd_vs_snr.png           (Pd vs SNR at Pfa=0.1)
  - window_size.png         (ED window size comparison)
  - noise_uncertainty.png   (±1 dB noise uncertainty)
  - benchmark_table.csv     (speed / accuracy table)
"""

import json, os, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, 'results')


def load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        print(f'Missing {path} — run experiment.py first'); return None
    return json.load(open(path))


# ── ROC curves ────────────────────────────────────────────────────────────────

def plot_roc():
    data = load('roc_curves.json')
    if not data: return
    snr_list = sorted(data.keys(), key=int)
    fig, axes = plt.subplots(1, len(snr_list), figsize=(5 * len(snr_list), 4), sharey=True)
    if len(snr_list) == 1: axes = [axes]

    method_style = {
        'ed':          ('-',  'tab:red',    'Energy Detection'),
        'connet':      ('--', 'tab:green',  'ConNet'),
        'small_connet':(':', 'tab:blue',   'SmallConNet'),
    }

    for ax, snr in zip(axes, snr_list):
        d = data[snr]
        for key, (ls, color, label) in method_style.items():
            if key not in d: continue
            fpr = np.array(d[key]['fpr'])
            tpr = np.array(d[key]['tpr'])
            idx = np.argsort(fpr)
            ax.plot(fpr[idx], tpr[idx], ls=ls, color=color, label=label, linewidth=1.5)
        ax.plot([0, 1], [0, 1], 'k:', alpha=0.3, linewidth=0.8)
        ax.set_xlabel('Pfa'); ax.set_title(f'SNR = {snr} dB')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    axes[0].set_ylabel('Pd')
    fig.suptitle('ROC Curves', fontsize=13)
    plt.tight_layout()
    out = os.path.join(RESULTS, 'roc_curves.png')
    plt.savefig(out, dpi=150); plt.close()
    print(f'Saved {out}')


# ── Pd vs SNR ─────────────────────────────────────────────────────────────────

def plot_pd_snr():
    data = load('pd_vs_snr.json')
    if not data: return
    snr = data['snr']

    method_style = {
        'ed':          ('-o', 'k',           'Energy Detection'),
        'connet':      ('-s', 'tab:blue',    'ConNet'),
        'small_connet':('-^', 'tab:orange',  'SmallConNet'),
    }

    plt.figure(figsize=(7, 4))
    for key, (fmt, color, label) in method_style.items():
        if key not in data: continue
        pd = [v if v is not None else np.nan for v in data[key]]
        plt.plot(snr, pd, fmt, color=color, label=label,
                 linewidth=1.5, markersize=4)

    plt.xlabel('SNR (dB)'); plt.ylabel('Pd')
    plt.title('Pd vs SNR (Pfa = 0.1, Rayleigh channel)')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.xlim(-20, 5); plt.ylim(0, 1)
    out = os.path.join(RESULTS, 'pd_vs_snr.png')
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()
    print(f'Saved {out}')


# ── Window size ───────────────────────────────────────────────────────────────

def plot_window():
    data = load('window_size.json')
    if not data: return
    ws = data['window_sizes']
    plt.figure(figsize=(5, 4))
    plt.plot(ws, data['ed'], '-o', color='k', label='Energy Detection', linewidth=1.5)
    if data['connet'][0] is not None:
        plt.axhline(data['connet'][0], ls='--', color='tab:blue',
                    label='ConNet (window-independent)', linewidth=1.5)
    plt.xlabel('Window Size N'); plt.ylabel('Pd')
    plt.title('Effect of Window Size (SNR = −10 dB, Pfa = 0.1)')
    plt.xticks(ws); plt.legend(); plt.grid(True, alpha=0.3)
    out = os.path.join(RESULTS, 'window_size.png')
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()
    print(f'Saved {out}')


# ── Noise uncertainty ─────────────────────────────────────────────────────────

def plot_noise_unc():
    data = load('noise_uncertainty.json')
    if not data: return

    labels, baseline_vals, unc_vals = [], [], []
    for key in ('ed', 'connet'):
        bk = f'{key}_baseline'; uk = f'{key}_uncertainty'
        if bk in data:
            name = {'ed': 'ED', 'connet': 'ConNet', 'small_connet': 'SmallConNet'}[key]
            labels.append(name)
            baseline_vals.append(data[bk])
            unc_vals.append(data.get(uk, data[bk]))

    x = np.arange(len(labels))
    w = 0.35
    plt.figure(figsize=(6, 4))
    plt.bar(x - w / 2, baseline_vals, w, label='No uncertainty', color='tab:blue', alpha=0.8)
    plt.bar(x + w / 2, unc_vals,      w, label='±1 dB uncertainty', color='tab:orange', alpha=0.8)
    plt.xticks(x, labels)
    plt.ylabel('Pd'); plt.ylim(0, 1.05)
    plt.title('Noise Uncertainty Effect (SNR = −5 dB, Pfa = 0.1)')
    plt.legend(); plt.grid(axis='y', alpha=0.3)
    out = os.path.join(RESULTS, 'noise_uncertainty.png')
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()
    print(f'Saved {out}')


# ── Benchmark table ───────────────────────────────────────────────────────────

def print_benchmark():
    data = load('benchmark.json')
    pd_data = load('pd_vs_snr.json')
    if not data: return

    rows = []
    snr_idx = {}
    if pd_data:
        snr_list = pd_data['snr']
        snr_idx = {s: i for i, s in enumerate(snr_list)}

    def get_pd(name, snr=0):
        if pd_data and name in pd_data:
            idx = snr_idx.get(snr)
            if idx is not None:
                v = pd_data[name][idx]
                return f'{v:.3f}' if v is not None else '-'
        return '-'

    for name, info in data.items():
        label = {'ed': 'Energy Detection', 'connet': 'ConNet',
                 'small_connet': 'SmallConNet'}.get(name, name)
        rows.append([label, f"{info['params']:,}", f"{info['ms_per_sample']:.4f}",
                     get_pd(name, snr=0), get_pd(name, snr=-10)])

    header = ['Method', 'Params', 'ms/sample', 'Pd@SNR=0dB', 'Pd@SNR=-10dB']
    print('\n-- Benchmark Table --')
    col_w = [max(len(h), max(len(r[i]) for r in rows)) + 2 for i, h in enumerate(header)]
    fmt = ''.join(f'{{:<{w}}}' for w in col_w)
    print(fmt.format(*header))
    print('-' * sum(col_w))
    for r in rows:
        print(fmt.format(*r))

    out = os.path.join(RESULTS, 'benchmark_table.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f'Saved {out}')


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    plot_roc()
    plot_pd_snr()
    plot_window()
    plot_noise_unc()
    print_benchmark()
    print('\nAll plots saved to', RESULTS)
