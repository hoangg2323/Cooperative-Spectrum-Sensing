"""Plots and trade-off table for the cooperative sensing experiment."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results' / 'cooperative'
COLORS = {'ed': 'tab:blue', 'dl': 'tab:orange'}
RULES = ('or', 'and', 'majority', 'average')

def lookup(rows, snr, k, detector, fusion):
    return next(r for r in rows if r['snr']==snr and r['k']==k
                and r['detector']==detector and r['fusion']==fusion)

def valid_pd(row):
    return row['pd'] if row['pfa_comparable'] else np.nan

def save(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / name, dpi=170)
    plt.close(fig)

def plot_roc(data, folder):
    curves = data['roc_at_minus10db']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    selected = ((1, 'average', 'K=1'), (4, 'majority', 'K=4 Majority'),
                (8, 'majority', 'K=8 Majority'), (4, 'average', 'K=4 Average'),
                (8, 'average', 'K=8 Average'))
    for ax, detector in zip(axes, ('ed', 'dl')):
        for k, rule, label in selected:
            d = curves[f'{detector}_k{k}_{rule}']
            order = np.argsort(d['pfa'])
            ax.plot(np.array(d['pfa'])[order], np.array(d['pd'])[order],
                    label=label, linewidth=1.6)
        ax.plot([0,1],[0,1], ':', color='gray')
        ax.set(title=f'{detector.upper()} at SNR = -10 dB', xlabel='Global Pfa',
               xlim=(0,1), ylim=(0,1))
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Pd')
    save(fig, folder, 'roc_single_vs_cooperative.png')

def plot_pd_snr(rows, folder):
    snrs = sorted(set(r['snr'] for r in rows))
    selected = ((1,'average','K=1'), (4,'majority','K=4 Majority'),
                (8,'majority','K=8 Majority'), (8,'average','K=8 Average'))
    fig, axes = plt.subplots(1,2,figsize=(11,4.2),sharey=True)
    for ax, detector in zip(axes, ('ed','dl')):
        for k, rule, label in selected:
            values = [valid_pd(lookup(rows,s,k,detector,rule)) for s in snrs]
            ax.plot(snrs,values,marker='o',label=label)
        ax.set(title=detector.upper(),xlabel='SNR (dB)',ylim=(0,1.02))
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Pd at test global Pfa near 0.1')
    fig.suptitle('Points with |Pfa - 0.1| > 0.03 are omitted')
    save(fig, folder, 'pd_vs_snr_fixed_global_pfa.png')

def plot_pd_k(rows, folder):
    snr = -10
    fig, axes = plt.subplots(1,2,figsize=(11,4.2),sharey=True)
    for ax, detector in zip(axes,('ed','dl')):
        for rule in RULES:
            values = [valid_pd(lookup(rows,snr,k,detector,rule)) for k in (1,2,4,8)]
            ax.plot((1,2,4,8),values,marker='o',label=rule.title())
        ax.set(title=f'{detector.upper()}, SNR={snr} dB',xlabel='Number of users K',
               xticks=(1,2,4,8),ylim=(0,1.02))
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Pd at test global Pfa near 0.1')
    save(fig,folder,'pd_vs_number_of_users.png')

def plot_fusion(rows,folder):
    fig, axes = plt.subplots(1,2,figsize=(11,4.2),sharey=True)
    for ax,k in zip(axes,(4,8)):
        for detector in ('ed','dl'):
            vals = [valid_pd(lookup(rows,-10,k,detector,rule)) for rule in RULES]
            ax.plot(RULES,vals,marker='o',color=COLORS[detector],label=detector.upper())
        ax.set(title=f'K={k}, SNR=-10 dB',ylim=(0,1.02),xlabel='Fusion rule')
        ax.grid(alpha=.25)
        ax.legend()
    axes[0].set_ylabel('Pd at comparable global Pfa')
    save(fig,folder,'or_and_majority_soft_comparison.png')

def plot_ed_dl(rows,folder):
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),sharey=True)
    for ax,rule in zip(axes,('majority','average')):
        for detector in ('ed','dl'):
            vals=[valid_pd(lookup(rows,-10,k,detector,rule)) for k in (1,2,4,8)]
            ax.plot((1,2,4,8),vals,marker='o',label=detector.upper(),
                    color=COLORS[detector])
        ax.set(title=rule.title(),xlabel='Number of users K',xticks=(1,2,4,8),
               ylim=(0,1.02))
        ax.grid(alpha=.25)
        ax.legend()
    axes[0].set_ylabel('Pd at comparable global Pfa, SNR=-10 dB')
    save(fig,folder,'cooperative_ed_vs_dl.png')

def plot_reporting(rows,folder):
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharex=True,sharey='row')
    for col,detector in enumerate(('ed','dl')):
        for rule in ('or','and','majority'):
            subset=sorted((r for r in rows if r['k']==8 and r['detector']==detector
                           and r['fusion']==rule),key=lambda r:r['pe'])
            pe=[r['pe'] for r in subset]
            axes[0,col].plot(pe,[r['pd'] for r in subset],marker='o',label=rule.title())
            axes[1,col].plot(pe,[r['pfa'] for r in subset],marker='o',label=rule.title())
        axes[1,col].axhline(.1,color='black',ls=':',label='Pfa target')
        pe_grid=np.linspace(0,.1,21)
        axes[1,col].plot(pe_grid,1-(1-pe_grid)**8,color='gray',ls='--',
                         label='OR floor 1-(1-pe)^8')
        axes[1,col].legend(fontsize=8)
        axes[0,col].set(title=f'{detector.upper()}, K=8, SNR=-10 dB',ylim=(0,1.02))
        axes[1,col].set(xlabel='Bit-flip probability pe',ylim=(0,1.02))
        axes[0,col].legend(fontsize=8)
        axes[1,col].grid(alpha=.25)
        axes[0,col].grid(alpha=.25)
    axes[0,0].set_ylabel('Pd')
    axes[1,0].set_ylabel('Actual global Pfa')
    save(fig,folder,'reporting_error_effect.png')

def plot_reporting_recalibrated(rows,folder):
    """Pd under reporting error after re-designing the threshold for global Pfa 0.1."""
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharex=True,sharey='row')
    for col,detector in enumerate(('ed','dl')):
        for rule in ('or','and','majority'):
            subset=sorted((r for r in rows if r['k']==8 and r['detector']==detector
                           and r['fusion']==rule),key=lambda r:r['pe'])
            pe=[r['pe'] for r in subset]
            axes[0,col].plot(pe,[valid_pd(r) for r in subset],marker='o',label=rule.title())
            axes[1,col].plot(pe,[r['pfa'] for r in subset],marker='o',label=rule.title())
        axes[1,col].axhspan(.07,.13,color='gray',alpha=.15,label='Comparable band')
        axes[0,col].set(title=f'{detector.upper()}, K=8, SNR=-10 dB, threshold re-calibrated',
                        ylim=(0,1.02))
        axes[1,col].set(xlabel='Bit-flip probability pe',ylim=(0,1.02))
        for row in (0,1):
            axes[row,col].grid(alpha=.25)
            axes[row,col].legend(fontsize=8)
    axes[0,0].set_ylabel('Pd (omitted if Pfa not comparable)')
    axes[1,0].set_ylabel('Actual global Pfa')
    save(fig,folder,'reporting_error_recalibrated.png')

def plot_runtime(runtime,folder):
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for detector in ('ed','dl'):
        for rule in ('majority','average'):
            subset=sorted((r for r in runtime if r['detector']==detector
                           and r['fusion']==rule),key=lambda r:r['k'])
            axes[0].plot([r['k'] for r in subset],
                         [r['estimated_ms_per_trial'] for r in subset],marker='o',
                         label=f'{detector.upper()} {rule.title()}')
    for rule in ('majority','average'):
        subset=sorted((r for r in runtime if r['detector']=='ed'
                       and r['fusion']==rule),key=lambda r:r['k'])
        axes[1].plot([r['k'] for r in subset],
                     [r['report_bits_per_trial'] for r in subset],marker='o',
                     label=rule.title())
    axes[0].set(xlabel='Number of users K',ylabel='Total compute ms/trial (log scale)',
                title='Feature extraction + local detector + fusion',yscale='log')
    axes[1].set(xlabel='Number of users K',ylabel='Report bits/trial',
                title='Reporting payload (float32 soft score)')
    for ax in axes:
        ax.set_xticks((1,2,4,8))
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    save(fig,folder,'runtime_and_reporting_cost.png')

def tradeoff_table(data,folder):
    fixed=data['fixed_pfa']
    runtime=data['runtime_at_minus10db']
    result=[]
    for cost in runtime:
        r=lookup(fixed,-10,cost['k'],cost['detector'],cost['fusion'])
        result.append({**cost,'snr':-10,'pd':r['pd'],'test_pfa':r['test_pfa'],
                       'pfa_comparable':r['pfa_comparable']})
    with (folder/'tradeoff_summary.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)

def write_summary(data,folder):
    fixed=data['fixed_pfa']
    runtime=data['runtime_at_minus10db']
    lines=[f'# Cooperative sensing results ({folder.name})', '',
           'Simulation: shared QPSK/8PSK source per H1 trial, independent two-path Rayleigh channel and AWGN per user.',
           'SmallConNet is retrained on the new Python E/PSD/cyclic-autocorrelation features.',
           'Thresholds use H0 calibration only; Pd and Pfa below use independent test trials.', '',
           '## Fixed global Pfa target 0.1 at SNR = -10 dB', '',
           '| Detector | K | Fusion | Pd | Test Pfa | Comparable |',
           '|---|---:|---|---:|---:|---|']
    for detector in ('ed','dl'):
        for k,rule in ((1,'average'),(4,'majority'),(4,'average'),
                       (8,'majority'),(8,'average')):
            r=lookup(fixed,-10,k,detector,rule)
            lines.append(f"| {detector.upper()} | {k} | {rule} | {r['pd']:.3f} | {r['test_pfa']:.3f} | {r['pfa_comparable']} |")
    invalid=[r for r in fixed if not r['pfa_comparable']]
    lines += ['',f"{len(fixed)-len(invalid)}/{len(fixed)} fixed-Pfa configurations satisfy |test Pfa - 0.1| <= 0.03.",
              'Other configurations are flagged in fixed_pfa.csv and excluded from fixed-Pfa plots:', '']
    lines += [f"- SNR {r['snr']} dB, {r['detector'].upper()}, K={r['k']}, {r['fusion']}: "
              f"calibration Pfa {r['cal_pfa']:.3f}, test Pfa {r['test_pfa']:.3f}" for r in invalid] or ['- none']
    lines += ['', '## Per-user cost, SNR = -10 dB', '',
              'Measured one observation at a time (batch size 1), as a single sensing user would run it.',
              'ED needs only block energies; DL needs the full 64x4 features and one SmallConNet pass.', '',
              '| Detector | Feature ms/user | Local detector ms/user | Parameters |',
              '|---|---:|---:|---:|']
    for detector in ('ed','dl'):
        r=next(r for r in runtime if r['detector']==detector and r['k']==1)
        lines.append(f"| {detector.upper()} | {r['feature_ms_per_user']:.4f} | "
                     f"{r['local_ms_per_user']:.4f} | {r['model_parameters']} |")
    lines += ['', '## Cost at K=8, SNR = -10 dB', '',
              '| Detector | Fusion | Total compute ms/trial | Parallel latency ms | Report bits/trial |',
              '|---|---|---:|---:|---:|']
    for detector in ('ed','dl'):
        for rule in ('majority','average'):
            r=next(r for r in runtime if r['detector']==detector and r['k']==8 and r['fusion']==rule)
            lines.append(f"| {detector.upper()} | {rule} | {r['estimated_ms_per_trial']:.3f} | "
                         f"{r.get('parallel_latency_ms', float('nan')):.3f} | {r['report_bits_per_trial']} |")
    lines += ['', 'Runtime is measured on this host and excludes radio transmission delay.',
              'Total compute adds all K users; parallel latency assumes users sense simultaneously.', '']
    recal=data.get('reporting_error_recalibrated_at_minus10db')
    if recal:
        lines += ['## Reporting error with re-calibrated threshold, K=8, SNR = -10 dB', '',
                  'The threshold is re-designed for each pe so that global Pfa stays near 0.1.',
                  'Pd is reported only where that is achievable (|test Pfa - 0.1| <= 0.03).', '',
                  '| Detector | Fusion | pe | Pd | Test Pfa | Lowest reachable Pfa |',
                  '|---|---|---:|---:|---:|---:|']
        for detector in ('ed','dl'):
            for rule in ('or','and','majority'):
                for r in sorted((r for r in recal if r['k']==8 and r['detector']==detector
                                 and r['fusion']==rule),key=lambda r:r['pe']):
                    pd=f"{r['pd']:.3f}" if r['pfa_comparable'] else 'n/a'
                    lines.append(f"| {detector.upper()} | {rule} | {r['pe']:.2f} | {pd} | "
                                 f"{r['pfa']:.3f} | {r['min_reachable_cal_pfa']:.3f} |")
        lines.append('')
    lines += ['## Notes for interpretation', '',
              '- reporting_error_effect.png keeps the pe=0 threshold, so its pe>0 curves are not fixed-Pfa comparisons; '
              'use reporting_error_recalibrated.png to compare rules at the same global Pfa.',
              '- With OR, any flipped 0 becomes a false alarm, so global Pfa cannot fall below 1-(1-pe)^K '
              '(about 0.34 for K=8, pe=0.05 and 0.57 for K=8, pe=0.10) at any threshold.',
              '- Majority uses floor(K/2)+1 votes, so at K=2 it is identical to AND.',
              '- Thresholds are calibrated separately at each SNR, which assumes the noise power is known.',
              '- Users have independent channels; correlated shadowing between nearby users would reduce the cooperative gain.', '']
    (folder/'summary.md').write_text('\n'.join(lines),encoding='utf-8')

def main(profile, input_dir=None):
    folder=ROOT/profile if input_dir is None else Path(input_dir)
    data=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    fixed=data['fixed_pfa']
    plot_roc(data,folder)
    plot_pd_snr(fixed,folder)
    plot_pd_k(fixed,folder)
    plot_fusion(fixed,folder)
    plot_ed_dl(fixed,folder)
    plot_reporting(data['reporting_error_at_minus10db'],folder)
    if 'reporting_error_recalibrated_at_minus10db' in data:
        plot_reporting_recalibrated(data['reporting_error_recalibrated_at_minus10db'],folder)
    plot_runtime(data['runtime_at_minus10db'],folder)
    tradeoff_table(data,folder)
    write_summary(data,folder)
    print(f'Plots and trade-off table: {folder}')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--profile',choices=('smoke','quick','full'),default='full')
    parser.add_argument('--input-dir', type=Path,
                        help='Seed-specific results directory containing metrics.json')
    args=parser.parse_args()
    main(args.profile,args.input_dir)
