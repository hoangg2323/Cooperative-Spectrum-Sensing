"""Run 3-5 SmallConNet seeds on one fixed cooperative dataset and split."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from cooperative_data import ROOT as DATA_ROOT, PROFILES, generate
from cooperative_experiment import RESULTS_ROOT, evaluate
from plot_cooperative import main as plot_one_run

KEYS = ('snr', 'k', 'detector', 'fusion')


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_fixed(seed_payloads: dict[int, dict]) -> list[dict]:
    first_seed = next(iter(seed_payloads))
    baseline = seed_payloads[first_seed]['fixed_pfa']
    result = []
    for index, reference in enumerate(baseline):
        key = tuple(reference[field] for field in KEYS)
        observations = []
        for seed, payload in seed_payloads.items():
            row = payload['fixed_pfa'][index]
            if tuple(row[field] for field in KEYS) != key:
                raise ValueError(f'Mismatched evaluation rows for seed {seed}')
            observations.append(row)
        pd_values = np.array([row['pd'] for row in observations], dtype=float)
        pfa_values = np.array([row['test_pfa'] for row in observations], dtype=float)
        comparable = [bool(row['pfa_comparable']) for row in observations]
        result.append({**dict(zip(KEYS, key)),
                       'n_seeds': len(observations),
                       'pd_mean': float(pd_values.mean()),
                       'pd_sd': float(pd_values.std(ddof=1)),
                       'test_pfa_mean': float(pfa_values.mean()),
                       'test_pfa_sd': float(pfa_values.std(ddof=1)),
                       'comparable_seeds': sum(comparable),
                       'all_pfa_comparable': all(comparable)})
    return result


def aggregate_reporting(seed_payloads: dict[int, dict],
                        section: str = 'reporting_error_at_minus10db') -> list[dict]:
    first_seed = next(iter(seed_payloads))
    baseline = seed_payloads[first_seed][section]
    fields = ('snr', 'k', 'detector', 'fusion', 'pe')
    result = []
    for index, reference in enumerate(baseline):
        key = tuple(reference[field] for field in fields)
        observations = []
        for seed, payload in seed_payloads.items():
            row = payload[section][index]
            if tuple(row[field] for field in fields) != key:
                raise ValueError(f'Mismatched reporting rows for seed {seed}')
            observations.append(row)
        pd_values = np.array([row['pd'] for row in observations], dtype=float)
        pfa_values = np.array([row['pfa'] for row in observations], dtype=float)
        entry = {**dict(zip(fields, key)), 'n_seeds': len(observations),
                 'pd_mean': float(pd_values.mean()),
                 'pd_sd': float(pd_values.std(ddof=1)),
                 'pfa_mean': float(pfa_values.mean()),
                 'pfa_sd': float(pfa_values.std(ddof=1))}
        if 'pfa_comparable' in reference:
            comparable = [bool(row['pfa_comparable']) for row in observations]
            entry.update(comparable_seeds=sum(comparable), all_pfa_comparable=all(comparable))
        result.append(entry)
    return result


def plot_pd_snr(rows: list[dict], output: Path) -> None:
    snrs = sorted({row['snr'] for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    selected = ((1, 'average', 'K=1'),
                (4, 'majority', 'K=4 Majority'),
                (8, 'average', 'K=8 Average'))
    for ax, detector in zip(axes, ('ed', 'dl')):
        for k, fusion, label in selected:
            points = [next(row for row in rows if row['snr'] == snr
                           and row['k'] == k and row['detector'] == detector
                           and row['fusion'] == fusion) for snr in snrs]
            means = [row['pd_mean'] if row['all_pfa_comparable'] else np.nan for row in points]
            errors = [row['pd_sd'] if row['all_pfa_comparable'] else np.nan for row in points]
            ax.errorbar(snrs, means, yerr=errors, marker='o', capsize=3, label=label)
        ax.set(title=detector.upper(), xlabel='SNR (dB)', ylim=(0, 1.02))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Pd mean ± SD across training seeds')
    fig.suptitle('Shared test set; only points with comparable global Pfa in every seed')
    fig.tight_layout()
    fig.savefig(output / 'multiseed_pd_vs_snr.png', dpi=170)
    plt.close(fig)


def write_summary(output: Path, seeds: list[int], rows: list[dict],
                  training_rows: list[dict], split_hash: str) -> None:
    lines = ['# Cooperative SmallConNet: multiple training seeds', '',
             f'Training seeds: {", ".join(map(str, seeds))}.',
             f'Fixed train/validation trial split: SHA-256 {split_hash}.',
             'Every run calibrates its own threshold on the same independent H0 calibration set.',
             'All runs use the same H0/H1 test trials. SD below measures training-seed variation, not a confidence interval for new datasets.',
             '', '## SNR = -10 dB, target global Pfa = 0.1', '',
             '| Detector | K | Fusion | Pd mean ± SD | Test Pfa mean ± SD | Seeds comparable |',
             '|---|---:|---|---:|---:|---:|']
    for detector in ('ed', 'dl'):
        for k, fusion in ((1, 'average'), (4, 'majority'), (4, 'average'),
                          (8, 'majority'), (8, 'average')):
            row = next(r for r in rows if r['snr'] == -10 and r['k'] == k
                       and r['detector'] == detector and r['fusion'] == fusion)
            lines.append(f"| {detector.upper()} | {k} | {fusion} | "
                         f"{row['pd_mean']:.3f} ± {row['pd_sd']:.3f} | "
                         f"{row['test_pfa_mean']:.3f} ± {row['test_pfa_sd']:.3f} | "
                         f"{row['comparable_seeds']}/{len(seeds)} |")
    lines += ['', '## Validation-selected checkpoints', '',
              '| Seed | Best epoch | Validation loss | Validation accuracy |',
              '|---:|---:|---:|---:|']
    for row in training_rows:
        lines.append(f"| {row['seed']} | {row['best_epoch']} | "
                     f"{row['best_val_loss']:.4f} | {row['best_val_accuracy']:.3f} |")
    lines += ['', 'Each seed has its own checkpoint, training history, metrics, tables, and plots under a seed-specific directory.',
              'Only rows with comparable global Pfa in every seed are plotted as fixed-Pfa comparisons.', '']
    (output / 'multiseed_summary.md').write_text('\n'.join(lines), encoding='utf-8')


def run(profile: str, seeds: list[int], regenerate: bool = False,
        retrain: bool = False) -> Path:
    if not 3 <= len(seeds) <= 5 or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError('Provide 3 to 5 distinct nonnegative training seeds')
    generate(profile, overwrite=regenerate)
    retrain = retrain or regenerate
    result_root = RESULTS_ROOT / profile
    result_root.mkdir(parents=True, exist_ok=True)
    payloads = {}
    training_rows = []
    split_hash = None
    for seed in seeds:
        print(f'\n=== Cooperative training seed {seed} ===', flush=True)
        checkpoint_dir = DATA_ROOT / profile / 'seeds' / f'seed_{seed}'
        output_dir = result_root / 'seeds' / f'seed_{seed}'
        evaluate(profile, retrain=retrain, training_seed=seed,
                 checkpoint_dir=checkpoint_dir, output_dir=output_dir)
        plot_one_run(profile, output_dir)
        payload = json.loads((output_dir / 'metrics.json').read_text(encoding='utf-8'))
        info = payload['training']
        if info['training_seed'] != seed:
            raise ValueError(f'Training metadata mismatch for seed {seed}')
        if split_hash is None:
            split_hash = info['split_manifest_sha256']
        elif split_hash != info['split_manifest_sha256']:
            raise ValueError('Training seeds used different train/validation splits')
        payloads[seed] = payload
        training_rows.append({'seed': seed, 'best_epoch': info['best_epoch'],
                              'best_val_loss': info['best_val_loss'],
                              'best_val_accuracy': info['best_val_accuracy'],
                              'split_manifest_sha256': split_hash,
                              'checkpoint': str(checkpoint_dir / 'small_connet.mdl')})
    fixed = aggregate_fixed(payloads)
    reporting = aggregate_reporting(payloads)
    write_csv(result_root / 'multiseed_fixed_pfa.csv', fixed)
    write_csv(result_root / 'multiseed_reporting_error.csv', reporting)
    write_csv(result_root / 'multiseed_reporting_error_recalibrated.csv',
              aggregate_reporting(payloads, 'reporting_error_recalibrated_at_minus10db'))
    write_csv(result_root / 'multiseed_training.csv', training_rows)
    plot_pd_snr(fixed, result_root)
    write_summary(result_root, seeds, fixed, training_rows, split_hash)
    manifest = {'profile': profile, 'seeds': seeds, 'split_manifest_sha256': split_hash,
                'dataset_seed': payloads[seeds[0]]['metadata']['seed'],
                'target_global_pfa': 0.1,
                'seed_directories': [str(result_root / 'seeds' / f'seed_{seed}') for seed in seeds]}
    (result_root / 'multiseed_manifest.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8')
    return result_root


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=PROFILES, default='full')
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--regenerate-data', action='store_true')
    parser.add_argument('--retrain', action='store_true')
    args = parser.parse_args()
    print(run(args.profile, args.seeds, args.regenerate_data, args.retrain))
