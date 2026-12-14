"""Compare feature combinations for QPSK and 8PSK spectrum sensing.

Each feature configuration trains its own ConNet classifier:
  - E & P+CS: energy, power spectrum, and two cyclostationary columns
  - E & P:    energy and power spectrum only
  - CS:       two cyclostationary columns only

Evaluation uses five paired, stratified folds by SNR and modulation.
Corresponding H0/H1 samples generated from the same signal index stay in the
same fold. Each reported curve point therefore aggregates 100 out-of-fold
samples per class rather than 20 samples from a single holdout split.
"""

import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
import torch
from torch import nn, optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(ROOT, 'MATLAB', 'dataset')
RESULTS = os.path.join(ROOT, 'results')
SNR_VALS = list(range(-20, 6))
SEED = 42
EPOCHS = 50
BATCH_SIZE = 32
N_FOLDS = 5

FEATURE_SETS = {
    'all': {'label': 'E & P+CS', 'columns': (0, 1, 2, 3), 'color': 'blue'},
    'ep': {'label': 'E & P', 'columns': (0, 1), 'color': 'red'},
    'cs': {'label': 'CS', 'columns': (2, 3), 'color': 'green'},
}
MODULATIONS = ('QPSK', '8PSK')


class SelectedFeatureDataset(Dataset):
    def __init__(self, records, columns):
        data = np.stack([record['feature'][:, columns] for record in records]).astype(np.float32)
        data = np.log1p(data)
        mean = data.mean(axis=(1, 2), keepdims=True)
        std = data.std(axis=(1, 2), keepdims=True) + 1e-8
        self.x = torch.from_numpy(((data - mean) / std)[:, None, :, :])
        self.y = torch.tensor([record['label'] for record in records], dtype=torch.long)
        self.snr = np.array([record['snr'] for record in records], dtype=np.int64)
        self.modulation = np.array([record['modulation'] for record in records])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


class FeatureConNet(nn.Module):
    """ConNet classifier with input width determined by selected features."""

    def __init__(self, n_features):
        super().__init__()
        self.conv_unit = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=2, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=1, padding=0),
            nn.Conv2d(4, 8, kernel_size=2, stride=2, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=1, padding=0),
        )
        with torch.no_grad():
            flattened = self.conv_unit(torch.zeros(1, 1, 64, n_features)).numel()
        self.fc_unit = nn.Sequential(
            nn.Linear(flattened, 128),
            nn.Sigmoid(),
            nn.Linear(128, 84),
            nn.Sigmoid(),
            nn.Linear(84, 48),
            nn.Sigmoid(),
            nn.Linear(48, 2),
        )

    def forward(self, x):
        x = self.conv_unit(x)
        return self.fc_unit(x.flatten(start_dim=1))


def sample_indices(snr, modulation):
    files = glob.glob(os.path.join(DATASET, 'signal1', f'SNR_{snr}_Signal1_*.mat'))
    indices = [int(os.path.splitext(path)[0].rsplit('_', 1)[-1]) for path in files]
    parity = 1 if modulation == 'QPSK' else 0
    return sorted(index for index in indices if index % 2 == parity)


def load_records(test_fold, seed=SEED):
    """Return one deterministic 60/20/20 fold with paired H0/H1 samples."""
    rng = np.random.default_rng(seed)
    records = {'train': [], 'val': [], 'test': []}

    for snr in SNR_VALS:
        for modulation in MODULATIONS:
            indices = np.array(sample_indices(snr, modulation), dtype=np.int64)
            rng.shuffle(indices)
            folds = np.array_split(indices, N_FOLDS)
            val_fold = (test_fold + 1) % N_FOLDS
            index_splits = {
                'train': np.concatenate([folds[index] for index in range(N_FOLDS)
                                         if index not in (test_fold, val_fold)]),
                'val': folds[val_fold],
                'test': folds[test_fold],
            }
            for split, selected in index_splits.items():
                for index in selected:
                    for label, folder, tag in (
                        (0, 'signal0', 'Signal0'),
                        (1, 'signal1', 'Signal1'),
                    ):
                        path = os.path.join(DATASET, folder, f'SNR_{snr}_{tag}_{index}.mat')
                        records[split].append({
                            'feature': loadmat(path)['feature'].astype(np.float32),
                            'label': label,
                            'snr': snr,
                            'modulation': modulation,
                        })
    return records


def accuracy(model, loader, device):
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(dim=1).cpu()
            correct += int((pred == y).sum())
            total += len(y)
    return correct / total


def train_model(datasets, n_features, device, seed=SEED):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(datasets['train'], batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, generator=generator)
    val_loader = DataLoader(datasets['val'], batch_size=256, shuffle=False, num_workers=0)
    model = FeatureConNet(n_features).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    best_accuracy = -1.0
    best_epoch = 0
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_accuracy = accuracy(model, val_loader, device)
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch + 1
            best_state = {name: tensor.detach().cpu().clone()
                          for name, tensor in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, best_accuracy


def metrics_by_modulation(model, dataset, device):
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
    predictions = []
    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            predictions.extend(model(x.to(device)).argmax(dim=1).cpu().tolist())
    predictions = np.array(predictions)
    labels = dataset.y.numpy()

    metrics = {}
    for modulation in MODULATIONS:
        pd_values = []
        pf_values = []
        for snr in SNR_VALS:
            selection = (dataset.modulation == modulation) & (dataset.snr == snr)
            positives = selection & (labels == 1)
            negatives = selection & (labels == 0)
            pd_values.append(float(np.mean(predictions[positives] == 1)))
            pf_values.append(float(np.mean(predictions[negatives] == 1)))
        metrics[modulation] = {'pd': pd_values, 'pf': pf_values}
    return metrics


def average_fold_metrics(fold_metrics):
    results = {}
    for modulation in MODULATIONS:
        results[modulation] = {}
        for metric in ('pd', 'pf'):
            values = [fold[modulation][metric] for fold in fold_metrics]
            results[modulation][metric] = np.mean(values, axis=0).tolist()
    return results


def style_axes(ax, ylabel):
    ax.set_xlabel('SNR/dB')
    ax.set_ylabel(ylabel)
    ax.set_xlim(-20, 5)
    ax.set_ylim(0, 105)
    ax.set_xticks([-20, -15, -10, -5, 0, 5])
    ax.grid(True, alpha=0.25)


def plot_modulation(modulation, results):
    fig, (ax_pd, ax_pf) = plt.subplots(1, 2, figsize=(12, 5))
    for values in FEATURE_SETS.values():
        data = results[values['label']][modulation]
        ax_pd.plot(SNR_VALS, np.array(data['pd']) * 100, '-o', color=values['color'],
                   label=values['label'], linewidth=1.6, markersize=4)
        ax_pf.plot(SNR_VALS, np.array(data['pf']) * 100, '-o', color=values['color'],
                   label=values['label'], linewidth=1.6, markersize=4)
    style_axes(ax_pd, 'Probability of Detection/%')
    style_axes(ax_pf, 'Probability of False Alarm/%')
    ax_pd.legend()
    ax_pf.legend()
    fig.suptitle(f'Feature Comparison - {modulation}')
    fig.tight_layout()
    out = os.path.join(RESULTS, f'feature_comparison_{modulation.lower()}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_combined(results):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    for row, modulation in enumerate(MODULATIONS):
        for values in FEATURE_SETS.values():
            data = results[values['label']][modulation]
            axes[row, 0].plot(SNR_VALS, np.array(data['pd']) * 100, '-o',
                              color=values['color'], label=values['label'],
                              linewidth=1.6, markersize=4)
            axes[row, 1].plot(SNR_VALS, np.array(data['pf']) * 100, '-o',
                              color=values['color'], label=values['label'],
                              linewidth=1.6, markersize=4)
        axes[row, 0].set_title(f'{modulation} - Probability of Detection')
        axes[row, 1].set_title(f'{modulation} - Probability of False Alarm')
        style_axes(axes[row, 0], 'Probability/%')
        style_axes(axes[row, 1], 'Probability/%')
        axes[row, 0].legend(fontsize=9)
        axes[row, 1].legend(fontsize=9)
    fig.suptitle('Feature Combination Comparison for QPSK and 8PSK')
    fig.tight_layout()
    out = os.path.join(RESULTS, 'feature_comparison_qpsk_8psk.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    os.makedirs(RESULTS, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Dataset: {DATASET}')
    example_records = load_records(test_fold=0)
    split_sizes = {name: len(values) for name, values in example_records.items()}
    print(f'Evaluation: {N_FOLDS}-fold paired stratified out-of-fold')
    print('Per-fold split sizes:', split_sizes)

    results = {}
    training = {}
    for key, config in FEATURE_SETS.items():
        print(f'\nTraining {config["label"]} using columns {config["columns"]}...')
        fold_metrics = []
        fold_summaries = []
        params = None
        for fold in range(N_FOLDS):
            records = load_records(test_fold=fold)
            datasets = {
                split: SelectedFeatureDataset(values, config['columns'])
                for split, values in records.items()
            }
            model, best_epoch, val_accuracy = train_model(
                datasets, len(config['columns']), device, seed=SEED)
            test_accuracy = accuracy(model, DataLoader(datasets['test'], batch_size=256), device)
            params = sum(parameter.numel() for parameter in model.parameters()
                         if parameter.requires_grad)
            fold_metrics.append(metrics_by_modulation(model, datasets['test'], device))
            fold_summaries.append({
                'fold': fold + 1,
                'best_epoch': best_epoch,
                'validation_accuracy': val_accuracy,
                'test_accuracy': test_accuracy,
            })
            print(f'  fold={fold + 1}, best_epoch={best_epoch}, '
                  f'val_acc={val_accuracy:.4f}, test_acc={test_accuracy:.4f}')
        results[config['label']] = average_fold_metrics(fold_metrics)
        training[config['label']] = {
            'columns': list(config['columns']),
            'parameters': params,
            'validation_accuracy_mean': float(np.mean(
                [fold['validation_accuracy'] for fold in fold_summaries])),
            'test_accuracy_mean': float(np.mean(
                [fold['test_accuracy'] for fold in fold_summaries])),
            'folds': fold_summaries,
        }
        print(f'  params={params:,}, mean_test_acc={training[config["label"]]["test_accuracy_mean"]:.4f}')

    payload = {
        'snr': SNR_VALS,
        'split': {'method': 'paired stratified 5-fold out-of-fold evaluation',
                  'seed': SEED, 'n_folds': N_FOLDS, 'per_fold_sizes': split_sizes,
                  'samples_per_class_per_modulation_snr_point': 100},
        'training': training,
        'metrics': results,
    }
    metrics_path = os.path.join(RESULTS, 'feature_comparison_metrics.json')
    with open(metrics_path, 'w') as file:
        json.dump(payload, file, indent=2)

    outputs = [plot_modulation(modulation, results) for modulation in MODULATIONS]
    outputs.append(plot_combined(results))
    print(f'\nSaved metrics: {metrics_path}')
    for output in outputs:
        print(f'Saved plot: {output}')


if __name__ == '__main__':
    main()
