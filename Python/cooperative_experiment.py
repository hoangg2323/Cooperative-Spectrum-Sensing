"""Train one local SmallConNet and evaluate cooperative fusion at global Pfa."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cooperative_data import PROFILES, energy_feature, generate, observation_features
from models.small_connet import SmallConNet

RESULTS_ROOT = Path(__file__).resolve().parents[1] / 'results' / 'cooperative'
KS = (1, 2, 4, 8)
HARD = ('or', 'and', 'majority')
METHODS = HARD + ('average',)
TARGET_PFA = 0.1
SPLIT_SEED = 2026

def load_split(folder: Path, snr: int, split: str) -> dict:
    with np.load(folder / f'snr_{snr}' / f'{split}.npz') as data:
        return {key: data[key] for key in data.files}

def prepare(x: torch.Tensor) -> torch.Tensor:
    x = torch.log1p(x)
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.std(dim=(2, 3), keepdim=True)
    return (x - mean) / (std + 1e-8)


def fixed_training_split(folder: Path, snrs: list) -> tuple[dict, str]:
    """Persist trial IDs once; every training seed uses this exact split."""
    path = folder / 'training_split.json'
    if path.exists():
        manifest = json.loads(path.read_text(encoding='utf-8'))
    else:
        rng = np.random.default_rng(SPLIT_SEED)
        partitions = {}
        for snr in snrs:
            ids = load_split(folder, snr, 'train')['trial_ids']
            order = rng.permutation(len(ids))
            cut = max(1, int(0.8 * len(ids)))
            partitions[str(snr)] = {
                'train_trial_ids': ids[order[:cut]].astype(int).tolist(),
                'val_trial_ids': ids[order[cut:]].astype(int).tolist(),
            }
        manifest = {'split_seed': SPLIT_SEED, 'snrs': list(snrs),
                    'partitions': partitions}
        path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if manifest['split_seed'] != SPLIT_SEED or manifest['snrs'] != list(snrs):
        raise ValueError('Training split manifest is incompatible with the dataset')
    for snr in snrs:
        observed = load_split(folder, snr, 'train')['trial_ids'].astype(int).tolist()
        part = manifest['partitions'][str(snr)]
        train_ids, val_ids = part['train_trial_ids'], part['val_trial_ids']
        if not train_ids or not val_ids or sorted(train_ids + val_ids) != sorted(observed):
            raise ValueError(f'Invalid train/validation trial split at SNR {snr}')
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode('utf-8')).hexdigest()
    return manifest, digest


def train_model(folder: Path, snrs: list, quick: bool, retrain: bool = False,
                training_seed: int = 2026, checkpoint_dir: Path | None = None) -> tuple:
    checkpoint_dir = folder if checkpoint_dir is None else Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / 'small_connet.mdl'
    history_path = checkpoint_dir / 'training.json'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(training_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training_seed)
    model = SmallConNet().to(device)
    split, split_sha256 = fixed_training_split(folder, snrs)
    if path.exists() and not retrain:
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        info = json.loads(history_path.read_text(encoding='utf-8')) if history_path.exists() else {}
        if checkpoint_dir != folder and info.get('training_seed') != training_seed:
            raise ValueError(f'Checkpoint seed metadata mismatch: {path}')
        if checkpoint_dir != folder and info.get('split_manifest_sha256') != split_sha256:
            raise ValueError(f'Checkpoint train/validation split mismatch: {path}')
        return model.eval(), device, info
    train_x, train_y, val_x, val_y = [], [], [], []
    for snr in snrs:
        data = load_split(folder, snr, 'train')
        if data['h0'].shape[1] != 1:
            raise ValueError('Training must use one local observation per trial')
        id_to_index = {int(trial_id): index for index, trial_id in enumerate(data['trial_ids'])}
        part = split['partitions'][str(snr)]
        train_idx = [id_to_index[trial_id] for trial_id in part['train_trial_ids']]
        val_idx = [id_to_index[trial_id] for trial_id in part['val_trial_ids']]
        for dest_x, dest_y, idx in ((train_x, train_y, train_idx),
                                     (val_x, val_y, val_idx)):
            dest_x.extend((data['h0'][idx, 0], data['h1'][idx, 0]))
            dest_y.extend((np.zeros(len(idx), dtype=np.int64),
                           np.ones(len(idx), dtype=np.int64)))
    x_train = np.concatenate(train_x)
    y_train = np.concatenate(train_y)
    x_val = np.concatenate(val_x)
    y_val = np.concatenate(val_y)
    shuffle_rng = torch.Generator().manual_seed(training_seed)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(x_train).unsqueeze(1),
                                            torch.from_numpy(y_train)), batch_size=64,
                              shuffle=True, generator=shuffle_rng)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(x_val).unsqueeze(1),
                                          torch.from_numpy(y_val)), batch_size=256)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_loss, best_epoch, patience, history = float('inf'), 0, 0, []
    max_epochs = 12 if quick else 25
    for epoch in range(max_epochs):
        model.train()
        for x, y in train_loader:
            x, y = prepare(x.to(device)), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        model.eval()
        total_loss, total_correct, total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = prepare(x.to(device)), y.to(device)
                logits = model(x)
                total_loss += criterion(logits, y).item() * len(y)
                total_correct += (logits.argmax(1) == y).sum().item()
                total += len(y)
        val_loss = total_loss / total
        history.append({'epoch': epoch + 1, 'val_loss': val_loss,
                        'val_accuracy': total_correct / total})
        print(f'Epoch {epoch+1}: validation loss {val_loss:.4f}, accuracy {total_correct/total:.3f}', flush=True)
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, patience = val_loss, epoch + 1, 0
            torch.save(model.state_dict(), path)
        else:
            patience += 1
            if patience >= 5:
                break
    info = {'training_seed': training_seed, 'split_seed': SPLIT_SEED,
            'split_manifest_sha256': split_sha256, 'best_epoch': best_epoch,
            'best_val_loss': best_loss, 'best_val_accuracy': history[best_epoch - 1]['val_accuracy'],
            'train_examples': len(y_train), 'validation_examples': len(y_val),
            'epochs': history}
    history_path.write_text(json.dumps(info, indent=2), encoding='utf-8')
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval(), device, info

def local_scores(feat: np.ndarray, model: SmallConNet, device: torch.device) -> tuple:
    shape = feat.shape[:2]
    ed = feat[:, :, :, 0].mean(axis=2)
    flat = feat.reshape(-1, 64, 4)
    output = np.empty(len(flat), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(flat), 512):
            x = torch.from_numpy(flat[start:start+512]).unsqueeze(1).to(device)
            output[start:start+len(x)] = torch.softmax(model(prepare(x)), 1)[:, 1].cpu().numpy()
    return ed, output.reshape(shape)

def fused(bits: np.ndarray, rule: str) -> np.ndarray:
    votes = np.count_nonzero(bits, axis=1)
    if rule == 'or':
        return votes >= 1
    if rule == 'and':
        return votes == bits.shape[1]
    if rule == 'majority':
        return votes >= bits.shape[1] // 2 + 1
    raise ValueError(rule)

def decisions(scores: np.ndarray, rule: str, threshold: float) -> np.ndarray:
    if rule == 'average':
        return scores.mean(axis=1) > threshold
    return fused(scores > threshold, rule)

def calibrate(cal0: np.ndarray, rule: str, target: float = TARGET_PFA) -> tuple:
    source = cal0.mean(axis=1) if rule == 'average' else cal0.ravel()
    candidates = np.r_[np.nextafter(float(source.min()), -np.inf),
                       np.unique(source), float(source.max())]
    lo, hi = 0, len(candidates) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if decisions(cal0, rule, candidates[mid]).mean() > target:
            lo = mid
        else:
            hi = mid
    possible = [(float(candidates[i]), float(decisions(cal0, rule, candidates[i]).mean()))
                for i in (lo, hi)]
    return min(possible, key=lambda item: (abs(item[1] - target), item[1] > target))

def roc_curve(cal0: np.ndarray, test0: np.ndarray, test1: np.ndarray, rule: str) -> dict:
    source = cal0.mean(axis=1) if rule == 'average' else cal0.ravel()
    thresholds = np.unique(np.r_[np.nextafter(float(source.min()), -np.inf),
                                 np.quantile(source, np.linspace(0, 1, 101)),
                                 float(source.max())])
    fpr = [float(decisions(test0, rule, float(t)).mean()) for t in thresholds]
    tpr = [float(decisions(test1, rule, float(t)).mean()) for t in thresholds]
    return {'threshold': thresholds.tolist(), 'pfa': fpr, 'pd': tpr}

def reporting(scores: np.ndarray, rule: str, threshold: float, pe: float,
              rng: np.random.Generator) -> np.ndarray:
    bits = scores > threshold
    if pe:
        bits = np.logical_xor(bits, rng.random(bits.shape) < pe)
    return fused(bits, rule)

def calibrate_with_errors(cal0: np.ndarray, rule: str, pe: float, rng: np.random.Generator,
                          target: float = TARGET_PFA) -> tuple:
    """Pick the local threshold whose global Pfa, after bit flips, is closest to target.

    The fusion center is assumed to know pe. One flip pattern is drawn for the
    calibration set and reused for every candidate threshold. Returns
    (threshold, calibration Pfa, lowest Pfa reachable at any threshold); the last
    value exposes floors such as OR's 1 - (1 - pe)^K.
    """
    flips = rng.random(cal0.shape) < pe
    source = cal0.ravel()
    candidates = np.unique(np.r_[np.nextafter(float(source.min()), -np.inf),
                                 np.quantile(source, np.linspace(0, 1, 1001)),
                                 float(source.max())])
    pfas = np.array([fused(np.logical_xor(cal0 > t, flips), rule).mean() for t in candidates])
    best = int(np.argmin(np.abs(pfas - target) + 1e-9 * (pfas > target)))
    return float(candidates[best]), float(pfas[best]), float(pfas.min())

def measure_local_cost(model: SmallConNet, device: torch.device, snr: int,
                       n: int = 200, seed: int = 909) -> dict:
    """Per-user cost in ms, processing one observation at a time as a real user would.

    ED needs only block energies and their mean. DL needs the full 64x4 features
    and one batch-size-1 SmallConNet forward pass. The cost does not depend on
    the signal content, so noise observations at this SNR are used.
    """
    rng = np.random.default_rng(seed)
    observations = rng.normal(0, np.sqrt(0.5 / 10 ** (snr / 10)), (n, 1280))

    def per_call_ms(function, items) -> float:
        for item in items[:10]:
            function(item)
        start = time.perf_counter()
        for item in items:
            function(item)
        return (time.perf_counter() - start) * 1000 / len(items)

    energies = [energy_feature(y) for y in observations]
    features = torch.from_numpy(np.stack([observation_features(y) for y in observations]))
    features = features.unsqueeze(1).unsqueeze(1).to(device)  # n x (1, 1, 64, 4)
    model.eval()
    with torch.no_grad():
        dl_local = per_call_ms(
            lambda x: torch.softmax(model(prepare(x)), 1)[0, 1].item(), features)
    return {'ed': {'feature_ms_per_user': per_call_ms(energy_feature, observations),
                   'local_ms_per_user': per_call_ms(np.mean, energies)},
            'dl': {'feature_ms_per_user': per_call_ms(observation_features, observations),
                   'local_ms_per_user': dl_local}}

def evaluate(profile: str = 'full', regenerate: bool = False, retrain: bool = False,
             training_seed: int = 2026, checkpoint_dir: Path | None = None,
             output_dir: Path | None = None) -> Path:
    folder = generate(profile, overwrite=regenerate)
    meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    snrs = meta['snrs']
    model, device, training_info = train_model(
        folder, snrs, profile != 'full', retrain, training_seed, checkpoint_dir)
    output = RESULTS_ROOT / profile if output_dir is None else Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, curves, error_rows, runtime_rows = [], {}, [], []
    recalibrated_rows = []
    rng = np.random.default_rng(404)
    # Separate stream so the fixed-threshold reporting rows stay reproducible.
    recal_rng = np.random.default_rng(405)
    for snr in snrs:
        cal = load_split(folder, snr, 'cal')
        test = load_split(folder, snr, 'test')
        cal_scores = dict(zip(('ed', 'dl'), local_scores(cal['h0'], model, device)))
        test0_scores = dict(zip(('ed', 'dl'), local_scores(test['h0'], model, device)))
        test1_scores = dict(zip(('ed', 'dl'), local_scores(test['h1'], model, device)))
        for detector in ('ed', 'dl'):
            c0, t0, t1 = cal_scores[detector], test0_scores[detector], test1_scores[detector]
            for k in KS:
                for rule in METHODS:
                    threshold, cal_pfa = calibrate(c0[:, :k], rule)
                    pfa = float(decisions(t0[:, :k], rule, threshold).mean())
                    pd = float(decisions(t1[:, :k], rule, threshold).mean())
                    row = {'snr': snr, 'k': k, 'detector': detector, 'fusion': rule,
                           'threshold': threshold, 'cal_pfa': cal_pfa, 'test_pfa': pfa,
                           'pd': pd, 'target_pfa': TARGET_PFA, 'pfa_comparable': abs(pfa-TARGET_PFA) <= 0.03,
                           'n_cal_h0': len(c0), 'n_test_h0': len(t0), 'n_test_h1': len(t1)}
                    rows.append(row)
                    if snr == -10:
                        key = f'{detector}_k{k}_{rule}'
                        curves[key] = roc_curve(c0[:, :k], t0[:, :k], t1[:, :k], rule)
                        if rule in HARD:
                            for pe in (0, 0.05, 0.10):
                                error_rows.append({'snr': snr, 'k': k, 'detector': detector,
                                                   'fusion': rule, 'pe': pe, 'threshold': threshold,
                                                   'pfa': float(reporting(t0[:, :k], rule, threshold, pe, rng).mean()),
                                                   'pd': float(reporting(t1[:, :k], rule, threshold, pe, rng).mean())})
                            for pe in (0, 0.05, 0.10):
                                if pe:
                                    recal_threshold, recal_cal_pfa, floor = calibrate_with_errors(
                                        c0[:, :k], rule, pe, recal_rng)
                                else:
                                    recal_threshold, recal_cal_pfa, floor = threshold, cal_pfa, 0.0
                                recal_pfa = float(reporting(t0[:, :k], rule, recal_threshold, pe, recal_rng).mean())
                                recal_pd = float(reporting(t1[:, :k], rule, recal_threshold, pe, recal_rng).mean())
                                recalibrated_rows.append({
                                    'snr': snr, 'k': k, 'detector': detector, 'fusion': rule,
                                    'pe': pe, 'threshold': recal_threshold,
                                    'cal_pfa': recal_cal_pfa, 'min_reachable_cal_pfa': floor,
                                    'pfa': recal_pfa, 'pd': recal_pd,
                                    'pfa_comparable': abs(recal_pfa - TARGET_PFA) <= 0.03})
        if snr == -10:
            cost = measure_local_cost(model, device, snr)
            for detector in ('ed', 'dl'):
                feature_ms = cost[detector]['feature_ms_per_user']
                local_ms = cost[detector]['local_ms_per_user']
                for k in KS:
                    scores = test1_scores[detector][:, :k]
                    for rule in METHODS:
                        threshold = next(r['threshold'] for r in rows if r['snr']==snr and r['k']==k
                                         and r['detector']==detector and r['fusion']==rule)
                        start = time.perf_counter()
                        for _ in range(100):
                            decisions(scores, rule, threshold)
                        fusion_ms = (time.perf_counter()-start)*1000/(100*len(scores))
                        runtime_rows.append({'detector': detector, 'k': k, 'fusion': rule,
                                             'feature_ms_per_user': feature_ms,
                                             'local_ms_per_user': local_ms,
                                             'fusion_ms_per_trial': fusion_ms,
                                             # All K users computed one after another (total compute).
                                             'estimated_ms_per_trial': k*(feature_ms+local_ms)+fusion_ms,
                                             # Users run in parallel; radio delay still excluded.
                                             'parallel_latency_ms': feature_ms+local_ms+fusion_ms,
                                             'report_bits_per_trial': k if rule in HARD else 32*k,
                                             'model_parameters': 0 if detector=='ed' else sum(p.numel() for p in model.parameters())})
        print(f'Evaluated SNR={snr:+d} dB', flush=True)
    recorded_seed = (training_seed if isinstance(training_info, dict)
                     and training_info.get('training_seed') == training_seed else None)
    payload = {'metadata': meta, 'training_seed': recorded_seed,
               'training': training_info, 'fixed_pfa': rows, 'roc_at_minus10db': curves,
               'reporting_error_at_minus10db': error_rows,
               'reporting_error_recalibrated_at_minus10db': recalibrated_rows,
               'runtime_at_minus10db': runtime_rows}
    (output / 'metrics.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    for name, data in (('fixed_pfa.csv', rows), ('reporting_error.csv', error_rows),
                       ('reporting_error_recalibrated.csv', recalibrated_rows),
                       ('runtime.csv', runtime_rows)):
        with (output / name).open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    return output

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=PROFILES, default='full')
    parser.add_argument('--regenerate-data', action='store_true')
    parser.add_argument('--retrain', action='store_true')
    args = parser.parse_args()
    print(evaluate(args.profile, args.regenerate_data, args.retrain))
