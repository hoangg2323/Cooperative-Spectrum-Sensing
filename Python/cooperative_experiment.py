"""Train one local SmallConNet and evaluate cooperative fusion at global Pfa."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.small_connet import SmallConNet

RESULTS_ROOT = Path(__file__).resolve().parents[1] / 'results' / 'cooperative'
KS = (1, 2, 4, 8)
HARD = ('or', 'and', 'majority')
METHODS = HARD + ('average',)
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
