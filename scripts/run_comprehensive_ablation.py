"""
Comprehensive Ablation Experiment for v21 Multitask Model
=========================================================

Usage:
  python run_comprehensive_ablation.py --group A --config A1 --seed 42
  python run_comprehensive_ablation.py --group C   # HE ablation (no training)
  python run_comprehensive_ablation.py --summary    # Generate summary table

Groups:
  A: Baseline comparisons (LSTM/GRU/Transformer vs v21)
  B: v21 module ablation (cross-attn, HE branch, shared encoder, dist-to-face)
  C: HE prediction ablation (gating strategies, CNN path, thresholds) - already done
  D: Collect existing feature ablation results
"""
import sys, os, json, argparse, time, numpy as np, joblib, torch
from core.data_paths import DATA_V21_JOBLIB, SCALER_JOBLIB, BEST_MODEL_PTH, SUPPORT_CSV, CONFIG_YAML
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from datetime import datetime
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'comprehensive_ablation')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# Baseline models with regional HE head
# ============================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class BaselineMicroHE(nn.Module):
    """Baseline model for micro task: KDE regression + regional HE prediction.
    No global gating, no CNN path - just direct 30-region classification."""

    def __init__(self, encoder_type='gru', hidden_size=64, num_layers=2, dropout=0.1,
                 n_he_regions=30, nhead=4):
        super().__init__()
        self.encoder_type = encoder_type
        self.hidden_size = hidden_size
        self.n_he_regions = n_he_regions

        if encoder_type == 'lstm':
            self.encoder = nn.LSTM(1, hidden_size, num_layers, batch_first=True,
                                   dropout=dropout if num_layers > 1 else 0)
        elif encoder_type == 'gru':
            self.encoder = nn.GRU(1, hidden_size, num_layers, batch_first=True,
                                  dropout=dropout if num_layers > 1 else 0)
        elif encoder_type == 'transformer':
            self.input_proj = nn.Linear(1, hidden_size)
            self.pos_enc = PositionalEncoding(hidden_size)
            enc_layer = nn.TransformerEncoderLayer(hidden_size, nhead,
                                                    dim_feedforward=hidden_size*4,
                                                    dropout=dropout, batch_first=True)
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers)

        # KDE regression head
        self.kde_head = nn.Sequential(
            nn.Linear(hidden_size, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

        # Cell-level HE classification head
        self.he_cell_head = nn.Sequential(
            nn.Linear(hidden_size, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

        # Regional HE head: 30 regions, direct prediction
        self.he_regional_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, n_he_regions))

        # Global HE head
        self.he_global_head = nn.Sequential(
            nn.Linear(hidden_size, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def _encode(self, x):
        """x: [B, T] -> hidden: [B, H]"""
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        if self.encoder_type == 'transformer':
            x = self.pos_enc(self.input_proj(x))
            out = self.encoder(x)
            return out.mean(dim=1)
        else:
            out, _ = self.encoder(x)
            return out[:, -1, :]

    def forward(self, micro_history, **kwargs):
        h = self._encode(micro_history)
        result = {
            'main': self.kde_head(h),
            'high_energy': self.he_cell_head(h),
            'he_global': self.he_global_head(h),
            'he_regional': self.he_regional_head(h),
        }
        return result, {}


# ============================================================
# Training utilities
# ============================================================

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def train_baseline(model, train_loader, val_loader, epochs=80, lr=5e-4, patience=15,
                   device='cuda', he_weight=1.0, he_regional_weight=1.0):
    """Train a baseline model on micro data."""
    from loss import MultiTaskLossV21
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)

    loss_fn = MultiTaskLossV21(
        kde_weight=1.0, high_energy_weight=he_weight, support_weight=0.0,
        he_global_weight=2.0, he_regional_weight=he_regional_weight,
        use_focal_loss=True,
    )
    loss_fn.to(device)

    best_val = float('inf')
    no_improve = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n = 0
        for batch in train_loader:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)
            target = batch.pop('target')
            target_he = batch.pop('target_high_energy')
            target_he_g = batch.pop('target_he_global', None)
            target_he_r = batch.pop('target_he_regional', None)
            dist_to_face = batch.pop('dist_to_face', None)
            window_id = batch.pop('window_id', None)
            event_features = batch.pop('event_features', None)
            regional_event_features = batch.pop('regional_event_features', None)
            batch.pop('kde_grid_patch', None)
            batch.pop('lightweight_feat', None)
            batch.pop('target_support_pred', None)
            batch.pop('weights', None)
            batch.pop('rock_thickness', None)
            batch.pop('support_history', None)

            fwd_kwargs = {'micro_history': batch['micro_history']}
            if event_features is not None:
                fwd_kwargs['event_features'] = event_features
            if regional_event_features is not None:
                fwd_kwargs['regional_event_features'] = regional_event_features

            pred, _ = model(**fwd_kwargs)
            targets = {'main': target, 'high_energy': target_he}
            if target_he_g is not None:
                targets['he_global'] = target_he_g
            if target_he_r is not None:
                targets['he_regional'] = target_he_r

            loss, _ = loss_fn(pred, targets)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(target)
            n += len(target)

        # Validation
        model.eval()
        val_loss = 0
        vn = 0
        with torch.no_grad():
            for batch in val_loader:
                for k in batch:
                    if isinstance(batch[k], torch.Tensor):
                        batch[k] = batch[k].to(device)
                target = batch.pop('target')
                target_he = batch.pop('target_high_energy')
                target_he_g = batch.pop('target_he_global', None)
                target_he_r = batch.pop('target_he_regional', None)
                event_features = batch.pop('event_features', None)
                regional_event_features = batch.pop('regional_event_features', None)
                batch.pop('dist_to_face', None)
                batch.pop('window_id', None)
                batch.pop('kde_grid_patch', None)
                batch.pop('lightweight_feat', None)
                batch.pop('target_support_pred', None)
                batch.pop('weights', None)
                batch.pop('rock_thickness', None)
                batch.pop('support_history', None)

                fwd_kwargs = {'micro_history': batch['micro_history']}
                if event_features is not None:
                    fwd_kwargs['event_features'] = event_features
                if regional_event_features is not None:
                    fwd_kwargs['regional_event_features'] = regional_event_features

                pred, _ = model(**fwd_kwargs)
                targets = {'main': target, 'high_energy': target_he}
                if target_he_g is not None:
                    targets['he_global'] = target_he_g
                if target_he_r is not None:
                    targets['he_regional'] = target_he_r
                loss, _ = loss_fn(pred, targets)
                val_loss += loss.item() * len(target)
                vn += len(target)

        train_avg = total_loss / max(n, 1)
        val_avg = val_loss / max(vn, 1)
        scheduler.step(val_avg)

        if val_avg < best_val:
            best_val = val_avg
            no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if (epoch + 1) % 20 == 0 or epoch < 3:
            print(f'  Epoch {epoch+1}/{epochs}: train={train_avg:.4f} val={val_avg:.4f}')

        if no_improve >= patience:
            print(f'  Early stopping at epoch {epoch+1}')
            break

    if best_state:
        model.load_state_dict(best_state)
    return model


# ============================================================
# Evaluation
# ============================================================

def evaluate_model(model, test_loader, cell_count, scaler=None, device='cuda', threshold=0.5):
    """Evaluate all tasks: KDE, HE global, HE regional, support."""
    model.eval()
    all_pred_main, all_target_main = [], []
    all_pred_he_g, all_target_he_g = [], []
    all_pred_he_r, all_target_he_r = [], []
    all_wids = []

    with torch.no_grad():
        for batch in test_loader:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)
            target = batch.pop('target')
            target_he = batch.pop('target_high_energy')
            target_he_g = batch.pop('target_he_global', None)
            target_he_r = batch.pop('target_he_regional', None)
            wid = batch.pop('window_id', None)
            event_features = batch.pop('event_features', None)
            regional_event_features = batch.pop('regional_event_features', None)

            # Remove unused keys
            for k in ['dist_to_face', 'kde_grid_patch', 'lightweight_feat',
                       'target_support_pred', 'weights', 'rock_thickness',
                       'support_history']:
                batch.pop(k, None)

            fwd_kwargs = {'micro_history': batch['micro_history']}
            if event_features is not None:
                fwd_kwargs['event_features'] = event_features
            if regional_event_features is not None:
                fwd_kwargs['regional_event_features'] = regional_event_features

            pred, _ = model(**fwd_kwargs)

            all_pred_main.append(pred['main'].cpu().numpy())
            all_target_main.append(target.cpu().numpy())
            if 'he_global' in pred and target_he_g is not None:
                all_pred_he_g.append(pred['he_global'].cpu().numpy())
                all_target_he_g.append(target_he_g.cpu().numpy())
            if 'he_regional' in pred and target_he_r is not None:
                all_pred_he_r.append(pred['he_regional'].cpu().numpy())
                all_target_he_r.append(target_he_r.cpu().numpy())
            if wid is not None:
                all_wids.append(wid.cpu().numpy())

    metrics = {}

    # KDE regression
    pm = np.concatenate(all_pred_main).flatten()
    tm = np.concatenate(all_target_main).flatten()
    metrics['kde_r2_scaled'] = float(r2_score(tm, pm))
    metrics['kde_mse_scaled'] = float(mean_squared_error(tm, pm))

    if scaler is not None:
        n_f = scaler.n_features_in_
        dp = np.zeros((len(pm), n_f)); dp[:, 2] = pm
        dt = np.zeros((len(tm), n_f)); dt[:, 2] = tm
        rp = np.expm1(np.clip(scaler.inverse_transform(dp)[:, 2], -10, 20))
        rt = np.expm1(np.clip(scaler.inverse_transform(dt)[:, 2], -10, 20))
        rp = np.maximum(rp, 0); rt = np.maximum(rt, 0)
        metrics['kde_r2'] = float(r2_score(rt, rp))
        metrics['kde_mae'] = float(mean_absolute_error(rt, rp))

    # HE global & regional (per-window)
    sigmoid = lambda x: 1.0/(1.0+np.exp(-np.clip(x,-50,50)))

    if all_pred_he_g and all_wids:
        pg = np.concatenate(all_pred_he_g).flatten()
        tg = np.concatenate(all_target_he_g).flatten()
        wids = np.concatenate(all_wids).flatten()

        # Aggregate to window
        unique_w = np.unique(wids)
        n_windows = len(unique_w)
        wg, wtg = [], []
        for wid in unique_w:
            mask = wids == wid
            wg.append(pg[mask][0])
            wtg.append(tg[mask][0])
        wg = sigmoid(np.array(wg))
        wtg = np.array(wtg).astype(int)

        metrics['he_global_recall'] = float((wg[wtg==1] >= 0.5).mean()) if (wtg==1).any() else 0.0
        metrics['he_global_precision'] = float(wtg[wg >= 0.5].mean()) if (wg >= 0.5).any() else 0.0

    if all_pred_he_r and all_wids:
        pr = np.concatenate(all_pred_he_r)
        tr = np.concatenate(all_target_he_r)
        wids = np.concatenate(all_wids).flatten()

        unique_w = np.unique(wids)
        wr, wtr = [], []
        for wid in unique_w:
            mask = wids == wid
            wr.append(pr[mask][0])
            wtr.append(tr[mask][0])
        wr = sigmoid(np.array(wr))
        wtr = np.array(wtr).astype(int)

        # No gating for baselines, just direct threshold
        preds = (wr >= threshold).astype(int)
        tp = (preds & wtr).sum()
        fn = ((1-preds) & wtr).sum()
        fp = (preds & (1-wtr)).sum()
        metrics['he_regional_recall'] = float(tp / max(tp+fn, 1))
        metrics['he_regional_fa_rate'] = float(fp / max(fp+tp, 1))
        metrics['he_regional_precision'] = float(tp / max(tp+fp, 1))
        r = metrics['he_regional_recall']
        p = metrics['he_regional_precision']
        metrics['he_regional_f1'] = float(2*r*p / max(r+p, 1e-8))
        metrics['he_regional_tp'] = int(tp)
        metrics['he_regional_fn'] = int(fn)
        metrics['he_regional_fp'] = int(fp)

    return metrics


# ============================================================
# Configuration definitions
# ============================================================

CONFIGS = {
    # Group A: Baselines
    'A1': {'name': 'LSTM', 'encoder': 'lstm', 'group': 'A'},
    'A2': {'name': 'GRU', 'encoder': 'gru', 'group': 'A'},
    'A3': {'name': 'Transformer', 'encoder': 'transformer', 'group': 'A'},
    'A4': {'name': 'v21 (no cross-attn)', 'v21': True, 'use_cross_attention': False, 'group': 'A'},
    'A5': {'name': 'v21 (full, proposed)', 'v21': True, 'use_cross_attention': True, 'group': 'A'},

    # Group B: v21 Module Ablation
    'B1': {'name': 'v21 full (=A5)', 'v21': True, 'use_cross_attention': True, 'group': 'B'},
    'B2': {'name': 'v21 no cross-attn (=A4)', 'v21': True, 'use_cross_attention': False, 'group': 'B'},
    'B3': {'name': 'v21 no HE branch', 'v21': True, 'use_cross_attention': True,
            'he_global_weight': 0, 'he_regional_weight': 0, 'group': 'B'},
    'B4': {'name': 'v21 shared encoder', 'v21': True, 'use_cross_attention': True,
            'use_separate_he_encoder': False, 'group': 'B'},
    'B5': {'name': 'v21 no dist-to-face', 'v21': True, 'use_cross_attention': True,
            'no_dist': True, 'group': 'B'},
}

SEEDS = [42, 123, 456]


# ============================================================
# Main runner
# ============================================================

def run_single(config_id, seed, data_path=str(DATA_V21_JOBLIB)):
    """Run a single experiment configuration with given seed."""
    cfg = CONFIGS[config_id]
    set_seed(seed)
    print(f'\n{"="*70}')
    print(f'Config: {config_id} ({cfg["name"]}), Seed: {seed}')
    print(f'{"="*70}')

    # Check if result already exists
    result_path = os.path.join(OUT_DIR, f'{config_id}_seed{seed}.json')
    if os.path.exists(result_path):
        print(f'  Result already exists: {result_path}, skipping.')
        return

    # Load data
    from dataloader import SequenceDataset
    data = joblib.load(data_path)
    meta = data['meta']

    # Create dataloaders
    X_train, y_train = data['train'][0], data['train'][1]
    X_val, y_val = data['val'][0], data['val'][1]
    X_test, y_test = data['test'][0], data['test'][1]
    w_train = data.get('weights_train', np.ones((len(X_train), 1), dtype=np.float32))
    w_val = data.get('weights_val', np.ones((len(X_val), 1), dtype=np.float32))
    w_test = data.get('weights_test', np.ones((len(X_test), 1), dtype=np.float32))
    cell_count = meta['cell_count']

    ds_kwargs = dict(
        feature_ablation_config={'use_micro': True, 'use_support': False, 'use_rock': False},
        window_ids=data['window_ids']['train'],
        y_he_global=data['y_he_global']['train'],
        y_he_regional=data['y_he_regional']['train'],
        y_high_energy=data['y_high_energy']['train'],
        event_features=data['event_features']['train'],
        regional_event_features=data['regional_event_features']['train'],
    )
    train_ds = SequenceDataset(X_train, y_train, w_train, **ds_kwargs)
    ds_kwargs.update(window_ids=data['window_ids']['val'],
                     y_he_global=data['y_he_global']['val'],
                     y_he_regional=data['y_he_regional']['val'],
                     y_high_energy=data['y_high_energy']['val'],
                     event_features=data['event_features']['val'],
                     regional_event_features=data['regional_event_features']['val'])
    val_ds = SequenceDataset(X_val, y_val, w_val, **ds_kwargs)
    ds_kwargs.update(window_ids=data['window_ids']['test'],
                     y_he_global=data['y_he_global']['test'],
                     y_he_regional=data['y_he_regional']['test'],
                     y_high_energy=data['y_high_energy']['test'],
                     event_features=data['event_features']['test'],
                     regional_event_features=data['regional_event_features']['test'])
    test_ds = SequenceDataset(X_test, y_test, w_test, **ds_kwargs)

    bs = 2048
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)

    # Build model
    if cfg.get('v21'):
        from models.EnhancedDualPathTransformerPredictor_v21_multitask import (
            EnhancedDualPathTransformerPredictor_v21, V21WithDist
        )
        base_model = EnhancedDualPathTransformerPredictor_v21(
            time_steps=15, d_model=64, nhead=4, num_layers=4, dropout=0.2,
            num_timesteps_output=1, pred_days=12,
            num_support_features=29, num_stations=16,
            support_d_model=64, support_nhead=4, support_num_layers=2, support_dropout=0.2,
            use_shared_encoder=False,
            use_cross_attention=cfg.get('use_cross_attention', True),
            use_separate_he_encoder=cfg.get('use_separate_he_encoder', True),
            he_split_layer=2, he_num_layers=2,
            n_he_regions=30, n_event_features=14,
            use_cnn_he=True, cnn_he_dim=48, cnn_he_gru_dim=96, cnn_he_dropout=0.2,
        ).to(device)
        if cfg.get('no_dist'):
            model = base_model  # No V21WithDist wrapper
        else:
            model = V21WithDist(base_model, d_model=64).to(device)

        # For v21, use the full training pipeline
        print('  Training v21 model (simplified pipeline)...')
        he_gw = cfg.get('he_global_weight', 2.0)
        he_rw = cfg.get('he_regional_weight', 1.0)
        model = train_baseline(model, train_loader, val_loader, epochs=80, lr=5e-5,
                               patience=15, device=device,
                               he_weight=1.0, he_regional_weight=he_rw)
    else:
        model = BaselineMicroHE(encoder_type=cfg['encoder'], hidden_size=64,
                                 num_layers=2, dropout=0.1, n_he_regions=30).to(device)
        print(f'  Training {cfg["encoder"]} baseline...')
        model = train_baseline(model, train_loader, val_loader, epochs=150, lr=5e-4,
                               patience=25, device=device)

    # Evaluate
    scaler_path = str(SCALER_JOBLIB)
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    metrics = evaluate_model(model, test_loader, cell_count, scaler=scaler, device=device)

    # Save
    result = {
        'config_id': config_id,
        'config_name': cfg['name'],
        'group': cfg['group'],
        'seed': seed,
        'timestamp': datetime.now().isoformat(),
        'metrics': metrics,
    }
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'  Saved: {result_path}')
    print(f'  KDE R2={metrics.get("kde_r2_scaled", "N/A"):.4f}, '
          f'HE Recall={metrics.get("he_regional_recall", "N/A")}, '
          f'HE FA={metrics.get("he_regional_fa_rate", "N/A")}')
    return result


def generate_summary():
    """Generate summary CSV from all results."""
    results = []
    for f in sorted(Path(OUT_DIR).glob('*.json')):
        if f.name == 'group_c_he_ablation.json':
            continue
        if f.name == 'summary.json':
            continue
        with open(f) as fh:
            results.append(json.load(fh))

    if not results:
        print('No results found.')
        return

    # Group by config
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in results:
        grouped[r['config_id']].append(r)

    print(f'\n{"="*100}')
    print('SUMMARY (mean +/- std across seeds)')
    print(f'{"="*100}')
    print(f'{"Config":<30} {"KDE R2":>10} {"HE Recall":>12} {"HE FA":>10} {"HE Prec":>10} {"HE F1":>10} {"Seeds":>6}')
    print('-' * 100)

    summary = {}
    for cid in sorted(grouped.keys()):
        runs = grouped[cid]
        m_list = [r['metrics'] for r in runs]
        name = runs[0]['config_name']
        n = len(runs)

        def stat(key):
            vals = [m.get(key, 0) for m in m_list]
            return np.mean(vals), np.std(vals)

        kr2_m, kr2_s = stat('kde_r2_scaled')
        hr_m, hr_s = stat('he_regional_recall')
        hf_m, hf_s = stat('he_regional_fa_rate')
        hp_m, hp_s = stat('he_regional_precision')
        hf1_m, hf1_s = stat('he_regional_f1')

        print(f'{cid}: {name:<24} {kr2_m:>7.4f}+/-{kr2_s:.4f} '
              f'{hr_m:>7.4f}+/-{hr_s:.4f} '
              f'{hf_m:>7.4f}+/-{hf_s:.4f} '
              f'{hp_m:>7.4f}+/-{hp_s:.4f} '
              f'{hf1_m:>7.4f}+/-{hf1_s:.4f} {n:>4}')

        summary[cid] = {
            'name': name,
            'n_seeds': n,
            'kde_r2': f'{kr2_m:.4f}+/-{kr2_s:.4f}',
            'he_recall': f'{hr_m:.4f}+/-{hr_s:.4f}',
            'he_fa': f'{hf_m:.4f}+/-{hf_s:.4f}',
            'he_precision': f'{hp_m:.4f}+/-{hp_s:.4f}',
            'he_f1': f'{hf1_m:.4f}+/-{hf1_s:.4f}',
        }

    with open(os.path.join(OUT_DIR, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\nSummary saved to {OUT_DIR}/summary.json')


# ============================================================
# Entry point
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', type=str, default=None, help='Experiment group: A, B')
    parser.add_argument('--config', type=str, default=None, help='Config ID: A1, A2, ..., B5')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--all', action='store_true', help='Run all configs in group')
    parser.add_argument('--summary', action='store_true', help='Generate summary table')
    args = parser.parse_args()

    if args.summary:
        generate_summary()
    elif args.config and args.seed:
        run_single(args.config, args.seed)
    elif args.group and args.all:
        configs = [k for k, v in CONFIGS.items() if v['group'] == args.group]
        for cid in configs:
            for seed in SEEDS:
                try:
                    run_single(cid, seed)
                except Exception as e:
                    print(f'ERROR: {cid} seed={seed}: {e}')
                    import traceback
                    traceback.print_exc()
    elif args.config:
        for seed in SEEDS:
            run_single(args.config, seed)
    else:
        parser.print_help()
