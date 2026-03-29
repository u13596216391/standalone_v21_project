"""
Experiment Group C: HE Regional Prediction Ablation
7 configurations, no retraining needed - just different gating/path/threshold strategies.
"""
import sys, os, json, numpy as np, joblib, torch, yaml, pandas as pd
from core.data_paths import DATA_V21_JOBLIB, SCALER_JOBLIB, BEST_MODEL_PTH, SUPPORT_CSV, CONFIG_YAML
import torch.nn as nn
from pathlib import Path
from datetime import datetime

import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))
from models.EnhancedDualPathTransformerPredictor_v21_multitask import (
    EnhancedDualPathTransformerPredictor_v21, V21WithDist
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

# ============================================================
# 1. Load data & model
# ============================================================
print('=== Loading data ===')
data = joblib.load(str(DATA_V21_JOBLIB))
X_test = data['test'][0]
y_he_regional_test = data['y_he_regional']['test']
y_he_global_test = data['y_he_global']['test']
event_features_test = data['event_features']['test']
regional_event_features_test = data['regional_event_features']['test']
window_ids_test = data['window_ids']['test']

meta = data['meta']
common_days = data['common_days']
cell_count = meta['cell_count']
n_test_windows = len(X_test) // cell_count
H, W = meta['grid_shape']
history_days = meta['history_days']

print(f'Test: {n_test_windows} windows, {len(X_test)} samples')

# Build KDE patches for CNN path
print('Building KDE patches...')
with open(str(CONFIG_YAML), 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
base_y = cfg['spatial_params']['base_y']
prog = pd.read_csv(cfg['data_paths']['progress_file'], encoding='utf-8')
prog.columns = ['date', 'daily_advance', 'cumulative_advance', 'roll7_advance']
prog['date'] = pd.to_datetime(prog['date']).dt.date
prog = prog.set_index('date')

face_y = np.zeros(len(common_days))
for i, day in enumerate(common_days):
    if day in prog.index:
        face_y[i] = base_y + prog.loc[day, 'cumulative_advance']
    elif i > 0:
        face_y[i] = face_y[i - 1]

grid_y = meta['grid_y']
cell_y_col = grid_y[:, 0]
CROP_ROWS = 30

def find_face_row(fy):
    return np.argmin(np.abs(cell_y_col - fy))

unique_wids = np.unique(window_ids_test)
n_w = len(unique_wids)
kde_patches = np.zeros((n_w, history_days, CROP_ROWS, W), dtype=np.float32)
wid_to_idx = {}

for pi, wid in enumerate(unique_wids):
    wid_to_idx[int(wid)] = pi
    mask = (window_ids_test == wid)
    first_idx = np.where(mask)[0][0]
    day_idx = min(int(wid) + history_days - 1, len(face_y) - 1)
    face_row = find_face_row(face_y[day_idx])
    row_start = max(0, face_row - 10)
    row_end = min(H, face_row + 20)
    actual = min(row_end - row_start, CROP_ROWS)
    for t in range(history_days):
        kde_flat = X_test[first_idx:first_idx+cell_count, t, 2]
        if len(kde_flat) == cell_count:
            kde_patches[pi, t, :actual] = kde_flat.reshape(H, W)[row_start:row_start+actual]

# Lightweight features
print('Building lightweight features...')
support_file = str(SUPPORT_CSV)
support_df = pd.read_csv(support_file, encoding='utf-8')
support_df.columns = ['station', 'time', 'advance', 'pressure']
support_df['time'] = pd.to_datetime(support_df['time'])
support_df['date'] = support_df['time'].dt.date

lw_features = []
prev_p, prev_a = None, None
for day in common_days:
    dd = support_df[support_df['date'] == day]
    cp = dd['pressure'].mean() if len(dd) > 0 else None
    ca = prog.loc[day, 'daily_advance'] if day in prog.index else None
    pr_rate = (cp - prev_p) / prev_p if prev_p and cp and prev_p > 0 else 0.0
    ad_rate = (ca - prev_a) / prev_a if prev_a and ca and prev_a > 0 else 0.0
    lw_features.append([pr_rate, ad_rate])
    if cp is not None: prev_p = cp
    if ca is not None: prev_a = ca
lw_features = np.array(lw_features, dtype=np.float32)

lw_window = np.zeros((n_w, history_days, 2), dtype=np.float32)
for pi, wid in enumerate(unique_wids):
    s = int(wid)
    lw_window[pi] = lw_features[s:s+history_days]

# Load model
print('Loading model...')
base = EnhancedDualPathTransformerPredictor_v21(
    time_steps=15, d_model=64, nhead=4, num_layers=4, dropout=0.2,
    num_timesteps_output=1, pred_days=12, num_support_features=29, num_stations=16,
    support_d_model=64, support_nhead=4, support_num_layers=2, support_dropout=0.2,
    use_shared_encoder=False, use_cross_attention=True,
    use_separate_he_encoder=True, he_split_layer=2, he_num_layers=2,
    n_he_regions=30, n_event_features=14,
    use_cnn_he=True, cnn_he_dim=48, cnn_he_gru_dim=96, cnn_he_dropout=0.2,
).to(device)
model = V21WithDist(base, d_model=64).to(device)
sd = torch.load(str(BEST_MODEL_PTH), map_location=device)
model.load_state_dict(sd, strict=False)
matched = sum(1 for k in sd if k in dict(model.named_parameters()))
print(f'Model loaded: {matched}/{len(list(model.named_parameters()))} params matched')
model.eval()

# ============================================================
# 2. Run inference on both paths
# ============================================================
print('\n=== Running inference ===')
X_micro = X_test[:, :, 2]
kde_t = torch.tensor(kde_patches, dtype=torch.float32, device=device)
lw_t = torch.tensor(lw_window, dtype=torch.float32, device=device)

BS = 4096
n_batches = (len(X_test) + BS - 1) // BS

# Fallback path (no KDE patch)
fb_global, fb_regional = [], []
with torch.no_grad():
    for bi in range(n_batches):
        i, j = bi * BS, min((bi + 1) * BS, len(X_test))
        p, _ = model(
            micro_history=torch.tensor(X_micro[i:j], dtype=torch.float32, device=device),
            event_features=torch.tensor(event_features_test[i:j], dtype=torch.float32, device=device),
            regional_event_features=torch.tensor(regional_event_features_test[i:j], dtype=torch.float32, device=device),
        )
        fb_global.append(p['he_global'].cpu().numpy())
        fb_regional.append(p['he_regional'].cpu().numpy())
fb_global = np.concatenate(fb_global).flatten()
fb_regional = np.concatenate(fb_regional)
print(f'  Fallback path done: global={fb_global.shape}, regional={fb_regional.shape}')

# CNN path (with KDE patch + lightweight)
cn_global, cn_regional = [], []
with torch.no_grad():
    for bi in range(n_batches):
        i, j = bi * BS, min((bi + 1) * BS, len(X_test))
        bx = torch.tensor(X_micro[i:j], dtype=torch.float32, device=device)
        bef = torch.tensor(event_features_test[i:j], dtype=torch.float32, device=device)
        bref = torch.tensor(regional_event_features_test[i:j], dtype=torch.float32, device=device)
        bwids = torch.tensor(window_ids_test[i:j], dtype=torch.long, device=device)

        uwids = torch.unique(bwids)
        kde_list, lw_list = [], []
        for wid in uwids:
            pidx = wid_to_idx.get(int(wid.item()))
            if pidx is not None:
                kde_list.append(kde_t[pidx])
                lw_list.append(lw_t[pidx])

        if kde_list:
            bkde = torch.stack(kde_list)
            blw = torch.stack(lw_list)
            w2l = {int(wid.item()): idx for idx, wid in enumerate(uwids)}
            sidx = [w2l.get(int(wid.item()), 0) for wid in bwids]
            skde = bkde[sidx]
            slw = blw[sidx]

            p, _ = model(micro_history=bx, event_features=bef,
                         regional_event_features=bref,
                         kde_grid_patch=skde, window_id=bwids, lightweight_feat=slw)
            cn_global.append(p['he_global'].cpu().numpy())
            cn_regional.append(p['he_regional'].cpu().numpy())

cn_global = np.concatenate(cn_global).flatten()
cn_regional = np.concatenate(cn_regional)
print(f'  CNN path done: global={cn_global.shape}, regional={cn_regional.shape}')

# CNN path without lightweight (for C4/C5 - CNN only, no lightweight)
cn_nolw_regional = []
with torch.no_grad():
    for bi in range(n_batches):
        i, j = bi * BS, min((bi + 1) * BS, len(X_test))
        bx = torch.tensor(X_micro[i:j], dtype=torch.float32, device=device)
        bef = torch.tensor(event_features_test[i:j], dtype=torch.float32, device=device)
        bref = torch.tensor(regional_event_features_test[i:j], dtype=torch.float32, device=device)
        bwids = torch.tensor(window_ids_test[i:j], dtype=torch.long, device=device)

        uwids = torch.unique(bwids)
        kde_list = []
        for wid in uwids:
            pidx = wid_to_idx.get(int(wid.item()))
            if pidx is not None:
                kde_list.append(kde_t[pidx])

        if kde_list:
            bkde = torch.stack(kde_list)
            w2l = {int(wid.item()): idx for idx, wid in enumerate(uwids)}
            sidx = [w2l.get(int(wid.item()), 0) for wid in bwids]
            skde = bkde[sidx]

            p, _ = model(micro_history=bx, event_features=bef,
                         regional_event_features=bref,
                         kde_grid_patch=skde, window_id=bwids)
            cn_nolw_regional.append(p['he_regional'].cpu().numpy())

cn_nolw_regional = np.concatenate(cn_nolw_regional)
print(f'  CNN path (no lightweight) done: {cn_nolw_regional.shape}')

# ============================================================
# 3. Aggregate to window level (first cell per window)
# ============================================================
def agg_windows(pred_g, pred_r):
    wg = np.array([pred_g[w * cell_count] for w in range(n_test_windows)])
    wr = np.array([pred_r[w * cell_count] for w in range(n_test_windows)])
    return wg, wr

tgt_g = np.array([y_he_global_test[w * cell_count] for w in range(n_test_windows)])
tgt_r = np.array([y_he_regional_test[w * cell_count] for w in range(n_test_windows)])

fb_wg, fb_wr = agg_windows(fb_global, fb_regional)
cn_wg, cn_wr = agg_windows(cn_global, cn_regional)
_, cn_nolw_wr = agg_windows(cn_global, cn_nolw_regional)

sigmoid = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))
tgt_int = tgt_r.astype(int)

# ============================================================
# 4. Evaluate 7 configurations
# ============================================================
def evaluate(prob_r, name, threshold=0.5):
    preds = (prob_r >= threshold).astype(int)
    tp = (preds & tgt_int).sum()
    fn = ((1 - preds) & tgt_int).sum()
    fp = (preds & (1 - tgt_int)).sum()
    tn = ((1 - preds) & (1 - tgt_int)).sum()
    recall = tp / max(tp + fn, 1)
    fa = fp / max(fp + tp, 1)
    prec = tp / max(tp + fp, 1)

    # Per X-zone
    xz_results = {}
    for xz in range(5):
        cols = [yb * 5 + xz for yb in range(6)]
        xtp = (preds[:, cols] & tgt_int[:, cols]).sum()
        xfn = ((1 - preds[:, cols]) & tgt_int[:, cols]).sum()
        xfp = (preds[:, cols] & (1 - tgt_int[:, cols])).sum()
        xr = xtp / max(xtp + xfn, 1)
        xp = xtp / max(xtp + xfp, 1)
        xz_results[f'xzone_{xz+1}'] = {
            'tp': int(xtp), 'fn': int(xfn), 'fp': int(xfp),
            'recall': float(xr), 'precision': float(xp)
        }

    result = {
        'name': name,
        'threshold': threshold,
        'tp': int(tp), 'fn': int(fn), 'fp': int(fp), 'tn': int(tn),
        'recall': float(recall),
        'false_alarm_rate': float(fa),
        'precision': float(prec),
        'f1': float(2 * prec * recall / max(prec + recall, 1e-8)),
        'per_xzone': xz_results,
    }
    return result

def apply_gating(prob_g, prob_r, mode='none'):
    if mode == 'none':
        return prob_r.copy()
    elif mode == 'soft':
        return prob_r * prob_g[:, None]
    elif mode == 'hard':
        gated = prob_r.copy()
        for w in range(n_test_windows):
            if prob_g[w] < 0.5:
                gated[w, :] = 0.0
        return gated

print('\n' + '=' * 80)
print('EXPERIMENT GROUP C: HE REGIONAL PREDICTION ABLATION')
print('=' * 80)

results = []

# he_global metrics (same for all configs)
pg = sigmoid(fb_wg)
he_global_metrics = {
    'he_global_recall': float((pg[tgt_g.flatten() > 0.5] >= 0.5).mean()) if (tgt_g > 0.5).any() else 0,
    'he_global_precision': float(tgt_g.flatten()[(pg >= 0.5)].mean()) if (pg >= 0.5).any() else 0,
    'he_global_auc': float(np.mean([1.0 if pg[i] >= 0.5 and tgt_g[i] > 0.5 or pg[i] < 0.5 and tgt_g[i] < 0.5 else 0.0 for i in range(n_test_windows)])),
}

# C1: Fallback + no gating
pr_fb = sigmoid(fb_wr)
r = evaluate(apply_gating(pg, pr_fb, 'none'), 'C1: Fallback + No Gate')
results.append(r)

# C2: Fallback + soft gating
r = evaluate(apply_gating(pg, pr_fb, 'soft'), 'C2: Fallback + Soft Gate')
results.append(r)

# C3: Fallback + hard gating
r = evaluate(apply_gating(pg, pr_fb, 'hard'), 'C3: Fallback + Hard Gate')
results.append(r)

# C4: CNN + no gating (no lightweight)
pr_cn_nolw = sigmoid(cn_nolw_wr)
r = evaluate(apply_gating(pg, pr_cn_nolw, 'none'), 'C4: CNN + No Gate')
results.append(r)

# C5: CNN + hard gating (no lightweight)
r = evaluate(apply_gating(pg, pr_cn_nolw, 'hard'), 'C5: CNN + Hard Gate')
results.append(r)

# C6: CNN + hard gating + lightweight
pr_cn = sigmoid(cn_wr)
r = evaluate(apply_gating(pg, pr_cn, 'hard'), 'C6: CNN + Hard Gate + Lightweight')
results.append(r)

# C7: CNN + hard gating + lightweight + threshold=0.34
r = evaluate(apply_gating(pg, pr_cn, 'hard'), 'C7: CNN + Hard Gate + LW + th=0.34', threshold=0.34)
results.append(r)

# ============================================================
# 5. Print results
# ============================================================
print(f'\nhe_global: Recall={he_global_metrics["he_global_recall"]:.4f}, '
      f'Precision={he_global_metrics["he_global_precision"]:.4f}')

print(f'\n{"Config":<42} {"Recall":>8} {"FA Rate":>8} {"Prec":>8} {"F1":>8} {"TP":>4} {"FN":>4} {"FP":>4}')
print('-' * 95)
for r in results:
    print(f'{r["name"]:<42} {r["recall"]:>8.4f} {r["false_alarm_rate"]:>8.4f} '
          f'{r["precision"]:>8.4f} {r["f1"]:>8.4f} {r["tp"]:>4} {r["fn"]:>4} {r["fp"]:>4}')

print('\n--- Per X-zone (Recall / Precision) ---')
header = f'{"Config":<42}'
for xz in range(1, 6):
    header += f' {"X-zone "+str(xz):>14}'
print(header)
print('-' * 115)
for r in results:
    line = f'{r["name"]:<42}'
    for xz in range(1, 6):
        xd = r['per_xzone'][f'xzone_{xz}']
        line += f' {xd["recall"]:.2f}/{xd["precision"]:.2f}'
        line += ' ' * (14 - len(f'{xd["recall"]:.2f}/{xd["precision"]:.2f}'))
    print(line)

# ============================================================
# 6. Save results
# ============================================================
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'comprehensive_ablation')
os.makedirs(out_dir, exist_ok=True)

output = {
    'experiment_group': 'C',
    'description': 'HE Regional Prediction Ablation: gating strategies, CNN vs fallback, lightweight features, threshold optimization',
    'timestamp': datetime.now().isoformat(),
    'model_path': str(BEST_MODEL_PTH),
    'test_windows': n_test_windows,
    'he_global_metrics': he_global_metrics,
    'configurations': results,
}

with open(os.path.join(out_dir, 'group_c_he_ablation.json'), 'w', encoding='utf-8') as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print(f'\nResults saved to {out_dir}/group_c_he_ablation.json')
print('Done!')
