"""
测试新训练的v21模型（带CNN + 轻量级特征）
"""
import sys, os, numpy as np, joblib, torch, yaml, pandas as pd
from core.data_paths import DATA_V21_JOBLIB, SCALER_JOBLIB, BEST_MODEL_PTH, SUPPORT_CSV, CONFIG_YAML
import torch.nn as nn
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'core'))
from models.EnhancedDualPathTransformerPredictor_v21_multitask import EnhancedDualPathTransformerPredictor_v21

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print('=== Step 1: Load data ===')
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
grid_y = meta['grid_y']
cell_y_col = grid_y[:, 0]

print(f'Test windows: {n_test_windows}')
print(f'Test samples: {len(X_test)}')

print('\n=== Step 2: Build KDE patches ===')
with open(os.path.join(os.path.dirname(__file__), '..', 'core', 'config.yaml'), 'r', encoding='utf-8') as f:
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

CROP_ROWS = 30
def find_face_row(face_y_val):
    return np.argmin(np.abs(cell_y_col - face_y_val))

# Build test KDE patches
unique_wids = np.unique(window_ids_test)
n_w = len(unique_wids)
kde_patches = np.zeros((n_w, history_days, CROP_ROWS, W), dtype=np.float32)
wid_to_idx = {}

for pi, wid in enumerate(unique_wids):
    wid_to_idx[int(wid)] = pi
    mask = (window_ids_test == wid)
    first_idx = np.where(mask)[0][0]

    day_idx = min(int(wid) + history_days - 1, len(face_y) - 1)
    fy = face_y[day_idx]
    face_row = find_face_row(fy)
    row_start = max(0, face_row - 10)
    row_end = min(H, face_row + 20)
    actual = min(row_end - row_start, CROP_ROWS)

    for t in range(history_days):
        kde_flat = X_test[first_idx:first_idx+cell_count, t, 2]
        if len(kde_flat) == cell_count:
            kde_2d = kde_flat.reshape(H, W)
            kde_patches[pi, t, :actual] = kde_2d[row_start:row_start+actual]

print(f'KDE patches: {kde_patches.shape}')

print('\n=== Step 3: Extract lightweight features ===')
support_file = str(SUPPORT_CSV)
support_df = pd.read_csv(support_file, encoding='utf-8')
support_df.columns = ['station', 'time', 'advance', 'pressure']
support_df['time'] = pd.to_datetime(support_df['time'])
support_df['date'] = support_df['time'].dt.date

lightweight_features = []
prev_pressure = None
prev_advance = None

for day in common_days:
    day_data = support_df[support_df['date'] == day]
    curr_pressure = day_data['pressure'].mean() if len(day_data) > 0 else None
    curr_advance = prog.loc[day, 'daily_advance'] if day in prog.index else None

    pressure_rate = 0.0
    advance_rate = 0.0

    if prev_pressure is not None and curr_pressure is not None and prev_pressure > 0:
        pressure_rate = (curr_pressure - prev_pressure) / prev_pressure
    if prev_advance is not None and curr_advance is not None and prev_advance > 0:
        advance_rate = (curr_advance - prev_advance) / prev_advance

    lightweight_features.append([pressure_rate, advance_rate])

    if curr_pressure is not None:
        prev_pressure = curr_pressure
    if curr_advance is not None:
        prev_advance = curr_advance

lightweight_features = np.array(lightweight_features, dtype=np.float32)

# Build per-window lightweight features
lightweight_window = np.zeros((n_w, history_days, 2), dtype=np.float32)
lightweight_wid_to_idx = {}
for pi, wid in enumerate(unique_wids):
    lightweight_wid_to_idx[int(wid)] = pi
    start_day = int(wid)
    end_day = start_day + history_days
    lightweight_window[pi] = lightweight_features[start_day:end_day]

print(f'Lightweight features: {lightweight_window.shape}')

print('\n=== Step 4: Load model ===')
model = EnhancedDualPathTransformerPredictor_v21(
    time_steps=15, d_model=64, nhead=4, num_layers=4, dropout=0.2,
    num_timesteps_output=1, pred_days=12,
    num_support_features=29, num_stations=16,
    support_d_model=64, support_nhead=4, support_num_layers=2, support_dropout=0.2,
    use_shared_encoder=False, use_cross_attention=True,
    use_separate_he_encoder=True, he_split_layer=2, he_num_layers=2,
    n_he_regions=30, n_event_features=14,
    use_cnn_he=True, cnn_he_dim=48, cnn_he_gru_dim=96, cnn_he_dropout=0.2,
).to(device)

from models.EnhancedDualPathTransformerPredictor_v21_multitask import V21WithDist
model = V21WithDist(model, d_model=64).to(device)
state_dict = torch.load(str(BEST_MODEL_PTH), map_location=device)
model.load_state_dict(state_dict, strict=False)
loaded = sum(1 for k in state_dict if k in dict(model.named_parameters()))
total = sum(1 for _ in model.named_parameters())
print(f'Model loaded: {loaded}/{total} parameters matched')
model.eval()

print('\n=== Step 5: Inference with CNN + lightweight features ===')
X_test_micro = X_test[:, :, 2]
kde_patches_tensor = torch.tensor(kde_patches, dtype=torch.float32, device=device)
lightweight_tensor = torch.tensor(lightweight_window, dtype=torch.float32, device=device)

all_pred_he_global = []
all_pred_he_regional = []

# Process in batches, model will handle deduplication
BATCH_SIZE = 2048
n_batches = (len(X_test) + BATCH_SIZE - 1) // BATCH_SIZE

print(f'Processing {n_batches} batches...')
with torch.no_grad():
    for bi in range(n_batches):
        i = bi * BATCH_SIZE
        j = min(i + BATCH_SIZE, len(X_test))

        batch_x = torch.tensor(X_test_micro[i:j], dtype=torch.float32, device=device)
        batch_ef = torch.tensor(event_features_test[i:j], dtype=torch.float32, device=device)
        batch_ref = torch.tensor(regional_event_features_test[i:j], dtype=torch.float32, device=device)
        batch_wids = torch.tensor(window_ids_test[i:j], dtype=torch.long, device=device)

        # Get unique windows in this batch
        unique_wids = torch.unique(batch_wids)
        batch_kde_list = []
        batch_lightweight_list = []

        for wid in unique_wids:
            patch_idx = wid_to_idx.get(int(wid.item()))
            if patch_idx is not None:
                batch_kde_list.append(kde_patches_tensor[patch_idx])
                batch_lightweight_list.append(lightweight_tensor[patch_idx])

        if len(batch_kde_list) > 0:
            # Stack patches for unique windows
            batch_kde = torch.stack(batch_kde_list)
            batch_lightweight = torch.stack(batch_lightweight_list)

            # Map each sample to its patch
            wid_to_local_idx = {int(wid.item()): idx for idx, wid in enumerate(unique_wids)}
            sample_kde_indices = [wid_to_local_idx.get(int(wid.item()), 0) for wid in batch_wids]

            sample_kde = batch_kde[sample_kde_indices]
            sample_lightweight = batch_lightweight[sample_kde_indices]

            pred, aux = model(
                micro_history=batch_x,
                event_features=batch_ef,
                regional_event_features=batch_ref,
                kde_grid_patch=sample_kde,
                window_id=batch_wids,
                lightweight_feat=sample_lightweight
            )

            if 'he_global' in pred:
                all_pred_he_global.append(pred['he_global'].cpu().numpy())
            if 'he_regional' in pred:
                all_pred_he_regional.append(pred['he_regional'].cpu().numpy())

        if (bi + 1) % 10 == 0:
            print(f'  Batch {bi+1}/{n_batches} done')

pred_he_global = np.concatenate(all_pred_he_global, axis=0)
pred_he_regional = np.concatenate(all_pred_he_regional, axis=0)

print(f'\nhe_global predictions: {pred_he_global.shape}')
print(f'he_regional predictions: {pred_he_regional.shape}')

print('\n=== Step 6: Aggregate to window level ===')
window_pred_global = np.zeros(n_test_windows)
window_pred_regional = np.zeros((n_test_windows, 30))
window_target_global = np.zeros(n_test_windows)
window_target_regional = np.zeros((n_test_windows, 30))

for w in range(n_test_windows):
    start = w * cell_count
    end = start + cell_count
    window_pred_global[w] = pred_he_global[start:end].mean()
    window_pred_regional[w] = pred_he_regional[start:end].max(axis=0)
    window_target_global[w] = y_he_global_test[start]
    window_target_regional[w] = y_he_regional_test[start]

print('\n=== Step 7: Evaluate results ===')
prob_global = 1.0 / (1.0 + np.exp(-np.clip(window_pred_global, -50, 50)))
prob_regional = 1.0 / (1.0 + np.exp(-np.clip(window_pred_regional, -50, 50)))

# Hard gating + optimized threshold
REGIONAL_THRESHOLD = 0.34
hard_gated_regional = prob_regional.copy()
for w in range(n_test_windows):
    if prob_global[w] < 0.5:
        hard_gated_regional[w, :] = 0.0
hard_preds = (hard_gated_regional >= REGIONAL_THRESHOLD).astype(int)

target_int = window_target_regional.astype(int)

tp = (hard_preds & target_int).sum()
fn = ((1 - hard_preds) & target_int).sum()
fp = (hard_preds & (1 - target_int)).sum()
tn = ((1 - hard_preds) & (1 - target_int)).sum()

recall = tp / max(tp + fn, 1)
precision = tp / max(tp + fp, 1)
fa_rate = fp / max(fp + tp, 1)

print(f'\nNew model (CNN + lightweight features + hard gating):')
print(f'  Recall: {recall:.4f} ({tp}/{tp+fn})')
print(f'  False alarm rate: {fa_rate:.4f} ({fp}/{fp+tp})')
print(f'  Precision: {precision:.4f}')
print(f'  TP={tp} FN={fn} FP={fp} TN={tn}')

print('\n=== Per X-zone analysis ===')
for xz in range(5):
    cols = [yb * 5 + xz for yb in range(6)]
    tp_xz = (hard_preds[:, cols] & target_int[:, cols]).sum()
    fn_xz = ((1 - hard_preds[:, cols]) & target_int[:, cols]).sum()
    fp_xz = (hard_preds[:, cols] & (1 - target_int[:, cols])).sum()
    recall_xz = tp_xz / max(tp_xz + fn_xz, 1)
    prec_xz = tp_xz / max(tp_xz + fp_xz, 1)
    print(f'X-zone {xz+1}: TP={tp_xz} FN={fn_xz} FP={fp_xz} Recall={recall_xz:.2f} Precision={prec_xz:.2f}')

print('\nDone!')
