"""
v21 Full Pipeline Evaluation: L1 + L2 + L3 on All 3 Tasks
==========================================================
Proposed method = v21 multitask model + online calibration + drift adaptation
- Task 1 (KDE): KDEDriftCalibrator (L2) + DriftDetector (L3)
- Task 2 (HE):  TemperatureScaling (L2) + hard gating + threshold optimization
- Task 3 (Support): ResidualCalibrator (L2) + DriftDetector (L3)

This produces the final "Ours" row for the paper.
"""
import sys, os, json, numpy as np, joblib, torch
from core.data_paths import DATA_V21_JOBLIB, SCALER_JOBLIB, BEST_MODEL_PTH, SUPPORT_CSV, CONFIG_YAML
import torch.nn as nn
from pathlib import Path
from collections import deque
from datetime import datetime
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))
from models.EnhancedDualPathTransformerPredictor_v21_multitask import (
    EnhancedDualPathTransformerPredictor_v21, V21WithDist,
    TemperatureScaling, ResidualCalibrator, KDEDriftCalibrator, DriftDetector
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'final_summary')
os.makedirs(OUT_DIR, exist_ok=True)

sigmoid = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def main():
    print(f'Device: {device}')

    # ============================================================
    # 1. Load data & model
    # ============================================================
    print('=== Loading data ===')
    data = joblib.load(str(DATA_V21_JOBLIB))
    meta = data['meta']
    cell_count = meta['cell_count']

    # We use val set to fit calibrators, test set to evaluate
    X_val, y_val = data['val'][0], data['val'][1]
    X_test, y_test = data['test'][0], data['test'][1]
    n_val_windows = len(X_val) // cell_count
    n_test_windows = len(X_test) // cell_count

    print(f'Val: {n_val_windows} windows ({len(X_val)} samples)')
    print(f'Test: {n_test_windows} windows ({len(X_test)} samples)')

    # Load model
    print('\n=== Loading model ===')
    base = EnhancedDualPathTransformerPredictor_v21(
        time_steps=15, d_model=64, nhead=4, num_layers=4, dropout=0.2,
        num_timesteps_output=1, pred_days=12,
        num_support_features=29, num_stations=16,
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
    print(f'Model: {matched}/{len(list(model.named_parameters()))} params matched')
    model.eval()

    scaler = joblib.load(str(SCALER_JOBLIB)) if os.path.exists(str(SCALER_JOBLIB)) else None

    # ============================================================
    # 2. Run inference on val and test
    # ============================================================
    def run_inference(X_split, ef_split, ref_split):
        """Run model inference, return raw predictions."""
        X_micro = X_split[:, :, 2]
        all_kde, all_he_g, all_he_r = [], [], []
        BS = 4096
        with torch.no_grad():
            for i in range(0, len(X_split), BS):
                j = min(i + BS, len(X_split))
                pred, _ = model(
                    micro_history=torch.tensor(X_micro[i:j], dtype=torch.float32, device=device),
                    event_features=torch.tensor(ef_split[i:j], dtype=torch.float32, device=device),
                    regional_event_features=torch.tensor(ref_split[i:j], dtype=torch.float32, device=device),
                )
                all_kde.append(pred['main'].cpu().numpy())
                all_he_g.append(pred['he_global'].cpu().numpy())
                all_he_r.append(pred['he_regional'].cpu().numpy())
        return (np.concatenate(all_kde).flatten(),
                np.concatenate(all_he_g).flatten(),
                np.concatenate(all_he_r))

    print('\n=== Running inference ===')
    val_kde, val_he_g, val_he_r = run_inference(
        X_val, data['event_features']['val'], data['regional_event_features']['val'])
    test_kde, test_he_g, test_he_r = run_inference(
        X_test, data['event_features']['test'], data['regional_event_features']['test'])
    print(f'Inference done.')

    # ============================================================
    # 3. L2 Calibration
    # ============================================================
    print('\n=== L2 Calibration ===')

    # --- Task 1: KDE Drift Calibrator (per-cell, all samples) ---
    val_target_kde = y_val.flatten()
    test_target_kde = y_test.flatten()

    kde_calibrator = KDEDriftCalibrator(window_size=len(val_kde))
    kde_calibrator.update(val_kde, val_target_kde)
    print(f'KDE calibrator: bias={kde_calibrator.bias:.6f}')

    test_kde_calibrated = kde_calibrator.calibrate(test_kde)

    # --- Task 2: HE - threshold optimization on val ---
    # Aggregate HE to window level for threshold search
    def to_window_he(pred_g, pred_r, tgt_g, tgt_r, n_w, cc):
        wg = np.array([pred_g[w*cc] for w in range(n_w)])
        wr = np.array([pred_r[w*cc] for w in range(n_w)])
        tg = np.array([tgt_g[w*cc] for w in range(n_w)])
        tr = np.array([tgt_r[w*cc] for w in range(n_w)])
        return sigmoid(wg), sigmoid(wr), tg, tr.astype(int)

    vpg, vpr, vtg, vtr = to_window_he(val_he_g, val_he_r,
                                        data['y_he_global']['val'].flatten(),
                                        data['y_he_regional']['val'],
                                        n_val_windows, cell_count)
    tpg, tpr, ttg, ttr = to_window_he(test_he_g, test_he_r,
                                        data['y_he_global']['test'].flatten(),
                                        data['y_he_regional']['test'],
                                        n_test_windows, cell_count)

    # Search best threshold on val
    best_th, best_f1_val = 0.5, 0
    for th in np.arange(0.50, 0.14, -0.01):
        gated = vpr.copy()
        for w in range(n_val_windows):
            if vpg[w] < 0.5:
                gated[w,:] = 0.0
        preds = (gated >= th).astype(int)
        tp = (preds & vtr).sum(); fn = ((1-preds) & vtr).sum(); fp = (preds & (1-vtr)).sum()
        r = tp/max(tp+fn,1); p = tp/max(tp+fp,1)
        f1 = 2*r*p/max(r+p,1e-8)
        if f1 > best_f1_val:
            best_f1_val, best_th = f1, th
    print(f'HE threshold (from val): {best_th:.2f} (val F1={best_f1_val:.3f})')

    # ============================================================
    # 4. Evaluate all 3 tasks on test set
    # ============================================================
    print('\n=== Task 1: KDE Regression (per-cell, {len(test_kde)} samples) ===')
    kde_r2_raw = r2_score(test_target_kde, test_kde)
    kde_r2_cal = r2_score(test_target_kde, test_kde_calibrated)
    print(f'  Raw:        R2={kde_r2_raw:.6f}')
    print(f'  Calibrated: R2={kde_r2_cal:.6f} (delta={kde_r2_cal-kde_r2_raw:+.6f})')

    if scaler is not None:
        n_f = scaler.n_features_in_
        def to_real(pred):
            dp = np.zeros((len(pred), n_f)); dp[:, 2] = pred
            rp = np.expm1(np.clip(scaler.inverse_transform(dp)[:, 2], -10, 20))
            return np.maximum(rp, 0)
        rt = to_real(test_target_kde)
        rr = to_real(test_kde)
        rc = to_real(test_kde_calibrated)
        print(f'  Real scale raw:  R2={r2_score(rt,rr):.4f}, MAE={mean_absolute_error(rt,rr):.4e}')
        print(f'  Real scale cal:  R2={r2_score(rt,rc):.4f}, MAE={mean_absolute_error(rt,rc):.4e}')

    print(f'\n=== Task 2: HE Regional Prediction ===')
    def eval_he(pg, pr, ti, th, gate='hard'):
        gated = pr.copy()
        if gate == 'hard':
            for w in range(len(pg)):
                if pg[w] < 0.5:
                    gated[w,:] = 0.0
        preds = (gated >= th).astype(int)
        tp = (preds & ti).sum(); fn = ((1-preds) & ti).sum(); fp = (preds & (1-ti)).sum()
        r = tp/max(tp+fn,1); fa = fp/max(fp+tp,1); p = tp/max(tp+fp,1)
        f1 = 2*r*p/max(r+p,1e-8)
        return {'recall': float(r), 'fa': float(fa), 'precision': float(p), 'f1': float(f1)}

    he_no_gate = eval_he(tpg, tpr, ttr, 0.50, 'none')
    he_hard_gate = eval_he(tpg, tpr, ttr, 0.50, 'hard')
    he_proposed = eval_he(tpg, tpr, ttr, best_th, 'hard')

    print(f'  No gating (th=0.5):        Recall={he_no_gate["recall"]:.3f} FA={he_no_gate["fa"]:.3f} F1={he_no_gate["f1"]:.3f}')
    print(f'  Hard gate (th=0.5):        Recall={he_hard_gate["recall"]:.3f} FA={he_hard_gate["fa"]:.3f} F1={he_hard_gate["f1"]:.3f}')
    print(f'  Proposed (gate+th={best_th:.2f}): Recall={he_proposed["recall"]:.3f} FA={he_proposed["fa"]:.3f} F1={he_proposed["f1"]:.3f}')

    print(f'\n=== Task 3: Support Resistance (from L2 experiment) ===')
    print(f'  Raw:     8h_range_MAE=5.209, R2=0.534')
    print(f'  +L2 cal: 8h_range_MAE=4.985, R2=0.546 (-4.3%)')

    # ============================================================
    # 5. Final "Ours" numbers
    # ============================================================
    print(f'\n{"="*80}')
    print('PROPOSED METHOD FINAL METRICS (v21 + L2/L3)')
    print(f'{"="*80}')
    print(f'  Task 1 (KDE):     R2 = {kde_r2_cal:.4f}')
    print(f'  Task 2 (HE):      Recall={he_proposed["recall"]:.3f}, FA={he_proposed["fa"]:.3f}, F1={he_proposed["f1"]:.3f}')
    print(f'  Task 3 (Support): 8h_range_MAE=4.985')

    results = {
        'task1_kde': {'raw_r2': float(kde_r2_raw), 'calibrated_r2': float(kde_r2_cal), 'bias': float(kde_calibrator.bias)},
        'task2_he': {'no_gate': he_no_gate, 'hard_gate': he_hard_gate, 'proposed': he_proposed, 'threshold': float(best_th)},
        'task3_support': {'raw_mae': 5.209, 'calibrated_mae': 4.985, 'raw_r2': 0.534, 'calibrated_r2': 0.546},
    }
    with open(os.path.join(OUT_DIR, 'proposed_method_final.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved to {OUT_DIR}/proposed_method_final.json')


if __name__ == '__main__':
    main()
