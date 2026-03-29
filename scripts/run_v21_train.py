"""
v21 多任务训练脚本 - 双模式独立训练
=============================================
同一个模型架构，两种训练模式：

模式1 - 微震模式:
  输入: 网格时空数据 (SequenceDataset)
  输出: KDE回归 + 高能事件分类
  Loss: MultiTaskLossV21

模式2 - 支架模式:
  输入: 按站时序数据 (SupportStationDataset)
  输出: 支架阻力多步预测
  Loss: SupportRegressionLoss

训练策略: 先训练微震模式（冻结支架路径），再训练支架模式（冻结微震路径）

运行方式: cd standalone_v21_project/scripts && python run_v21_train.py
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
from pathlib import Path

warnings.filterwarnings('ignore', category=UserWarning, message='.*Torch was not compiled with flash attention.*')
plt.rcParams['font.family'] = 'Times New Roman'

# === 路径设置 ===
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CORE_DIR = Path(__file__).resolve().parent.parent / "core"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

sys.path.insert(0, str(CORE_DIR))

from preprocess import process_data
from generate_v21_labels import generate_v21_labels
from dataloader import SequenceDataset
from loss import MultiTaskLossV21, SupportRegressionLoss
from support_dataset_enhanced import build_support_datasets, denormalize_targets
from models.EnhancedDualPathTransformerPredictor_v21_multitask import EnhancedDualPathTransformerPredictor_v21, V21WithDist

# HMM + Ko 特征工程
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hmm_feature_engineering import build_augmented_features

from torch.utils.data import DataLoader
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             roc_auc_score, f1_score, accuracy_score,
                             recall_score, precision_score)


# 支架原始CSV路径
from core.data_paths import SUPPORT_CSV

# HMM + Ko 特征路径
HMM_POSTERIORS_CSV = RESULTS_DIR / 'hmm_analysis' / 'hmm_state_posteriors.csv'
WEIGHTING_DIR = RESULTS_DIR / 'hmm_analysis' / 'weighting'


# ──────────────────────────────────────────────
# 微震路径 train / eval
# ──────────────────────────────────────────────

def train_micro_step(model, dataloader, loss_fn, optimizer, device):
    """微震路径训练一个 epoch。"""
    model.train()
    total_loss = 0
    for i, batch in enumerate(dataloader):
        for k in batch:
            if isinstance(batch[k], torch.Tensor):
                batch[k] = batch[k].to(device)

        optimizer.zero_grad()

        target_main = batch.pop('target')
        target_he = batch.pop('target_high_energy')
        target_he_global = batch.pop('target_he_global', None)
        target_he_regional = batch.pop('target_he_regional', None)
        dist_to_face = batch.pop('dist_to_face', None)
        batch.pop('target_support_pred', None)
        batch.pop('weights', None)
        batch.pop('rock_thickness', None)
        window_id = batch.pop('window_id', None)
        event_features = batch.pop('event_features', None)
        regional_event_features = batch.pop('regional_event_features', None)
        kde_grid_patch = batch.pop('kde_grid_patch', None)
        lightweight_feat = batch.pop('lightweight_feat', None)
        # 移除 support_history 以免触发支架路径
        batch.pop('support_history', None)

        fwd_kwargs = {'micro_history': batch['micro_history']}
        if dist_to_face is not None:
            fwd_kwargs['dist_to_face'] = dist_to_face
        if event_features is not None:
            fwd_kwargs['event_features'] = event_features
        if regional_event_features is not None:
            fwd_kwargs['regional_event_features'] = regional_event_features
        if kde_grid_patch is not None:
            fwd_kwargs['kde_grid_patch'] = kde_grid_patch
            if window_id is not None:
                fwd_kwargs['window_id'] = window_id
            if lightweight_feat is not None:
                fwd_kwargs['lightweight_feat'] = lightweight_feat

        pred, _ = model(**fwd_kwargs)

        for key, val in pred.items():
            if torch.isnan(val).any() or torch.isinf(val).any():
                raise ValueError(f"Model output '{key}' contains NaN/Inf at batch {i}")

        target_dict = {
            'main': target_main,
            'high_energy': target_he,
        }
        if target_he_global is not None:
            target_dict['he_global'] = target_he_global
        if target_he_regional is not None:
            target_dict['he_regional'] = target_he_regional

        loss, loss_info = loss_fn(pred, target_dict)

        if torch.isnan(loss):
            raise ValueError(f"Loss is NaN at batch {i}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(dataloader), 1)


def eval_micro_step(model, dataloader, loss_fn, device):
    """微震路径验证，返回 (total_loss, kde_loss)。"""
    model.eval()
    total_loss = 0
    kde_loss_sum = 0
    with torch.no_grad():
        for batch in dataloader:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)

            target_main = batch.pop('target')
            target_he = batch.pop('target_high_energy')
            target_he_global = batch.pop('target_he_global', None)
            target_he_regional = batch.pop('target_he_regional', None)
            dist_to_face = batch.pop('dist_to_face', None)
            batch.pop('target_support_pred', None)
            batch.pop('weights', None)
            batch.pop('rock_thickness', None)
            window_id = batch.pop('window_id', None)
            event_features = batch.pop('event_features', None)
            regional_event_features = batch.pop('regional_event_features', None)
            kde_grid_patch = batch.pop('kde_grid_patch', None)
            lightweight_feat = batch.pop('lightweight_feat', None)
            batch.pop('support_history', None)

            fwd_kwargs = {'micro_history': batch['micro_history']}
            if dist_to_face is not None:
                fwd_kwargs['dist_to_face'] = dist_to_face
            if event_features is not None:
                fwd_kwargs['event_features'] = event_features
            if regional_event_features is not None:
                fwd_kwargs['regional_event_features'] = regional_event_features
            if kde_grid_patch is not None:
                fwd_kwargs['kde_grid_patch'] = kde_grid_patch
                if window_id is not None:
                    fwd_kwargs['window_id'] = window_id
                if lightweight_feat is not None:
                    fwd_kwargs['lightweight_feat'] = lightweight_feat

            pred, _ = model(**fwd_kwargs)

            target_dict = {
                'main': target_main,
                'high_energy': target_he,
            }
            if target_he_global is not None:
                target_dict['he_global'] = target_he_global
            if target_he_regional is not None:
                target_dict['he_regional'] = target_he_regional
            loss, loss_info = loss_fn(pred, target_dict)
            total_loss += loss.item()
            kde_loss_sum += loss_info['kde_loss']

    n = max(len(dataloader), 1)
    return total_loss / n, kde_loss_sum / n


# ──────────────────────────────────────────────
# 支架路径 train / eval
# ──────────────────────────────────────────────

def train_support_step(model, dataloader, loss_fn, optimizer, device):
    """支架路径训练一个 epoch。"""
    model.train()
    total_loss = 0
    for i, batch in enumerate(dataloader):
        for k in batch:
            if isinstance(batch[k], torch.Tensor):
                batch[k] = batch[k].to(device)

        optimizer.zero_grad()

        target = batch['target_support']
        pred, _ = model(support_features=batch['support_features'],
                        station_id=batch['station_id'])

        support_pred = pred['support_pred']

        if torch.isnan(support_pred).any() or torch.isinf(support_pred).any():
            raise ValueError(f"Support output contains NaN/Inf at batch {i}")

        loss, _ = loss_fn(support_pred, target)

        if torch.isnan(loss):
            raise ValueError(f"Support loss is NaN at batch {i}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(dataloader), 1)


def eval_support_step(model, dataloader, loss_fn, device):
    """支架路径验证。"""
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for batch in dataloader:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)

            target = batch['target_support']
            pred, _ = model(support_features=batch['support_features'],
                            station_id=batch['station_id'])
            loss, _ = loss_fn(pred['support_pred'], target)
            total_loss += loss.item()

    return total_loss / max(len(dataloader), 1)


# ──────────────────────────────────────────────
# 评估
# ──────────────────────────────────────────────

def evaluate_v21(model, micro_test_loader, support_test_loader, support_loss_fn,
                 scaler, device, results_dir, pred_steps=36, support_meta=None):
    """Evaluate both paths. Support predictions aggregated from 2h to daily."""
    model.eval()
    lines = []

    # ─── 微震路径评估 ───
    all_pred_main, all_target_main = [], []
    all_pred_he, all_target_he = [], []
    all_pred_he_global, all_target_he_global = [], []
    all_pred_he_regional, all_target_he_regional = [], []
    all_window_ids = []

    with torch.no_grad():
        for batch in micro_test_loader:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)

            target_main = batch.pop('target')
            target_he = batch.pop('target_high_energy')
            target_he_global = batch.pop('target_he_global', None)
            target_he_regional = batch.pop('target_he_regional', None)
            dist_to_face = batch.pop('dist_to_face', None)
            window_id = batch.pop('window_id', None)
            event_features = batch.pop('event_features', None)
            regional_event_features = batch.pop('regional_event_features', None)
            kde_grid_patch = batch.pop('kde_grid_patch', None)
            lightweight_feat = batch.pop('lightweight_feat', None)
            batch.pop('target_support_pred', None)
            batch.pop('weights', None)
            batch.pop('rock_thickness', None)
            batch.pop('support_history', None)

            fwd_kwargs = {'micro_history': batch['micro_history']}
            if dist_to_face is not None:
                fwd_kwargs['dist_to_face'] = dist_to_face
            if event_features is not None:
                fwd_kwargs['event_features'] = event_features
            if regional_event_features is not None:
                fwd_kwargs['regional_event_features'] = regional_event_features
            if kde_grid_patch is not None:
                fwd_kwargs['kde_grid_patch'] = kde_grid_patch
                if window_id is not None:
                    fwd_kwargs['window_id'] = window_id
                if lightweight_feat is not None:
                    fwd_kwargs['lightweight_feat'] = lightweight_feat

            pred, _ = model(**fwd_kwargs)

            all_pred_main.append(pred['main'].cpu().numpy())
            all_target_main.append(target_main.cpu().numpy())
            all_pred_he.append(pred['high_energy'].cpu().numpy())
            all_target_he.append(target_he.cpu().numpy())

            if 'he_global' in pred and target_he_global is not None:
                all_pred_he_global.append(pred['he_global'].cpu().numpy())
                all_target_he_global.append(target_he_global.cpu().numpy())
            if 'he_regional' in pred and target_he_regional is not None:
                all_pred_he_regional.append(pred['he_regional'].cpu().numpy())
                all_target_he_regional.append(target_he_regional.cpu().numpy())
            if window_id is not None:
                all_window_ids.append(window_id.cpu().numpy())

    pred_main = np.concatenate(all_pred_main).flatten()
    target_main = np.concatenate(all_target_main).flatten()
    pred_he_logits = np.concatenate(all_pred_he).flatten()
    target_he = np.concatenate(all_target_he).flatten()

    # KDE 回归指标
    mse_scaled = mean_squared_error(target_main, pred_main)
    r2_scaled = r2_score(target_main, pred_main)

    lines.append("=== Task 1: KDE Regression ===")
    lines.append(f"MSE (scaled): {mse_scaled:.6f}")
    lines.append(f"R2 (scaled):  {r2_scaled:.4f}")

    r2_final = r2_scaled

    if scaler is not None:
        n_features = scaler.n_features_in_
        micro_idx = 2

        dummy_pred = np.zeros((len(pred_main), n_features))
        dummy_pred[:, micro_idx] = pred_main
        log_preds = scaler.inverse_transform(dummy_pred)[:, micro_idx]

        dummy_tgt = np.zeros((len(target_main), n_features))
        dummy_tgt[:, micro_idx] = target_main
        log_targets = scaler.inverse_transform(dummy_tgt)[:, micro_idx]

        real_preds = np.expm1(np.clip(log_preds, -10, 20))
        real_targets = np.expm1(np.clip(log_targets, -10, 20))
        real_preds = np.maximum(real_preds, 0)
        real_targets = np.maximum(real_targets, 0)

        mse_real = mean_squared_error(real_targets, real_preds)
        rmse_real = np.sqrt(mse_real)
        mae_real = mean_absolute_error(real_targets, real_preds)
        r2_real = r2_score(real_targets, real_preds)

        lines.extend([
            f"MSE (real):  {mse_real:.4e}",
            f"RMSE (real): {rmse_real:.4e}",
            f"MAE (real):  {mae_real:.4e}",
            f"R2 (real):   {r2_real:.4f}",
        ])
        r2_final = r2_real

    # ─── 高能事件评估 (per-window) ───
    # 聚合到窗口级别
    def _aggregate_to_windows(all_preds, all_targets, all_wids):
        """将 per-cell 预测聚合到 per-window（取每个窗口的第一个 cell，因为同窗口预测相同）"""
        preds_flat = np.concatenate(all_preds)
        targets_flat = np.concatenate(all_targets)
        wids_flat = np.concatenate(all_wids).flatten()
        unique_w = np.unique(wids_flat)
        pw_preds, pw_targets, pw_wids = [], [], []
        for wid in unique_w:
            mask = (wids_flat == wid)
            pw_preds.append(preds_flat[mask][0])
            pw_targets.append(targets_flat[mask][0])
            pw_wids.append(wid)
        return np.array(pw_preds), np.array(pw_targets), np.array(pw_wids)

    # === Task 2: 高能事件 per-cell 分类（保留，供参考）===
    lines.append("")
    lines.append("=== Task 2: High Energy Event (per-cell, 参考) ===")
    probs = 1.0 / (1.0 + np.exp(-np.clip(pred_he_logits, -50, 50)))
    preds_binary = (probs >= 0.5).astype(int)
    targets_int = target_he.astype(int)
    pos_count = int(targets_int.sum())
    neg_count = len(targets_int) - pos_count
    lines.append(f"Cells: {len(targets_int)} (pos={pos_count}, neg={neg_count})")
    lines.append(f"Accuracy: {accuracy_score(targets_int, preds_binary):.4f}")
    lines.append(f"F1:       {f1_score(targets_int, preds_binary, zero_division=0):.4f}")
    if pos_count > 0 and neg_count > 0:
        lines.append(f"AUC:      {roc_auc_score(targets_int, probs):.4f}")

    # === Task 2a: 全局高能事件 (per-window) ===
    if all_pred_he_global and all_window_ids:
        lines.append("")
        lines.append("=== Task 2a: 全局高能事件预测 (per-window) ===")

        pw_pred_g, pw_target_g, pw_wids_g = _aggregate_to_windows(
            all_pred_he_global, all_target_he_global, all_window_ids)

        # pw_pred_g: [n_windows] logits 或 [n_windows, 1]
        pw_pred_g = pw_pred_g.flatten()
        pw_target_g = pw_target_g.flatten()
        probs_g = 1.0 / (1.0 + np.exp(-np.clip(pw_pred_g, -50, 50)))
        preds_g_bin = (probs_g >= 0.5).astype(int)
        targets_g_int = pw_target_g.astype(int)

        g_pos = int(targets_g_int.sum())
        g_neg = len(targets_g_int) - g_pos
        lines.append(f"Windows: {len(targets_g_int)} (pos={g_pos}, neg={g_neg})")

        # 核心指标
        recall_g = recall_score(targets_g_int, preds_g_bin, zero_division=0)
        precision_g = precision_score(targets_g_int, preds_g_bin, zero_division=0)
        f1_g = f1_score(targets_g_int, preds_g_bin, zero_division=0)
        acc_g = accuracy_score(targets_g_int, preds_g_bin)
        lines.append(f"Recall:    {recall_g:.4f}  (漏报率={1-recall_g:.4f})")
        lines.append(f"Precision: {precision_g:.4f}  (虚警率={1-precision_g:.4f})")
        lines.append(f"F1:        {f1_g:.4f}")
        lines.append(f"Accuracy:  {acc_g:.4f}")
        if g_pos > 0 and g_neg > 0:
            auc_g = roc_auc_score(targets_g_int, probs_g)
            lines.append(f"AUC:       {auc_g:.4f}")

        # 逐日明细表
        lines.append("")
        lines.append("--- 逐日预测明细 ---")
        lines.append(f"{'Window':>8s} | {'真实':>4s} | {'预测':>4s} | {'概率':>6s} | {'结果':>4s}")
        lines.append("-" * 42)
        for i in range(len(pw_wids_g)):
            wid = int(pw_wids_g[i])
            true_label = int(targets_g_int[i])
            pred_label = int(preds_g_bin[i])
            prob = float(probs_g[i])
            if true_label == 1 and pred_label == 1:
                result_str = "TP"
            elif true_label == 0 and pred_label == 0:
                result_str = "TN"
            elif true_label == 1 and pred_label == 0:
                result_str = "FN漏报"
            else:
                result_str = "FP虚警"
            lines.append(f"  W{wid:5d} | {true_label:>4d} | {pred_label:>4d} | {prob:>6.3f} | {result_str}")

    # === Task 2b: 区域高能事件 (per-window) ===
    if all_pred_he_regional and all_window_ids:
        lines.append("")
        lines.append("=== Task 2b: 区域高能事件预测 (per-window) ===")

        pw_pred_r, pw_target_r, pw_wids_r = _aggregate_to_windows(
            all_pred_he_regional, all_target_he_regional, all_window_ids)

        # pw_pred_r: [n_windows, n_regions], pw_target_r: [n_windows, n_regions]
        n_windows_r = pw_pred_r.shape[0]
        n_regions = pw_pred_r.shape[1]
        probs_r = 1.0 / (1.0 + np.exp(-np.clip(pw_pred_r, -50, 50)))
        regional_threshold = 0.5
        preds_r_bin = (probs_r >= regional_threshold).astype(int)
        targets_r_int = pw_target_r.astype(int)

        lines.append(f"Windows: {n_windows_r}, Regions: {n_regions}")

        # 区域命中率 & 虚警率（只看有事件的窗口）
        # 命中率: 真实有事件的区域中，预测对了多少
        # 虚警率: 预测有事件但实际没有的区域占比
        total_true_pos_regions = 0
        total_hit_regions = 0
        total_false_alarm_regions = 0
        total_pred_pos_regions = 0

        for w in range(n_windows_r):
            true_pos_mask = targets_r_int[w] == 1
            pred_pos_mask = preds_r_bin[w] == 1
            n_true_pos = true_pos_mask.sum()
            n_pred_pos = pred_pos_mask.sum()
            n_hit = (true_pos_mask & pred_pos_mask).sum()
            n_false_alarm = (pred_pos_mask & ~true_pos_mask).sum()

            total_true_pos_regions += n_true_pos
            total_hit_regions += n_hit
            total_false_alarm_regions += n_false_alarm
            total_pred_pos_regions += n_pred_pos

        region_recall = total_hit_regions / max(total_true_pos_regions, 1)
        region_false_alarm_rate = total_false_alarm_regions / max(total_pred_pos_regions, 1)
        lines.append(f"区域命中率 (Recall): {region_recall:.4f}  ({total_hit_regions}/{total_true_pos_regions})")
        lines.append(f"区域虚警率:          {region_false_alarm_rate:.4f}  ({total_false_alarm_regions}/{total_pred_pos_regions})")

        # 按 X-zone 统计 (n_regions = n_bands_y * n_regions_x, region_idx = y_band * n_regions_x + x_zone)
        n_regions_x = 5
        n_bands_y = n_regions // n_regions_x if n_regions >= 5 else 1

        lines.append("")
        lines.append("--- 按 X-zone (走向) 统计 ---")
        for xi in range(n_regions_x):
            # 该 X-zone 对应的 region 列: xi, xi+n_regions_x, xi+2*n_regions_x, ...
            x_cols = list(range(xi, n_regions, n_regions_x))
            x_true = targets_r_int[:, x_cols].max(axis=1)  # 该 X-zone 任一 Y-band 有事件
            x_pred_probs = probs_r[:, x_cols].max(axis=1)  # max across Y-bands
            x_pred = (x_pred_probs >= regional_threshold).astype(int)
            x_tp = int(((x_true == 1) & (x_pred == 1)).sum())
            x_fn = int(((x_true == 1) & (x_pred == 0)).sum())
            x_fp = int(((x_true == 0) & (x_pred == 1)).sum())
            x_tn = int(((x_true == 0) & (x_pred == 0)).sum())
            x_recall = x_tp / max(x_tp + x_fn, 1)
            x_precision = x_tp / max(x_tp + x_fp, 1)
            lines.append(f"  X-zone {xi+1}: TP={x_tp} FN={x_fn} FP={x_fp} TN={x_tn}  "
                         f"Recall={x_recall:.2f} Precision={x_precision:.2f}")

        lines.append("")
        lines.append("--- 按 Y-band (相对工作面距离) 统计 ---")
        band_names = ['<-300m', '-300~-100m', '-100~0m', '0~100m', '100~300m', '>300m']
        for yi in range(n_bands_y):
            y_cols = list(range(yi * n_regions_x, (yi + 1) * n_regions_x))
            y_true = targets_r_int[:, y_cols].max(axis=1)
            y_pred_probs = probs_r[:, y_cols].max(axis=1)
            y_pred = (y_pred_probs >= regional_threshold).astype(int)
            y_tp = int(((y_true == 1) & (y_pred == 1)).sum())
            y_fn = int(((y_true == 1) & (y_pred == 0)).sum())
            y_fp = int(((y_true == 0) & (y_pred == 1)).sum())
            y_tn = int(((y_true == 0) & (y_pred == 0)).sum())
            y_recall = y_tp / max(y_tp + y_fn, 1)
            bname = band_names[yi] if yi < len(band_names) else f"band{yi}"
            lines.append(f"  {bname:>12s}: TP={y_tp} FN={y_fn} FP={y_fp} TN={y_tn}  Recall={y_recall:.2f}")

        # Per-region AUC (能算的区域)
        region_aucs = []
        for ri in range(n_regions):
            t_ri = targets_r_int[:, ri]
            if t_ri.sum() > 0 and (len(t_ri) - t_ri.sum()) > 0:
                region_aucs.append(roc_auc_score(t_ri, probs_r[:, ri]))
        if region_aucs:
            lines.append("")
            lines.append(f"Per-region AUC (可评估 {len(region_aucs)}/{n_regions} 区域):")
            lines.append(f"  Mean={np.mean(region_aucs):.4f}, Min={np.min(region_aucs):.4f}, Max={np.max(region_aucs):.4f}")

    # ─── 支架路径评估 (2h → 日均值聚合) ───
    lines.append("")
    lines.append("=== Task 3: Support Resistance Regression (2h freq) ===")

    all_pred_sp, all_target_sp = [], []
    with torch.no_grad():
        for batch in support_test_loader:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)

            pred, _ = model(support_features=batch['support_features'],
                            station_id=batch['station_id'])
            all_pred_sp.append(pred['support_pred'].cpu().numpy())
            all_target_sp.append(batch['target_support'].cpu().numpy())

    pred_sp = np.concatenate(all_pred_sp)    # [N, pred_steps]
    target_sp = np.concatenate(all_target_sp)

    # 反归一化
    if support_meta is not None:
        t_mean = support_meta['target_mean']
        t_std = support_meta['target_std']
        pred_sp_real = pred_sp * t_std + t_mean
        target_sp_real = target_sp * t_std + t_mean
        lines.append(f"(denormalized: mean={t_mean:.2f} MPa, std={t_std:.2f} MPa)")
    else:
        pred_sp_real = pred_sp
        target_sp_real = target_sp

    # 2h粒度指标
    lines.append(f"\n--- 2h-level metrics (pred_steps={pred_steps}) ---")

    # 过滤方差为0的样本（"死点"：阻力恒定不变的时段）
    target_var = target_sp_real.var(axis=1)
    valid_mask = target_var > 1e-6
    n_total = len(target_sp_real)
    n_valid = valid_mask.sum()
    n_dead = n_total - n_valid
    lines.append(f"  Samples: total={n_total}, valid={n_valid}, dead_points={n_dead} ({n_dead/n_total*100:.1f}%)")

    pred_sp_valid = pred_sp_real[valid_mask]
    target_sp_valid = target_sp_real[valid_mask]

    sp_r2_2h = r2_score(target_sp_valid.flatten(), pred_sp_valid.flatten())
    sp_rmse_2h = np.sqrt(mean_squared_error(target_sp_valid.flatten(), pred_sp_valid.flatten()))
    sp_mae_2h = mean_absolute_error(target_sp_valid.flatten(), pred_sp_valid.flatten())
    # MAPE: 过滤 target < 10 MPa（与ablation脚本一致）
    target_flat = target_sp_valid.flatten()
    pred_flat = pred_sp_valid.flatten()
    mape_mask = target_flat >= 10
    if mape_mask.sum() > 0:
        sp_mape_2h = np.mean(np.abs((target_flat[mape_mask] - pred_flat[mape_mask]) / target_flat[mape_mask])) * 100
    else:
        sp_mape_2h = float('nan')
    lines.append(f"  Overall 2h: RMSE={sp_rmse_2h:.4f}, MAE={sp_mae_2h:.4f}, MAPE={sp_mape_2h:.2f}%, R2={sp_r2_2h:.4f}")

    # 也报告含死点的指标（供参考）
    sp_r2_2h_all = r2_score(target_sp_real.flatten(), pred_sp_real.flatten())
    lines.append(f"  Overall 2h (incl. dead): R2={sp_r2_2h_all:.4f}")

    # 按班次聚合: 8h(4步) / 12h(6步) / 24h(12步)
    shift_configs = [
        ('8h (1班次)', 4),
        ('12h (1.5班次)', 6),
        ('24h (3班次)', min(12, pred_steps)),
    ]
    lines.append(f"\n--- Shift-aggregated metrics (valid samples only) ---")
    for shift_name, n_steps in shift_configs:
        if n_steps > pred_steps:
            continue
        pred_shift = pred_sp_valid[:, :n_steps].mean(axis=1)
        target_shift = target_sp_valid[:, :n_steps].mean(axis=1)
        shift_rmse = np.sqrt(mean_squared_error(target_shift, pred_shift))
        shift_mae = mean_absolute_error(target_shift, pred_shift)
        shift_r2 = r2_score(target_shift, pred_shift)
        # MAPE
        mape_m = target_shift >= 10
        if mape_m.sum() > 0:
            shift_mape = np.mean(np.abs((target_shift[mape_m] - pred_shift[mape_m]) / target_shift[mape_m])) * 100
        else:
            shift_mape = float('nan')
        lines.append(f"  {shift_name}: RMSE={shift_rmse:.4f}, MAE={shift_mae:.4f}, MAPE={shift_mape:.2f}%, R2={shift_r2:.4f}")

    # 区间逐点(range)指标: pred[:,:N].flatten() vs tgt[:,:N].flatten()
    range_configs = {'8h': 4, '12h': 6, '24h': 12}
    lines.append(f"\n--- Range (point-wise) metrics (valid samples only) ---")
    for rname, n_steps in range_configs.items():
        if n_steps > pred_steps:
            continue
        p_flat = pred_sp_valid[:, :n_steps].flatten()
        t_flat = target_sp_valid[:, :n_steps].flatten()
        r_mae = mean_absolute_error(t_flat, p_flat)
        r_rmse = np.sqrt(mean_squared_error(t_flat, p_flat))
        r_r2 = r2_score(t_flat, p_flat)
        mape_m = t_flat >= 10
        r_mape = np.mean(np.abs((t_flat[mape_m] - p_flat[mape_m]) / t_flat[mape_m])) * 100 if mape_m.sum() > 0 else float('nan')
        lines.append(f"  {rname}_range: MAE={r_mae:.4f}, RMSE={r_rmse:.4f}, MAPE={r_mape:.2f}%, R2={r_r2:.4f}")

    # 单步(point)指标: pred[:,N-1] vs tgt[:,N-1]
    lines.append(f"\n--- Single-step (point) metrics (valid samples only) ---")
    for rname, n_steps in range_configs.items():
        if n_steps > pred_steps:
            continue
        idx = n_steps - 1
        p_pt = pred_sp_valid[:, idx]
        t_pt = target_sp_valid[:, idx]
        pt_mae = mean_absolute_error(t_pt, p_pt)
        pt_r2 = r2_score(t_pt, p_pt)
        mape_m = t_pt >= 10
        pt_mape = np.mean(np.abs((t_pt[mape_m] - p_pt[mape_m]) / t_pt[mape_m])) * 100 if mape_m.sum() > 0 else float('nan')
        lines.append(f"  {rname}_point: MAE={pt_mae:.4f}, MAPE={pt_mape:.2f}%, R2={pt_r2:.4f}")

    for line in lines:
        print(line)

    with open(os.path.join(results_dir, "evaluation_metrics_v21.txt"), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    return r2_final


def plot_training_history(history, results_dir):
    """绘制三阶段训练历史"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # 微震模式 - Total Loss
    axes[0, 0].plot(history['micro_train_loss'], label='Train', color='tab:blue')
    axes[0, 0].plot(history['micro_val_loss'], label='Val', color='tab:orange')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Phase 1: Micro Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 微震模式 - KDE Loss
    axes[0, 1].plot(history['val_kde_loss'], label='Val KDE Loss', color='tab:green')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('KDE Loss')
    axes[0, 1].set_title('Phase 1: KDE Task')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 支架模式 - Loss
    axes[1, 0].plot(history['support_train_loss'], label='Train', color='tab:purple')
    axes[1, 0].plot(history['support_val_loss'], label='Val', color='tab:red')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].set_title('Phase 2: Support Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 联合微调 - Loss
    if history.get('joint_train_loss'):
        axes[0, 2].plot(history['joint_train_loss'], label='Train', color='tab:brown')
        axes[0, 2].plot(history['joint_val_loss'], label='Val', color='tab:pink')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Loss')
        axes[0, 2].set_title('Phase 3: Joint Fine-tune')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
    else:
        axes[0, 2].set_visible(False)

    # 对比图：三个阶段的验证loss
    axes[1, 1].plot(history['micro_val_loss'], label='Micro Val', color='tab:blue', alpha=0.7)
    axes[1, 1].plot(history['support_val_loss'], label='Support Val', color='tab:red', alpha=0.7)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].set_title('Phase 1 & 2 Comparison')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].set_visible(False)

    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'training_history_v21_dual_mode.png'), dpi=150)
    plt.close(fig)
    print(f"Training history plot saved.")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    run_dir = str(RESULTS_DIR)

    # 1. Load config
    config_path = CORE_DIR / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    config['model_type'] = 'v21_multitask'
    config['val_ratio'] = 0.20
    config['test_ratio'] = 0.30
    if config.get('use_time_aware', False):
        config['num_timesteps_output'] = 1

    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    with open(os.path.join(run_dir, 'config_used.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

    # 2. Preprocessing -> data.joblib
    print("\n=== Step 1: Preprocessing ===")
    data_joblib_path = os.path.join(run_dir, 'data.joblib')
    if os.path.exists(data_joblib_path):
        print(f"data.joblib already exists, skipping preprocessing.")
    else:
        process_data(config, run_dir)
        if not os.path.exists(data_joblib_path):
            raise FileNotFoundError("process_data did not produce data.joblib")
        print("Preprocessing complete.")

    # 3. Generate v21 labels -> data_v21.joblib (只含 y_high_energy)
    print("\n=== Step 2: v21 Label Generation ===")
    v21_joblib_path = os.path.join(run_dir, 'data_v21.joblib')
    if os.path.exists(v21_joblib_path):
        print(f"data_v21.joblib already exists, skipping label generation.")
    else:
        generate_v21_labels(config_path=str(config_path), data_dir=run_dir)
        print("v21 labels generated.")

    # 4. Build micro dataloaders (from data_v21.joblib)
    print("\n=== Step 3a: Creating Micro Dataloaders ===")
    data = joblib.load(v21_joblib_path)

    (X_train, y_train) = data['train']
    (X_val, y_val) = data['val']
    (X_test, y_test) = data['test']

    weights_train = data.get('weights_train', np.ones((X_train.shape[0], 3), dtype=np.float32))
    weights_val = data.get('weights_val', np.ones((X_val.shape[0], 3), dtype=np.float32))
    weights_test = data.get('weights_test', np.ones((X_test.shape[0], 3), dtype=np.float32))

    meta = data.get('meta', {})
    num_features = meta.get('num_features', X_train.shape[-1] if X_train.ndim > 2 else 3)
    pred_days = meta.get('pred_days', 3)

    y_he = data['y_high_energy']
    v21_meta = data.get('v21_meta', {})

    # 多分辨率 HE 标签（可选）
    y_he_global = data.get('y_he_global')
    y_he_regional = data.get('y_he_regional')
    use_multiresolution = y_he_global is not None and y_he_regional is not None
    if use_multiresolution:
        print(f"  Multi-resolution HE labels loaded: global + {y_he_regional['train'].shape[1]} regions")

    # 距离特征（可选）
    dist_data = data.get('dist_to_face')
    use_dist = dist_data is not None
    if use_dist:
        print(f"  Distance-to-face features loaded: train={dist_data['train'].shape}")

    # 窗口ID（用于per-window评估）
    window_ids_data = data.get('window_ids')
    use_window_ids = window_ids_data is not None
    if use_window_ids:
        print(f"  Window IDs loaded: train={window_ids_data['train'].shape}")

    # 事件级特征（SeisGen-inspired）
    event_features_data = data.get('event_features')
    use_event_features = event_features_data is not None
    n_event_features = event_features_data['train'].shape[1] if use_event_features else 0
    if use_event_features:
        print(f"  Event features loaded: {n_event_features} dims, train={event_features_data['train'].shape}")

    # 区域事件特征 (per-region spatial features)
    regional_event_features_data = data.get('regional_event_features')
    use_regional_event_features = regional_event_features_data is not None
    if use_regional_event_features:
        print(f"  Regional event features loaded: train={regional_event_features_data['train'].shape}")

    # === CNN HE: 预计算KDE网格patch (per-window, 工作面裁剪) ===
    use_cnn_he = True  # 启用CNN视频帧式HE头
    kde_patches_data = {'train': None, 'val': None, 'test': None}
    kde_window_maps = {'train': None, 'val': None, 'test': None}
    if use_cnn_he and use_window_ids:
        import yaml as _yaml
        with open(str(Path(__file__).parent.parent / 'core' / 'config.yaml'), 'r', encoding='utf-8') as _f:
            _cfg = _yaml.safe_load(_f)
        _base_y = _cfg['spatial_params']['base_y']
        _common_days = data['common_days']
        _grid_y = meta['grid_y']
        _cell_y_col = _grid_y[:, 0]  # [H]
        H_grid, W_grid = meta['grid_shape']
        _cell_count = H_grid * W_grid
        _history_days = meta['history_days']

        # 工作面推进
        _prog_file = _cfg['data_paths'].get('progress_file')
        _face_y = np.zeros(len(_common_days))
        if _prog_file and Path(_prog_file).exists():
            import pandas as _pd
            _prog = _pd.read_csv(_prog_file, encoding='utf-8')
            _prog.columns = ['date', 'daily_advance', 'cumulative_advance', 'roll7_advance']
            _prog['date'] = _pd.to_datetime(_prog['date']).dt.date
            _prog = _prog.set_index('date')
            for _i, _day in enumerate(_common_days):
                if _day in _prog.index:
                    _face_y[_i] = _base_y + _prog.loc[_day, 'cumulative_advance']
                elif _i > 0:
                    _face_y[_i] = _face_y[_i - 1]

        CROP_ROWS = 30
        CROP_BEHIND = 10
        CROP_AHEAD = 20

        def _build_kde_patches(X_split, wids_split, window_offset):
            """为一个split构建per-window KDE网格patch (使用local索引)"""
            unique_wids = np.unique(wids_split)
            n_w = len(unique_wids)
            patches = np.zeros((n_w, _history_days, CROP_ROWS, W_grid), dtype=np.float32)
            wid_to_idx = {}
            for pi, wid in enumerate(unique_wids):
                wid_to_idx[int(wid)] = pi
                local_start = pi * _cell_count
                day_idx = min(int(wid) + _history_days - 1, len(_face_y) - 1)
                fy = _face_y[day_idx]
                face_row = int(np.argmin(np.abs(_cell_y_col - fy)))
                row_start = max(0, face_row - CROP_BEHIND)
                row_end = min(H_grid, face_row + CROP_AHEAD)
                actual = min(row_end - row_start, CROP_ROWS)
                for t in range(_history_days):
                    kde_flat = X_split[local_start:local_start + _cell_count, t, 2]
                    if len(kde_flat) == _cell_count:
                        kde_2d = kde_flat.reshape(H_grid, W_grid)
                        patches[pi, t, :actual] = kde_2d[row_start:row_start + actual]
            return patches, wid_to_idx

        print("\n  Building KDE grid patches for CNN HE head...")
        kde_patches_data['train'], kde_window_maps['train'] = _build_kde_patches(
            X_train, window_ids_data['train'], 0)
        kde_patches_data['val'], kde_window_maps['val'] = _build_kde_patches(
            X_val, window_ids_data['val'], 0)
        kde_patches_data['test'], kde_window_maps['test'] = _build_kde_patches(
            X_test, window_ids_data['test'], 0)
        print(f"  KDE patches: train={kde_patches_data['train'].shape}, "
              f"val={kde_patches_data['val'].shape}, test={kde_patches_data['test'].shape}")

    # === 轻量级多模态特征: 提取变化率特征 ===
    lightweight_feat_data = {'train': None, 'val': None, 'test': None}
    lightweight_window_maps = {'train': None, 'val': None, 'test': None}
    if use_cnn_he and use_window_ids:
        print("\n  Building lightweight multimodal features (change rates)...")

        def _extract_lightweight_features(common_days, support_csv_path, prog_file):
            """提取轻量级多模态特征（仅变化率）"""
            import pandas as _pd

            # 加载支架数据
            support_df = _pd.read_csv(support_csv_path, encoding='utf-8')
            support_df.columns = ['station', 'time', 'advance', 'pressure']
            support_df['time'] = _pd.to_datetime(support_df['time'])
            support_df['date'] = support_df['time'].dt.date

            # 加载推进数据
            prog_df = _pd.read_csv(prog_file, encoding='utf-8')
            prog_df.columns = ['date', 'daily_advance', 'cumulative_advance', 'roll7_advance']
            prog_df['date'] = _pd.to_datetime(prog_df['date']).dt.date
            prog_df = prog_df.set_index('date')

            features = []
            prev_pressure = None
            prev_advance = None

            for day in common_days:
                # 支架阻力
                day_data = support_df[support_df['date'] == day]
                curr_pressure = day_data['pressure'].mean() if len(day_data) > 0 else None

                # 推进速度
                curr_advance = prog_df.loc[day, 'daily_advance'] if day in prog_df.index else None

                # 计算变化率
                pressure_rate = 0.0
                advance_rate = 0.0

                if prev_pressure is not None and curr_pressure is not None and prev_pressure > 0:
                    pressure_rate = (curr_pressure - prev_pressure) / prev_pressure

                if prev_advance is not None and curr_advance is not None and prev_advance > 0:
                    advance_rate = (curr_advance - prev_advance) / prev_advance

                features.append([pressure_rate, advance_rate])

                # 更新
                if curr_pressure is not None:
                    prev_pressure = curr_pressure
                if curr_advance is not None:
                    prev_advance = curr_advance

            return np.array(features, dtype=np.float32)  # [N_days, 2]

        # 提取所有天的特征
        all_lightweight_feat = _extract_lightweight_features(_common_days, SUPPORT_CSV, _prog_file)
        print(f"  Lightweight features: {all_lightweight_feat.shape}")

        # 为每个split构建per-window特征
        def _build_window_lightweight_feat(wids_split, window_offset):
            """为一个split构建per-window轻量级特征"""
            unique_wids = np.unique(wids_split)
            n_w = len(unique_wids)
            window_feat = np.zeros((n_w, _history_days, 2), dtype=np.float32)
            wid_to_idx = {}
            for pi, wid in enumerate(unique_wids):
                wid_to_idx[int(wid)] = pi
                start_day = int(wid)
                end_day = start_day + _history_days
                window_feat[pi] = all_lightweight_feat[start_day:end_day]
            return window_feat, wid_to_idx

        lightweight_feat_data['train'], lightweight_window_maps['train'] = _build_window_lightweight_feat(
            window_ids_data['train'], 0)
        lightweight_feat_data['val'], lightweight_window_maps['val'] = _build_window_lightweight_feat(
            window_ids_data['val'], 0)
        lightweight_feat_data['test'], lightweight_window_maps['test'] = _build_window_lightweight_feat(
            window_ids_data['test'], 0)
        print(f"  Lightweight window features: train={lightweight_feat_data['train'].shape}, "
              f"val={lightweight_feat_data['val'].shape}, test={lightweight_feat_data['test'].shape}")

    batch_size = config.get('batch_size', 256)

    # 微震 DataLoader
    micro_train_ds = SequenceDataset(X_train, y_train, weights_train, num_features=num_features,
                                      y_high_energy=y_he['train'],
                                      y_he_global=y_he_global['train'] if use_multiresolution else None,
                                      y_he_regional=y_he_regional['train'] if use_multiresolution else None,
                                      dist_to_face=dist_data['train'] if use_dist else None,
                                      window_ids=window_ids_data['train'] if use_window_ids else None,
                                      event_features=event_features_data['train'] if use_event_features else None,
                                      regional_event_features=regional_event_features_data['train'] if use_regional_event_features else None,
                                      kde_grid_patches=kde_patches_data['train'] if use_cnn_he else None,
                                      kde_patch_window_map=kde_window_maps['train'] if use_cnn_he else None,
                                      lightweight_feat=lightweight_feat_data['train'] if use_cnn_he else None,
                                      lightweight_window_map=lightweight_window_maps['train'] if use_cnn_he else None)
    micro_val_ds = SequenceDataset(X_val, y_val, weights_val, num_features=num_features,
                                    y_high_energy=y_he['val'],
                                    y_he_global=y_he_global['val'] if use_multiresolution else None,
                                    y_he_regional=y_he_regional['val'] if use_multiresolution else None,
                                    dist_to_face=dist_data['val'] if use_dist else None,
                                    window_ids=window_ids_data['val'] if use_window_ids else None,
                                    event_features=event_features_data['val'] if use_event_features else None,
                                    regional_event_features=regional_event_features_data['val'] if use_regional_event_features else None,
                                    kde_grid_patches=kde_patches_data['val'] if use_cnn_he else None,
                                    kde_patch_window_map=kde_window_maps['val'] if use_cnn_he else None,
                                    lightweight_feat=lightweight_feat_data['val'] if use_cnn_he else None,
                                    lightweight_window_map=lightweight_window_maps['val'] if use_cnn_he else None)
    micro_test_ds = SequenceDataset(X_test, y_test, weights_test, num_features=num_features,
                                     y_high_energy=y_he['test'],
                                     y_he_global=y_he_global['test'] if use_multiresolution else None,
                                     y_he_regional=y_he_regional['test'] if use_multiresolution else None,
                                     dist_to_face=dist_data['test'] if use_dist else None,
                                     window_ids=window_ids_data['test'] if use_window_ids else None,
                                     event_features=event_features_data['test'] if use_event_features else None,
                                     regional_event_features=regional_event_features_data['test'] if use_regional_event_features else None,
                                     kde_grid_patches=kde_patches_data['test'] if use_cnn_he else None,
                                     kde_patch_window_map=kde_window_maps['test'] if use_cnn_he else None,
                                     lightweight_feat=lightweight_feat_data['test'] if use_cnn_he else None,
                                     lightweight_window_map=lightweight_window_maps['test'] if use_cnn_he else None)

    micro_train_loader = DataLoader(micro_train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    micro_val_loader = DataLoader(micro_val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    micro_test_loader = DataLoader(micro_test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print(f"Micro: Train={len(micro_train_ds)}, Val={len(micro_val_ds)}, Test={len(micro_test_ds)}")

    # 5. Build support dataloaders (from raw CSV, 2h频率)
    print("\n=== Step 3b: Creating Support Dataloaders (2h freq) ===")
    history_steps = 72   # 6天 × 12步/天
    pred_steps = 12      # 24h × 1步/2h = 12步

    # 构建 HMM + Ko 增强特征 (all_pre: +11维)
    extra_features = None
    start_date = config.get('time_splits', {}).get('stage1_start', '2024-09-26')
    end_date = config.get('cutoff_datetime', '2025-06-19')[:10]

    if HMM_POSTERIORS_CSV.exists() and WEIGHTING_DIR.exists():
        print("  构建 HMM + Markov + Ko 增强特征 (all_pre, +11维)...")
        # 先构建一次 baseline 获取 stations 映射
        _, _, _, meta_tmp = build_support_datasets(
            csv_path=SUPPORT_CSV, history_steps=history_steps, pred_steps=pred_steps,
            start_date=start_date, end_date=end_date,
            val_ratio=0.15, test_ratio=0.15, resample_freq='2h',
        )
        extra_features, extra_feat_names = build_augmented_features(
            csv_path=SUPPORT_CSV,
            posteriors_csv=HMM_POSTERIORS_CSV,
            weighting_dir=WEIGHTING_DIR,
            stations=meta_tmp['stations'],
            station_to_idx=meta_tmp['station_to_idx'],
            start_date=start_date, end_date=end_date,
            resample_freq='2h',
            use_hmm=True, use_markov=True, use_ko=True,
        )
        print(f"  额外特征: {extra_feat_names}")
    else:
        print("  HMM/Ko 数据不存在，使用原始 18 维特征")

    support_train_ds, support_val_ds, support_test_ds, support_meta = build_support_datasets(
        csv_path=SUPPORT_CSV,
        history_steps=history_steps,
        pred_steps=pred_steps,
        start_date=start_date,
        end_date=end_date,
        val_ratio=0.15,
        test_ratio=0.15,
        resample_freq='2h',
        extra_features=extra_features,
        interpolation='linear',
    )

    support_batch_size = min(256, len(support_train_ds))
    support_train_loader = DataLoader(support_train_ds, batch_size=support_batch_size, shuffle=True, num_workers=0, pin_memory=True)
    support_val_loader = DataLoader(support_val_ds, batch_size=support_batch_size, shuffle=False, num_workers=0, pin_memory=True)
    support_test_loader = DataLoader(support_test_ds, batch_size=support_batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print(f"Support: Train={len(support_train_ds)}, Val={len(support_val_ds)}, Test={len(support_test_ds)}")

    # 6. Model
    print("\n=== Step 4: Model ===")
    model = EnhancedDualPathTransformerPredictor_v21(
        time_steps=config['time_steps'],
        d_model=config['d_model'],
        nhead=config['nhead'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        num_timesteps_output=config.get('num_timesteps_output', 1),
        pred_days=pred_steps,  # 2h粒度: 12步=24h
        num_support_features=support_meta['num_support_features'],
        num_stations=support_meta['num_stations'],
        support_d_model=64,
        support_nhead=4,
        support_num_layers=2,
        support_dropout=0.1,
        use_cross_attention=True,
        support_pooling='last',
        use_separate_he_encoder=True,
        he_split_layer=2,
        he_num_layers=2,
        n_he_regions=v21_meta.get('n_he_regions', 0) if use_multiresolution else 0,
        n_event_features=n_event_features,
        use_cnn_he=use_cnn_he,
    )

    # 如果有距离特征，用 V21WithDist 包装
    if use_dist:
        model = V21WithDist(model, d_model=config['d_model'])
        print("  Wrapped with V21WithDist (distance-to-face injection)")

    # 初始化 region_bias (用训练集正样本率的 log-odds)
    v21_meta = data.get('v21_meta', {})
    region_pos_rates = v21_meta.get('region_pos_rates')
    if region_pos_rates is not None:
        base_m = model.base if hasattr(model, 'base') else model
        if hasattr(base_m, 'region_bias'):
            import math
            logits = []
            for p in region_pos_rates:
                p_clip = max(min(p, 0.99), 0.01)
                logits.append(max(math.log(p_clip / (1 - p_clip)), -2.0))  # 限制下限，避免过度压制
            base_m.region_bias.data = torch.tensor(logits, dtype=torch.float32)
            print(f"  Region bias initialized: min={min(logits):.2f}, max={max(logits):.2f}")

    model.to(device)

    # 参数分组
    # 区域HE头 + CNN HE头 → 阶段4独立训练，阶段1-3不参与
    # he_global头及其编码器 → 阶段1-3和micro一起训练（利用per-cell梯度信号）
    he_regional_param_names = {
        'head_he_regional', 'he_global_proj',
        'region_feat_encoder', 'region_pos_embedding', 'region_self_attn',
        'region_attn_norm', 'region_bias',
        'head_he_combined',
        'event_feat_encoder',
        # CNN HE head
        'cnn_frame_encoder', 'cnn_spatial_proj', 'cnn_spatial_pe',
        'cnn_spatial_tf', 'cnn_temporal_pe', 'cnn_temporal_tf',
        'cnn_attn_pool', 'cnn_region_head',
        'lightweight_encoder', 'fusion_layer',
    }
    micro_param_names = {'micro_embedding', 'micro_pos', 'micro_encoder', 'micro_fusion',
                         'head_kde', 'head_high_energy', 'micro_station_embedding', 'head_micro_support',
                         'dist_encoder',
                         # he_global头及编码器 — 阶段1-3训练
                         'he_encoder', 'he_attn_pool', 'he_fusion', 'head_he_global'}
    support_param_names = {'station_embedding', 'support_gru', 'support_attn_pool', 'support_head'}
    cross_param_names = {'micro_cross_attn', 'support_cross_attn',
                         'micro_to_cross', 'cross_to_micro',
                         'support_to_cross', 'cross_to_support'}

    micro_params = []
    support_params = []
    cross_params = []
    for name, param in model.named_parameters():
        # V21WithDist 包装后参数在 base.* 下，需要取第二级
        parts = name.split('.')
        if parts[0] == 'base' and len(parts) > 1:
            top_name = parts[1]
        else:
            top_name = parts[0]

        if top_name in micro_param_names:
            micro_params.append(param)
        elif top_name in support_param_names:
            support_params.append(param)
        elif top_name in cross_param_names:
            cross_params.append(param)

    n_micro = sum(p.numel() for p in micro_params)
    n_support = sum(p.numel() for p in support_params)
    n_cross = sum(p.numel() for p in cross_params)
    print(f"v21 model: micro={n_micro:,}, support={n_support:,}, cross_attn={n_cross:,}, total={n_micro+n_support+n_cross:,}")

    # 7. Loss functions
    v21_meta = data.get('v21_meta', {})
    region_pos_rates = v21_meta.get('region_pos_rates')
    micro_loss_fn = MultiTaskLossV21(
        kde_weight=1.0,
        high_energy_weight=1.0,
        support_weight=0.0,  # 支架路径不在此 loss 中
        high_energy_pos_weight=v21_meta.get('high_energy_pos_weight'),
        he_global_weight=2.0 if use_multiresolution else 0.0,
        he_regional_weight=1.0 if use_multiresolution else 0.0,
        he_global_pos_weight=v21_meta.get('he_global_pos_weight'),
        he_regional_pos_weight=v21_meta.get('he_regional_pos_weight'),
        use_focal_loss=True,
        region_pos_rates=region_pos_rates,
    )
    micro_loss_fn.to(device)

    support_loss_fn = SupportRegressionLoss(pred_days=pred_steps)
    support_loss_fn.to(device)

    # 8. Optimizers & schedulers (在训练阶段创建，这里只设置超参数)
    micro_lr = config.get('learning_rate', 5e-5)
    support_lr = 1e-4
    joint_lr = 3e-5  # 联合微调用更小学习率
    wd = config.get('weight_decay', 3.816e-5)
    epochs = max(config.get('epochs', 80), 100)
    patience = max(config.get('patience', 10), 15)

    # 9. Training loop — 三阶段训练
    print(f"\n=== Step 5: Training (epochs={epochs}, patience={patience}) ===")
    print(f"  Strategy: 微震预训练 → 支架预训练 → 联合微调(cross-attention)")
    print(f"  Micro LR={micro_lr}, Support LR={support_lr}, Joint LR={joint_lr}")

    # ============================================
    # 阶段1: 训练微震模式（冻结支架路径）
    # ============================================
    print("\n" + "=" * 80)
    print("阶段1: 训练微震模式（KDE回归 + 高能事件分类）")
    print("=" * 80)

    # 创建微震optimizer（只包含微震参数）
    micro_optimizer = optim.Adam(micro_params, lr=micro_lr, weight_decay=wd)
    micro_scheduler = optim.lr_scheduler.ReduceLROnPlateau(micro_optimizer, 'min', patience=max(1, patience // 2), factor=0.5)

    best_val_kde_loss = float('inf')
    epochs_no_improve = 0
    micro_history = {
        'train_loss': [], 'val_loss': [], 'kde_loss': [],
    }

    for epoch in range(epochs):
        micro_train = train_micro_step(model, micro_train_loader, micro_loss_fn, micro_optimizer, device)
        micro_val, val_kde = eval_micro_step(model, micro_val_loader, micro_loss_fn, device)
        micro_scheduler.step(val_kde)

        micro_lr_now = micro_optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{epochs} | "
              f"train={micro_train:.6f} val={micro_val:.6f} (kde={val_kde:.6f}) lr={micro_lr_now:.2e}")

        micro_history['train_loss'].append(micro_train)
        micro_history['val_loss'].append(micro_val)
        micro_history['kde_loss'].append(val_kde)

        if val_kde < best_val_kde_loss:
            best_val_kde_loss = val_kde
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(run_dir, 'best_model_v21_micro.pth'))
            print(f"  -> Best micro model saved (val_kde_loss={val_kde:.6f})")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Micro mode early stopping at epoch {epoch+1}")
            break

    # 加载微震最佳模型
    print(f"\n加载微震最佳模型 (val_kde_loss={best_val_kde_loss:.6f})")
    model.load_state_dict(torch.load(os.path.join(run_dir, 'best_model_v21_micro.pth'), map_location=device))

    # ============================================
    # 阶段2: 训练支架模式（冻结微震路径）
    # ============================================
    print("\n" + "=" * 80)
    print("阶段2: 训练支架模式（支架阻力多步预测）")
    print("=" * 80)

    # 创建支架optimizer（只包含支架参数）
    support_optimizer = optim.Adam(support_params, lr=support_lr, weight_decay=wd)
    support_scheduler = optim.lr_scheduler.ReduceLROnPlateau(support_optimizer, 'min', patience=max(1, patience // 2), factor=0.5)

    best_val_support_loss = float('inf')
    support_epochs_no_improve = 0
    support_patience = 15
    support_history = {
        'train_loss': [], 'val_loss': [],
    }

    for epoch in range(epochs):
        support_train = train_support_step(model, support_train_loader, support_loss_fn, support_optimizer, device)
        support_val = eval_support_step(model, support_val_loader, support_loss_fn, device)
        support_scheduler.step(support_val)

        support_lr_now = support_optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{epochs} | "
              f"train={support_train:.6f} val={support_val:.6f} lr={support_lr_now:.2e}")

        support_history['train_loss'].append(support_train)
        support_history['val_loss'].append(support_val)

        if support_val < best_val_support_loss:
            best_val_support_loss = support_val
            support_epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(run_dir, 'best_model_v21_support.pth'))
            print(f"  -> Best support model saved (val_loss={support_val:.6f})")
        else:
            support_epochs_no_improve += 1

        if support_epochs_no_improve >= support_patience:
            print(f"Support mode early stopping at epoch {epoch+1}")
            break

    # 加载支架最佳模型（包含微震最佳参数）
    print(f"\n加载支架最佳模型 (val_loss={best_val_support_loss:.6f})")
    model.load_state_dict(torch.load(os.path.join(run_dir, 'best_model_v21_support.pth'), map_location=device))

    # ============================================
    # 阶段3: 联合微调（训练cross-attention + 全参数微调）
    # ============================================
    print("\n" + "=" * 80)
    print("阶段3: 联合微调（cross-attention + 全参数）")
    print("=" * 80)

    # 联合optimizer: 除区域HE/CNN头外的所有参数，较小学习率
    # 区域HE头在阶段4独立训练，阶段3不参与
    joint_params = []
    for name, param in model.named_parameters():
        parts = name.split('.')
        top = parts[1] if parts[0] == 'base' and len(parts) > 1 else parts[0]
        if top not in he_regional_param_names:
            joint_params.append(param)
    joint_optimizer = optim.Adam(joint_params, lr=joint_lr, weight_decay=wd)
    joint_scheduler = optim.lr_scheduler.ReduceLROnPlateau(joint_optimizer, 'min', patience=5, factor=0.5)

    best_val_joint_loss = float('inf')
    joint_epochs_no_improve = 0
    joint_patience = 10
    joint_epochs = min(epochs, 50)  # 联合微调不需要太多轮
    joint_history = {'train_loss': [], 'val_loss': []}

    # 联合loss: 微震 + 支架
    joint_micro_loss_fn = MultiTaskLossV21(
        kde_weight=1.0, high_energy_weight=1.0, support_weight=0.0,
        high_energy_pos_weight=v21_meta.get('high_energy_pos_weight'),
        he_global_weight=2.0 if use_multiresolution else 0.0,
        he_regional_weight=1.0 if use_multiresolution else 0.0,
        he_global_pos_weight=v21_meta.get('he_global_pos_weight'),
        he_regional_pos_weight=v21_meta.get('he_regional_pos_weight'),
        use_focal_loss=True,
        region_pos_rates=region_pos_rates,
    )
    joint_micro_loss_fn.to(device)

    for epoch in range(joint_epochs):
        model.train()
        total_joint_loss = 0
        n_batches = 0

        # 交替训练: 每个epoch先跑微震batch再跑支架batch
        # 微震部分
        micro_loss_epoch = 0
        for batch in micro_train_loader:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)
            joint_optimizer.zero_grad()
            target_main = batch.pop('target')
            target_he = batch.pop('target_high_energy')
            target_he_global = batch.pop('target_he_global', None)
            target_he_regional = batch.pop('target_he_regional', None)
            dist_to_face = batch.pop('dist_to_face', None)
            batch.pop('target_support_pred', None)
            batch.pop('weights', None)
            batch.pop('rock_thickness', None)
            window_id = batch.pop('window_id', None)
            event_features = batch.pop('event_features', None)
            regional_event_features = batch.pop('regional_event_features', None)
            kde_grid_patch = batch.pop('kde_grid_patch', None)
            lightweight_feat = batch.pop('lightweight_feat', None)
            batch.pop('support_history', None)
            fwd_kwargs = {'micro_history': batch['micro_history']}
            if dist_to_face is not None:
                fwd_kwargs['dist_to_face'] = dist_to_face
            if event_features is not None:
                fwd_kwargs['event_features'] = event_features
            if regional_event_features is not None:
                fwd_kwargs['regional_event_features'] = regional_event_features
            if kde_grid_patch is not None:
                fwd_kwargs['kde_grid_patch'] = kde_grid_patch
                if window_id is not None:
                    fwd_kwargs['window_id'] = window_id
                if lightweight_feat is not None:
                    fwd_kwargs['lightweight_feat'] = lightweight_feat
            pred, _ = model(**fwd_kwargs)
            target_dict = {'main': target_main, 'high_energy': target_he}
            if target_he_global is not None:
                target_dict['he_global'] = target_he_global
            if target_he_regional is not None:
                target_dict['he_regional'] = target_he_regional
            loss, _ = joint_micro_loss_fn(pred, target_dict)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            joint_optimizer.step()
            micro_loss_epoch += loss.item()

        # 支架部分
        support_loss_epoch = 0
        for batch in support_train_loader:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)
            joint_optimizer.zero_grad()
            target = batch['target_support']
            pred, _ = model(support_features=batch['support_features'],
                            station_id=batch['station_id'])
            loss, _ = support_loss_fn(pred['support_pred'], target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            joint_optimizer.step()
            support_loss_epoch += loss.item()

        n_micro_b = max(len(micro_train_loader), 1)
        n_support_b = max(len(support_train_loader), 1)
        train_loss = micro_loss_epoch / n_micro_b + support_loss_epoch / n_support_b

        # 验证: 只看支架val loss（主要优化目标）
        val_loss = eval_support_step(model, support_val_loader, support_loss_fn, device)
        joint_scheduler.step(val_loss)

        lr_now = joint_optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{joint_epochs} | "
              f"train={train_loss:.6f} val_support={val_loss:.6f} lr={lr_now:.2e}")

        joint_history['train_loss'].append(train_loss)
        joint_history['val_loss'].append(val_loss)

        if val_loss < best_val_joint_loss:
            best_val_joint_loss = val_loss
            joint_epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(run_dir, 'best_model_v21_joint.pth'))
            print(f"  -> Best joint model saved (val_loss={val_loss:.6f})")
        else:
            joint_epochs_no_improve += 1

        if joint_epochs_no_improve >= joint_patience:
            print(f"Joint mode early stopping at epoch {epoch+1}")
            break

    # 加载联合微调最佳模型
    joint_model_path = os.path.join(run_dir, 'best_model_v21_joint.pth')
    if os.path.exists(joint_model_path):
        print(f"\n加载联合微调最佳模型 (val_loss={best_val_joint_loss:.6f})")
        model.load_state_dict(torch.load(joint_model_path, map_location=device))

    # 恢复阶段1的KDE头权重（联合训练可能破坏KDE精度）
    micro_model_path = os.path.join(run_dir, 'best_model_v21_micro.pth')
    if os.path.exists(micro_model_path):
        micro_sd = torch.load(micro_model_path, map_location=device)
        kde_keys = [k for k in micro_sd if 'head_kde' in k or 'micro_fusion' in k]
        current_sd = model.state_dict()
        for k in kde_keys:
            if k in current_sd:
                current_sd[k] = micro_sd[k]
        model.load_state_dict(current_sd)
        print(f"  KDE头权重已从阶段1恢复 ({len(kde_keys)} keys: {kde_keys})")

    # ============================================
    # 阶段4: 独立训练CNN HE头（冻结v21主体）
    # ============================================
    if use_cnn_he:
        print("\n" + "=" * 80)
        print("阶段4: 独立训练CNN HE头（冻结v21主体，FocalBCE）")
        print("=" * 80)

        from loss import FocalBCEWithLogitsLoss

        # 冻结所有参数
        for p in model.parameters():
            p.requires_grad = False

        # 只解冻CNN HE头的所有相关模块
        cnn_he_param_names = he_regional_param_names  # 复用上面定义的区域HE参数名集合
        cnn_he_params = []
        for name, param in model.named_parameters():
            parts = name.split('.')
            top = parts[1] if parts[0] == 'base' and len(parts) > 1 else parts[0]
            if top in cnn_he_param_names:
                param.requires_grad = True
                cnn_he_params.append(param)
        n_cnn_he = sum(p.numel() for p in cnn_he_params)
        print(f"  CNN HE params: {n_cnn_he:,} (trainable) / {sum(p.numel() for p in model.parameters()):,} (total)")

        # 重新初始化CNN HE头权重（从头训练，不继承联合训练的权重）
        base_m = model.base if hasattr(model, 'base') else model
        cnn_modules = [base_m.cnn_frame_encoder, base_m.cnn_region_head]
        for attr in ['cnn_spatial_proj', 'cnn_spatial_tf', 'cnn_temporal_tf', 'cnn_attn_pool']:
            if hasattr(base_m, attr):
                cnn_modules.append(getattr(base_m, attr))
        if hasattr(base_m, 'lightweight_encoder'):
            cnn_modules.append(base_m.lightweight_encoder)
        if hasattr(base_m, 'fusion_layer'):
            cnn_modules.append(base_m.fusion_layer)
        for module in cnn_modules:
            for m in module.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
                elif isinstance(m, nn.GRU):
                    for pname, pp in m.named_parameters():
                        if 'weight' in pname:
                            nn.init.orthogonal_(pp)
                        elif 'bias' in pname:
                            nn.init.zeros_(pp)
        print("  CNN HE头权重已重新初始化")

        # 构建per-window数据集（不重复cell，每个window只出现一次）
        # 训练集: kde_patches + y_he_regional, 按window聚合
        def _build_window_dataset(kde_patches_np, y_he_regional_split, window_ids_split, cell_count):
            """从per-cell数据聚合到per-window: 每个window取第一个cell的标签"""
            unique_wids = np.unique(window_ids_split)
            n_w = len(unique_wids)
            labels = np.zeros((n_w, y_he_regional_split.shape[1]), dtype=np.float32)
            for i, wid in enumerate(unique_wids):
                # 取该window第一个cell的区域标签（同window所有cell标签相同）
                idx = np.where(window_ids_split == wid)[0][0]
                labels[i] = y_he_regional_split[idx]
            return torch.tensor(kde_patches_np, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)

        # --- 构建per-window原始数据 ---
        he_train_x_raw, he_train_y_raw = _build_window_dataset(
            kde_patches_data['train'], data['y_he_regional']['train'],
            window_ids_data['train'], meta['cell_count'])
        he_val_x_raw, he_val_y_raw = _build_window_dataset(
            kde_patches_data['val'], data['y_he_regional']['val'],
            window_ids_data['val'], meta['cell_count'])
        he_test_x, he_test_y = _build_window_dataset(
            kde_patches_data['test'], data['y_he_regional']['test'],
            window_ids_data['test'], meta['cell_count'])

        print(f"  HE windows: train={he_train_x_raw.shape[0]}, val={he_val_x_raw.shape[0]}, test={he_test_x.shape[0]}")

        # --- 数据增强: 重叠patch + 多horizon展开 ---
        PATCH_W = 50
        PATCH_STRIDE = 25
        PRED_DAYS = 3  # 多horizon展开

        def _extract_patches_and_expand(window_patches, window_labels, patch_w=PATCH_W, stride=PATCH_STRIDE, n_horizons=PRED_DAYS):
            """
            window_patches: [n_windows, T, H_crop, W_full]
            window_labels: [n_windows, n_regions]
            Returns: patches [N_aug, T, H_crop, patch_w], labels [N_aug, n_regions]
            """
            n_w, T, H, W_full = window_patches.shape
            n_patches_per_window = (W_full - patch_w) // stride + 1

            all_patches = []
            all_labels = []
            for wi in range(n_w):
                for pi in range(n_patches_per_window):
                    x_start = pi * stride
                    x_end = x_start + patch_w
                    patch = window_patches[wi, :, :, x_start:x_end]  # [T, H, patch_w]
                    label = window_labels[wi]  # [n_regions] — 所有patch共享window标签
                    # 多horizon展开: 每个patch复制n_horizons次（标签相同）
                    for h in range(n_horizons):
                        all_patches.append(patch)
                        all_labels.append(label)

            return torch.stack(all_patches), torch.stack(all_labels)

        he_train_x, he_train_y = _extract_patches_and_expand(he_train_x_raw, he_train_y_raw)
        he_val_x, he_val_y = _extract_patches_and_expand(he_val_x_raw, he_val_y_raw)

        print(f"  After augmentation: train={he_train_x.shape[0]}, val={he_val_x.shape[0]}")
        print(f"  Patch shape: {he_train_x.shape[1:]}")
        print(f"  Train pos rate: {he_train_y.mean():.4f}, regions={he_train_y.shape[1]}")

        # --- 构建 DataLoader ---
        from torch.utils.data import TensorDataset, DataLoader as DL
        he_train_ds = TensorDataset(he_train_x, he_train_y)
        he_val_ds = TensorDataset(he_val_x, he_val_y)
        he_batch_size = 32
        he_train_loader = DL(he_train_ds, batch_size=he_batch_size, shuffle=True, num_workers=0, pin_memory=True)
        he_val_loader = DL(he_val_ds, batch_size=he_batch_size, shuffle=False, num_workers=0, pin_memory=True)

        # Loss: FocalBCE (和独立实验一致)
        cnn_he_loss_fn = FocalBCEWithLogitsLoss(gamma=2.0, alpha=0.65, reduction='mean')
        cnn_he_loss_fn.to(device)

        cnn_he_optimizer = optim.Adam(cnn_he_params, lr=5e-4, weight_decay=1e-4)
        cnn_he_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            cnn_he_optimizer, 'min', patience=5, factor=0.5)

        cnn_he_epochs = 200
        cnn_he_patience = 20
        best_cnn_he_val_loss = float('inf')
        cnn_he_no_improve = 0

        for epoch in range(cnn_he_epochs):
            # --- Train ---
            model.train()
            epoch_loss = 0.0
            n_train_batches = 0
            for batch_patches, batch_labels in he_train_loader:
                batch_patches = batch_patches.to(device)
                batch_labels = batch_labels.to(device)

                cnn_he_optimizer.zero_grad()
                regional_logit = base_m._cnn_he_forward_dedup(batch_patches)
                loss = cnn_he_loss_fn(regional_logit, batch_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cnn_he_params, max_norm=1.0)
                cnn_he_optimizer.step()
                epoch_loss += loss.item()
                n_train_batches += 1
            train_loss = epoch_loss / max(n_train_batches, 1)

            # --- Val ---
            model.eval()
            val_epoch_loss = 0.0
            n_val_batches = 0
            with torch.no_grad():
                for val_patches, val_labels in he_val_loader:
                    val_patches = val_patches.to(device)
                    val_labels = val_labels.to(device)
                    val_logit = base_m._cnn_he_forward_dedup(val_patches)
                    val_epoch_loss += cnn_he_loss_fn(val_logit, val_labels).item()
                    n_val_batches += 1
            val_loss = val_epoch_loss / max(n_val_batches, 1)

            cnn_he_scheduler.step(val_loss)
            lr_now = cnn_he_optimizer.param_groups[0]['lr']

            if (epoch + 1) % 10 == 0 or epoch < 5 or val_loss < best_cnn_he_val_loss:
                print(f"  Epoch {epoch+1}/{cnn_he_epochs}: train={train_loss:.6f} val={val_loss:.6f} lr={lr_now:.1e}")

            if val_loss < best_cnn_he_val_loss:
                best_cnn_he_val_loss = val_loss
                cnn_he_no_improve = 0
                torch.save(model.state_dict(), os.path.join(run_dir, 'best_model_v21_cnn_he.pth'))
            else:
                cnn_he_no_improve += 1

            if cnn_he_no_improve >= cnn_he_patience:
                print(f"  CNN HE early stopping at epoch {epoch+1}")
                break

        # 加载最佳CNN HE模型
        cnn_he_path = os.path.join(run_dir, 'best_model_v21_cnn_he.pth')
        if os.path.exists(cnn_he_path):
            model.load_state_dict(torch.load(cnn_he_path, map_location=device))
            print(f"  加载最佳CNN HE模型 (val_loss={best_cnn_he_val_loss:.6f})")

        # 快速测试集评估
        model.eval()
        with torch.no_grad():
            test_patches = he_test_x.to(device)
            test_labels = he_test_y.to(device)
            test_logit = base_m._cnn_he_forward_dedup(test_patches)
            test_probs = torch.sigmoid(test_logit).cpu().numpy()
            test_targets = he_test_y.numpy()

        # per-window区域统计
        preds_bin = (test_probs >= 0.5).astype(int)
        targets_int = test_targets.astype(int)
        tp = ((preds_bin == 1) & (targets_int == 1)).sum()
        fn = ((preds_bin == 0) & (targets_int == 1)).sum()
        fp = ((preds_bin == 1) & (targets_int == 0)).sum()
        recall = tp / max(tp + fn, 1)
        fa_rate = fp / max(fp + tp, 1)
        print(f"  CNN HE独立训练结果: Recall={recall:.4f} ({tp}/{tp+fn}), 虚警率={fa_rate:.4f} ({fp}/{fp+tp})")

        # 解冻所有参数（恢复正常状态）
        for p in model.parameters():
            p.requires_grad = True

    # 保存最终模型
    torch.save(model.state_dict(), os.path.join(run_dir, 'best_model_v21.pth'))
    print(f"\n最终模型已保存: best_model_v21.pth")

    # 合并训练历史
    history = {
        'micro_train_loss': micro_history['train_loss'],
        'micro_val_loss': micro_history['val_loss'],
        'val_kde_loss': micro_history['kde_loss'],
        'support_train_loss': support_history['train_loss'],
        'support_val_loss': support_history['val_loss'],
        'joint_train_loss': joint_history['train_loss'],
        'joint_val_loss': joint_history['val_loss'],
    }

    print("\n--- Training complete ---")

    # 10. Plot
    plot_training_history(history, run_dir)

    # 11. Load best model & evaluate
    print("\n=== Step 6: Evaluation ===")
    best_sd = torch.load(os.path.join(run_dir, 'best_model_v21.pth'), map_location=device)
    model.load_state_dict(best_sd)
    model.to(device)

    scaler_path = os.path.join(run_dir, 'scaler.joblib')
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None

    if scaler is None:
        print("WARNING: scaler.joblib not found, skipping denormalized KDE evaluation.")

    r2 = evaluate_v21(model, micro_test_loader, support_test_loader, support_loss_fn,
                      scaler, device, run_dir, pred_steps=pred_steps, support_meta=support_meta)

    print(f"\nFinal KDE R2: {r2:.4f}")
    print(f"\nAll results saved to: {run_dir}")

    # 保存 support_meta 供后续使用
    joblib.dump(support_meta, os.path.join(run_dir, 'support_meta.joblib'))

    print("Done.")


if __name__ == '__main__':
    main()
