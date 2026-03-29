"""
v21 多任务模型 + Level-2/3 在线校准与漂移检测
================================================
1. Level-1: 批量推理（多步预测）
2. Level-2: 在线校准（残差 + HMM状态感知 + Ko感知）
3. Level-3: 漂移检测（CUSUM）
4. 消融实验: baseline / residual / +HMM / +Ko / all
"""

import os
import sys
import torch
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from collections import deque
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

# === 路径设置 ===
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CORE_DIR = Path(__file__).resolve().parent.parent / "core"
RESULTS_DIR = Path(__file__).resolve().parent.parent / 'results' / 'final_summary' / 'level23'

sys.path.insert(0, str(CORE_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from support_dataset_enhanced import build_support_datasets
from models.EnhancedDualPathTransformerPredictor_v21_multitask import EnhancedDualPathTransformerPredictor_v21, V21WithDist
from hmm_feature_engineering import build_augmented_features

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 数据路径
from core.data_paths import SUPPORT_CSV
HMM_POSTERIORS_CSV = RESULTS_DIR / 'hmm_analysis' / 'hmm_state_posteriors.csv'
WEIGHTING_DIR = RESULTS_DIR / 'hmm_analysis' / 'weighting'
from core.data_paths import BEST_MODEL_PTH as MODEL_PATH


# ═══════════════════════════════════════════════════════════════
# Level-2: 校准器
# ═══════════════════════════════════════════════════════════════

class ResidualCalibrator:
    """按站点维护残差偏差校正"""

    def __init__(self, num_stations, window_size=50):
        self.num_stations = num_stations
        self.window_size = window_size
        self.residual_buffers = {i: deque(maxlen=window_size) for i in range(num_stations)}
        self.bias = {i: 0.0 for i in range(num_stations)}
        self.global_residuals = deque(maxlen=window_size)
        self.global_bias = 0.0

    def update(self, station_ids, predictions, targets):
        residuals = targets - predictions
        for sid, res in zip(station_ids, residuals):
            self.residual_buffers[sid].append(res)
            self.global_residuals.append(res)
            if len(self.residual_buffers[sid]) >= 10:
                self.bias[sid] = np.mean(self.residual_buffers[sid])
        if len(self.global_residuals) >= 20:
            self.global_bias = np.mean(self.global_residuals)

    def calibrate(self, station_ids, predictions):
        calibrated = predictions.copy()
        for i, sid in enumerate(station_ids):
            if len(self.residual_buffers[sid]) >= 10:
                calibrated[i] += self.bias[sid]
            else:
                calibrated[i] += self.global_bias
        return calibrated

    def get_stats(self):
        return {
            "bias": {str(k): float(v) for k, v in self.bias.items()},
            "global_bias": float(self.global_bias),
        }


class HMMStateCalibrator:
    """基于 HMM 状态的差异化校准"""

    def __init__(self, num_states=3, window_size=50):
        self.num_states = num_states
        self.window_size = window_size
        self.state_residuals = {s: deque(maxlen=window_size) for s in range(num_states)}
        self.state_corrections = {s: 0.0 for s in range(num_states)}

    def update(self, predictions, targets, hmm_states):
        residuals = targets - predictions
        for i in range(len(predictions)):
            s = int(hmm_states[i]) - 1
            if 0 <= s < self.num_states:
                self.state_residuals[s].append(residuals[i])
                if len(self.state_residuals[s]) >= 10:
                    self.state_corrections[s] = np.mean(self.state_residuals[s])

    def calibrate(self, predictions, hmm_states):
        calibrated = predictions.copy()
        for i in range(len(predictions)):
            s = int(hmm_states[i]) - 1
            if 0 <= s < self.num_states:
                calibrated[i] += self.state_corrections[s]
        return calibrated

    def get_stats(self):
        return {
            "corrections": {str(s): float(v) for s, v in self.state_corrections.items()},
            "counts": {str(s): len(self.state_residuals[s]) for s in range(self.num_states)},
        }


class KoAwareCalibrator:
    """基于 Ko 系数的差异化校准"""

    def __init__(self, ko_threshold=1.3, window_size=50):
        self.ko_threshold = ko_threshold
        self.window_size = window_size
        self.high_ko_residuals = deque(maxlen=window_size)
        self.low_ko_residuals = deque(maxlen=window_size)
        self.high_ko_correction = 0.0
        self.low_ko_correction = 0.0

    def update(self, predictions, targets, ko_means):
        residuals = targets - predictions
        for i in range(len(predictions)):
            if ko_means[i] >= self.ko_threshold:
                self.high_ko_residuals.append(residuals[i])
            else:
                self.low_ko_residuals.append(residuals[i])
        if len(self.high_ko_residuals) >= 10:
            self.high_ko_correction = np.mean(self.high_ko_residuals)
        if len(self.low_ko_residuals) >= 10:
            self.low_ko_correction = np.mean(self.low_ko_residuals)

    def calibrate(self, predictions, ko_means):
        calibrated = predictions.copy()
        for i in range(len(predictions)):
            if ko_means[i] >= self.ko_threshold:
                calibrated[i] += self.high_ko_correction
            else:
                calibrated[i] += self.low_ko_correction
        return calibrated

    def get_stats(self):
        return {
            "ko_threshold": self.ko_threshold,
            "high_ko_correction": float(self.high_ko_correction),
            "low_ko_correction": float(self.low_ko_correction),
        }


# ═══════════════════════════════════════════════════════════════
# Level-3: CUSUM 漂移检测器
# ═══════════════════════════════════════════════════════════════

class DriftDetector:
    """CUSUM 漂移检测器"""

    def __init__(self, window_size=100, threshold=3.0):
        self.window_size = window_size
        self.threshold = threshold
        self.cusum_pos = 0
        self.cusum_neg = 0
        self.errors = deque(maxlen=window_size)
        self.baseline_mean = None
        self.baseline_std = None
        self.drift_count = 0

    def update(self, error):
        self.errors.append(error)
        if len(self.errors) < self.window_size // 2:
            return False
        if self.baseline_mean is None:
            self.baseline_mean = np.mean(self.errors)
            self.baseline_std = max(np.std(self.errors), 1e-6)
            return False
        deviation = error - self.baseline_mean
        self.cusum_pos = max(0, self.cusum_pos + deviation - self.baseline_std / 2)
        self.cusum_neg = max(0, self.cusum_neg - deviation - self.baseline_std / 2)
        if (self.cusum_pos > self.threshold * self.baseline_std or
                self.cusum_neg > self.threshold * self.baseline_std):
            self.drift_count += 1
            self.cusum_pos = 0
            self.cusum_neg = 0
            self.baseline_mean = np.mean(self.errors)
            self.baseline_std = max(np.std(self.errors), 1e-6)
            return True
        return False

    def get_status(self):
        return {
            "baseline_mean": float(self.baseline_mean) if self.baseline_mean else None,
            "baseline_std": float(self.baseline_std) if self.baseline_std else None,
            "drift_count": self.drift_count,
            "n_samples": len(self.errors),
        }


# ═══════════════════════════════════════════════════════════════
# 多时间尺度评估口径
# ═══════════════════════════════════════════════════════════════

HORIZON_CONFIGS = {
    '2h':  {'steps': 1,  'label': '2h (单步)'},
    '8h':  {'steps': 4,  'label': '8h (4步range)'},
    '12h': {'steps': 6,  'label': '12h (6步range)'},
    '24h': {'steps': 12, 'label': '24h (12步range)'},
}


def compute_metrics(pred, target):
    """计算 MAE / RMSE / R2 / MAPE(>=10)"""
    mae = mean_absolute_error(target, pred)
    rmse = np.sqrt(mean_squared_error(target, pred))
    r2 = r2_score(target, pred) if len(target) > 1 else 0.0
    mask_ge10 = target >= 10
    if mask_ge10.sum() > 0:
        mape = np.mean(np.abs((target[mask_ge10] - pred[mask_ge10]) / target[mask_ge10])) * 100
    else:
        mape = float('nan')
    return {'mae': float(mae), 'rmse': float(rmse), 'r2': float(r2), 'mape_ge10': float(mape)}


def extract_horizon_predictions(pred_all, target_all, horizon):
    """
    从 [N, 12] 多步预测中提取指定时间尺度的 range 预测。
    2h: step 0 (单点)
    8h: steps 0-3 (range, flatten)
    12h: steps 0-5
    24h: steps 0-11
    """
    n_steps = HORIZON_CONFIGS[horizon]['steps']
    p = pred_all[:, :n_steps].flatten()
    t = target_all[:, :n_steps].flatten()
    return p, t


# ═══════════════════════════════════════════════════════════════
# Level-1: 批量推理
# ═══════════════════════════════════════════════════════════════

def batch_inference(model, dataloader, device, target_mean, target_std):
    """
    对测试集做批量推理，返回反归一化后的预测和目标。

    返回:
        pred_all: [N, 12] 反归一化预测
        target_all: [N, 12] 反归一化目标
        station_ids: [N] 站号
        valid_masks: [N, 12] 有效掩码
    """
    model.eval()
    all_pred, all_target, all_sid, all_valid = [], [], [], []

    with torch.no_grad():
        for batch in dataloader:
            x = batch['support_features'].to(device)
            sid = batch['station_id'].to(device)
            target = batch['target_support']
            valid = batch['valid_mask']

            pred_dict, _ = model(support_features=x, station_id=sid)
            pred = pred_dict['support_pred'].cpu().numpy()  # [B, 12]

            all_pred.append(pred)
            all_target.append(target.numpy())
            all_sid.append(sid.cpu().numpy())
            all_valid.append(valid.numpy())

    pred_all = np.concatenate(all_pred)       # [N, 12]
    target_all = np.concatenate(all_target)   # [N, 12]
    station_ids = np.concatenate(all_sid)     # [N]
    valid_masks = np.concatenate(all_valid)   # [N, 12]

    # 反归一化
    pred_real = pred_all * target_std + target_mean
    target_real = target_all * target_std + target_mean

    return pred_real, target_real, station_ids, valid_masks


# ═══════════════════════════════════════════════════════════════
# Level-2 + Level-3: 在线校准 + 漂移检测 (消融实验)
# ═══════════════════════════════════════════════════════════════

ABLATION_CONFIGS = {
    'baseline':         {'mode': 'none'},
    'residual':         {'mode': 'station'},
    'res_x_hmm':        {'mode': 'station_x_hmm'},
    'res_x_ko':         {'mode': 'station_x_ko'},
    'res_x_hmm_x_ko':   {'mode': 'station_x_hmm_x_ko'},
}


class GroupedResidualCalibrator:
    """
    分组残差校准器: 按 (station, hmm_state, ko_group) 的组合维护独立偏差。
    避免多个独立校准器串联叠加偏差的问题。
    """

    def __init__(self, window_size=50, mode='station'):
        self.window_size = window_size
        self.mode = mode  # station / station_x_hmm / station_x_ko / station_x_hmm_x_ko
        self.buffers = {}  # {group_key: deque}
        self.bias = {}     # {group_key: float}
        self.global_buffer = deque(maxlen=window_size)
        self.global_bias = 0.0

    def _get_key(self, sid, hmm_state, ko_group):
        if self.mode == 'station':
            return int(sid)
        elif self.mode == 'station_x_hmm':
            return (int(sid), int(hmm_state))
        elif self.mode == 'station_x_ko':
            return (int(sid), int(ko_group))
        elif self.mode == 'station_x_hmm_x_ko':
            return (int(sid), int(hmm_state), int(ko_group))
        else:
            return 0  # baseline: 单一全局组

    def update(self, station_ids, predictions, targets, hmm_states, ko_groups):
        residuals = targets - predictions
        for i in range(len(predictions)):
            key = self._get_key(station_ids[i], hmm_states[i], ko_groups[i])
            if key not in self.buffers:
                self.buffers[key] = deque(maxlen=self.window_size)
                self.bias[key] = 0.0
            self.buffers[key].append(residuals[i])
            self.global_buffer.append(residuals[i])
            if len(self.buffers[key]) >= 5:
                self.bias[key] = float(np.mean(self.buffers[key]))
        if len(self.global_buffer) >= 10:
            self.global_bias = float(np.mean(self.global_buffer))

    def calibrate(self, station_ids, predictions, hmm_states, ko_groups):
        calibrated = predictions.copy()
        for i in range(len(predictions)):
            key = self._get_key(station_ids[i], hmm_states[i], ko_groups[i])
            if key in self.buffers and len(self.buffers[key]) >= 5:
                calibrated[i] += self.bias[key]
            else:
                calibrated[i] += self.global_bias
        return calibrated

    def get_stats(self):
        return {
            'n_groups': len(self.buffers),
            'global_bias': float(self.global_bias),
            'avg_group_bias': float(np.mean(list(self.bias.values()))) if self.bias else 0.0,
        }


def run_online_calibration(pred_real, target_real, station_ids, valid_masks,
                           hmm_states_per_sample, ko_groups_per_sample,
                           config_name, mode,
                           num_stations=16, batch_size=64):
    """
    对一种消融配置执行在线校准 + 漂移检测。

    使用 GroupedResidualCalibrator: 按 (station, hmm, ko) 组合分组,
    每组独立维护残差偏差, 避免多个校准器串联叠加。

    按时间顺序逐批处理:
      1. 先用当前校准器校准预测
      2. 计算校准后误差 → 更新漂移检测器
      3. 用真实观测更新校准器 (无泄漏)

    返回: {horizon: {raw_metrics, calib_metrics, drift_info}}
    """
    N = len(pred_real)
    is_baseline = (mode == 'none')

    # 初始化: 每个 horizon 一个分组校准器 + 一个漂移检测器
    calibrators = {h: GroupedResidualCalibrator(window_size=50, mode=mode) for h in HORIZON_CONFIGS}
    drift_dets = {h: DriftDetector(window_size=100, threshold=3.0) for h in HORIZON_CONFIGS}

    # 收集结果
    calib_preds = {h: [] for h in HORIZON_CONFIGS}
    raw_preds = {h: [] for h in HORIZON_CONFIGS}
    targets_collect = {h: [] for h in HORIZON_CONFIGS}
    drift_events = {h: [] for h in HORIZON_CONFIGS}

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        b_pred = pred_real[start:end]       # [B, 12]
        b_tgt = target_real[start:end]      # [B, 12]
        b_sid = station_ids[start:end]      # [B]
        b_hmm = hmm_states_per_sample[start:end]  # [B]
        b_ko = ko_groups_per_sample[start:end]     # [B]

        for horizon in HORIZON_CONFIGS:
            n_steps = HORIZON_CONFIGS[horizon]['steps']
            cal = calibrators[horizon]

            # 样本级: range 均值作为校准单元
            p_mean = b_pred[:, :n_steps].mean(axis=1)  # [B]
            t_mean = b_tgt[:, :n_steps].mean(axis=1)   # [B]

            # 1. 校准
            if is_baseline:
                calibrated_mean = p_mean.copy()
            else:
                calibrated_mean = cal.calibrate(b_sid, p_mean, b_hmm, b_ko)

            # 广播偏差到所有步
            bias = calibrated_mean - p_mean  # [B]
            p_range = b_pred[:, :n_steps]
            calibrated_range = p_range + bias[:, None]

            raw_preds[horizon].append(p_range.flatten())
            calib_preds[horizon].append(calibrated_range.flatten())
            targets_collect[horizon].append(b_tgt[:, :n_steps].flatten())

            # 2. 漂移检测
            batch_mae = np.mean(np.abs(b_tgt[:, :n_steps] - calibrated_range))
            is_drift = drift_dets[horizon].update(batch_mae)
            if is_drift:
                drift_events[horizon].append(start)

            # 3. 更新校准器 (无泄漏)
            if not is_baseline:
                cal.update(b_sid, p_mean, t_mean, b_hmm, b_ko)

    # 汇总指标
    results = {}
    for horizon in HORIZON_CONFIGS:
        raw_p = np.concatenate(raw_preds[horizon])
        cal_p = np.concatenate(calib_preds[horizon])
        tgt = np.concatenate(targets_collect[horizon])

        raw_m = compute_metrics(raw_p, tgt)
        cal_m = compute_metrics(cal_p, tgt)

        results[horizon] = {
            'raw': raw_m,
            'calibrated': cal_m,
            'improvement': {
                'delta_mae': float(cal_m['mae'] - raw_m['mae']),
                'delta_r2': float(cal_m['r2'] - raw_m['r2']),
                'pct': float((raw_m['mae'] - cal_m['mae']) / raw_m['mae'] * 100) if raw_m['mae'] > 0 else 0,
            },
            'drift': {
                'n_drifts': len(drift_events[horizon]),
                'drift_positions': drift_events[horizon],
                'detector_status': drift_dets[horizon].get_status(),
            },
        }

    return results


# ═══════════════════════════════════════════════════════════════
# 可视化
# ═══════════════════════════════════════════════════════════════

def plot_ablation_comparison(all_results, save_dir):
    """绘制消融实验对比图"""
    plt.rcParams['font.family'] = 'Times New Roman'
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    horizons = ['2h', '8h', '12h', '24h']
    configs = list(all_results.keys())
    x = np.arange(len(configs))
    width = 0.35

    for idx, horizon in enumerate(horizons):
        ax = axes[idx // 2, idx % 2]
        raw_maes = [all_results[c][horizon]['raw']['mae'] for c in configs]
        cal_maes = [all_results[c][horizon]['calibrated']['mae'] for c in configs]

        bars1 = ax.bar(x - width/2, raw_maes, width, label='Raw', color='#ff9999', edgecolor='none')
        bars2 = ax.bar(x + width/2, cal_maes, width, label='Calibrated', color='#66b3ff', edgecolor='none')

        ax.set_xlabel('Configuration')
        ax.set_ylabel('MAE (MPa)')
        ax.set_title(f'{HORIZON_CONFIGS[horizon]["label"]}')
        ax.set_xticks(x)
        ax.set_xticklabels(configs, rotation=15, fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Level-2 Calibration Ablation: MAE by Horizon', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_dir / 'ablation_mae_comparison.png', dpi=150)
    plt.close(fig)
    print(f"  ablation_mae_comparison.png saved")


def plot_drift_detection(all_results, save_dir):
    """绘制漂移检测结果"""
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    best_config = list(all_results.keys())[-1]  # 最后一个配置

    for idx, horizon in enumerate(['2h', '8h', '12h', '24h']):
        ax = axes[idx]
        drift_info = all_results[best_config][horizon]['drift']
        n_drifts = drift_info['n_drifts']
        positions = drift_info['drift_positions']

        ax.set_title(f'{horizon}: {n_drifts} drifts')
        ax.set_xlabel('Sample batch index')
        ax.set_ylabel('Drift event')

        if positions:
            ax.vlines(positions, 0, 1, colors='red', alpha=0.7, linewidth=1.5)
            ax.set_ylim(-0.1, 1.1)
        else:
            ax.text(0.5, 0.5, 'No drift detected', ha='center', va='center', transform=ax.transAxes)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f'Level-3 CUSUM Drift Detection (config={best_config})', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(save_dir / 'drift_detection.png', dpi=150)
    plt.close(fig)
    print(f"  drift_detection.png saved")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("v21 多任务模型 + Level-2/3 在线校准与漂移检测")
    print("=" * 70)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    # ── 1. 构建数据集 (含 HMM/Ko 增强特征) ──
    print("\n" + "=" * 60)
    print("Step 1: 构建支架数据集 (含 HMM + Markov + Ko 特征)")
    print("=" * 60)

    history_steps = 72
    pred_steps = 12
    start_date = '2024-09-26'
    end_date = '2025-06-19'

    # 先构建 baseline 获取 stations 映射
    _, _, _, meta_tmp = build_support_datasets(
        csv_path=SUPPORT_CSV, history_steps=history_steps, pred_steps=pred_steps,
        start_date=start_date, end_date=end_date,
        val_ratio=0.15, test_ratio=0.15, resample_freq='2h',
        split_mode='temporal', split_gap=84,
    )

    # 构建 HMM + Ko 增强特征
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
    print(f"  额外特征 ({len(extra_feat_names)}维): {extra_feat_names}")

    # 构建最终数据集 (含增强特征, temporal split)
    train_ds, val_ds, test_ds, support_meta = build_support_datasets(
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
        split_mode='temporal',
        split_gap=84,
    )

    num_features = support_meta['num_support_features']
    num_stations = support_meta['num_stations']
    target_mean = support_meta['target_mean']
    target_std = support_meta['target_std']

    print(f"  特征维度: {num_features}, 站点数: {num_stations}")
    print(f"  训练/验证/测试: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")
    print(f"  目标统计: mean={target_mean:.2f}, std={target_std:.2f}")

    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    # ── 2. 加载模型 ──
    print("\n" + "=" * 60)
    print("Step 2: 加载 v21 多任务模型")
    print("=" * 60)

    base_model = EnhancedDualPathTransformerPredictor_v21(
        time_steps=15,
        d_model=64,
        nhead=4,
        num_layers=4,
        dropout=0.2,
        num_timesteps_output=1,
        pred_days=pred_steps,
        num_support_features=num_features,
        num_stations=num_stations,
        support_d_model=64,
        support_nhead=4,
        support_num_layers=2,
        support_dropout=0.2,
        use_shared_encoder=False,
        use_cross_attention=True,
        use_separate_he_encoder=True,
        he_split_layer=2,
        he_num_layers=2,
        n_he_regions=30,
        n_event_features=14,
        use_cnn_he=True,
        cnn_he_dim=48,
        cnn_he_gru_dim=96,
        cnn_he_dropout=0.2,
    ).to(device)
    model = V21WithDist(base_model, d_model=64).to(device)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  模型参数: {total_params:,}")
    print(f"  权重来源: {MODEL_PATH}")

    # ── 3. Level-1 批量推理 ──
    print("\n" + "=" * 60)
    print("Step 3: Level-1 批量推理")
    print("=" * 60)

    pred_real, target_real, station_ids, valid_masks = batch_inference(
        model, test_loader, device, target_mean, target_std
    )
    print(f"  推理完成: {pred_real.shape[0]} 样本, 每样本 {pred_real.shape[1]} 步")

    # 过滤有效样本 (目标方差 > 0)
    target_var = target_real.var(axis=1)
    valid_sample_mask = target_var > 1e-6
    pred_real = pred_real[valid_sample_mask]
    target_real = target_real[valid_sample_mask]
    station_ids = station_ids[valid_sample_mask]
    valid_masks = valid_masks[valid_sample_mask]
    print(f"  有效样本: {pred_real.shape[0]} (过滤 {(~valid_sample_mask).sum()} 个死点)")

    # baseline 指标 (无校准)
    for horizon in HORIZON_CONFIGS:
        p, t = extract_horizon_predictions(pred_real, target_real, horizon)
        m = compute_metrics(p, t)
        print(f"  {horizon} baseline: MAE={m['mae']:.3f}, RMSE={m['rmse']:.3f}, "
              f"R2={m['r2']:.4f}, MAPE(>=10)={m['mape_ge10']:.2f}%")

    # ── 4. 提取 HMM 状态和 Ko 均值 (用于校准器) ──
    print("\n" + "=" * 60)
    print("Step 4: 提取 HMM 状态和 Ko 均值")
    print("=" * 60)

    # extra_features (raw): {station_idx: [T_total, 11]}
    # 特征顺序: [P_stable, P_accumulation, P_adjustment,
    #            state_duration, transition_entropy, p_transition, days_since_adjustment,
    #            Ko_mean_station, Ko_std_station, days_since_weighting, weighting_cycle_ratio]
    #
    # 注意: test_ds 中的特征已被 zscore 归一化, 需要反归一化才能得到原始值
    # feat_mean/feat_std 在 support_meta 中

    hmm_states_per_sample = np.ones(len(pred_real), dtype=np.int32)
    ko_means_per_sample = np.ones(len(pred_real), dtype=np.float32) * 1.3

    base_feat_dim = num_features - len(extra_feat_names)
    feat_mean = support_meta['feat_mean']  # [num_features]
    feat_std = support_meta['feat_std']    # [num_features]

    if len(extra_feat_names) >= 11:
        print(f"  基础特征维度: {base_feat_dim}, 额外特征维度: {len(extra_feat_names)}")

        # 反归一化参数 (extra 部分)
        ko_mean_idx = base_feat_dim + 7  # Ko_mean_station 在完整特征中的索引
        ko_feat_mean = feat_mean[ko_mean_idx]
        ko_feat_std = feat_std[ko_mean_idx]
        print(f"  Ko_mean 归一化参数: mean={ko_feat_mean:.3f}, std={ko_feat_std:.3f}")

        hmm_list = []
        ko_list = []
        for i in range(len(test_ds)):
            sample = test_ds[i]
            feat = sample['support_features'].numpy()  # [T, F] (已归一化)
            last_step = feat[-1]  # [F]

            # HMM 后验: 反归一化后取 argmax
            hmm_norm = last_step[base_feat_dim:base_feat_dim+3]
            hmm_raw = hmm_norm * feat_std[base_feat_dim:base_feat_dim+3] + feat_mean[base_feat_dim:base_feat_dim+3]
            map_state = np.argmax(hmm_raw) + 1  # 1/2/3
            hmm_list.append(map_state)

            # Ko_mean: 反归一化到原始尺度
            ko_norm = last_step[ko_mean_idx]
            ko_raw = ko_norm * ko_feat_std + ko_feat_mean
            ko_list.append(ko_raw)

        hmm_all = np.array(hmm_list, dtype=np.int32)
        ko_all = np.array(ko_list, dtype=np.float32)
        hmm_states_per_sample = hmm_all[valid_sample_mask]
        ko_means_per_sample = ko_all[valid_sample_mask]

        print(f"  HMM 状态分布: S1={np.sum(hmm_states_per_sample==1)}, "
              f"S2={np.sum(hmm_states_per_sample==2)}, S3={np.sum(hmm_states_per_sample==3)}")
        print(f"  Ko 均值范围 (原始尺度): {ko_means_per_sample.min():.3f} ~ {ko_means_per_sample.max():.3f}")
        print(f"  Ko > 1.3 比例: {(ko_means_per_sample >= 1.3).mean()*100:.1f}%")
    else:
        print("  警告: 额外特征不足11维, 使用默认 HMM=1, Ko=1.3")

    # Ko 二值分组: 用中位数分高/低两组 (0/1)
    ko_median = float(np.median(ko_means_per_sample))
    ko_groups = (ko_means_per_sample >= ko_median).astype(np.int32)
    print(f"  Ko 分组阈值 (中位数): {ko_median:.3f}, 高组={ko_groups.sum()}, 低组={len(ko_groups)-ko_groups.sum()}")

    # ── 5. Level-2/3 消融实验 ──
    print("\n" + "=" * 60)
    print("Step 5: Level-2/3 消融实验")
    print("=" * 60)

    all_ablation_results = {}

    for config_name, cfg in ABLATION_CONFIGS.items():
        print(f"\n--- {config_name}: mode={cfg['mode']} ---")

        results = run_online_calibration(
            pred_real, target_real, station_ids, valid_masks,
            hmm_states_per_sample, ko_groups,
            config_name=config_name,
            mode=cfg['mode'],
            num_stations=num_stations,
            batch_size=64,
        )

        all_ablation_results[config_name] = results

        for horizon in ['2h', '8h', '12h', '24h']:
            r = results[horizon]
            print(f"  {horizon}: MAE {r['raw']['mae']:.3f} -> {r['calibrated']['mae']:.3f} "
                  f"({r['improvement']['pct']:+.2f}%), "
                  f"R2 {r['raw']['r2']:.4f} -> {r['calibrated']['r2']:.4f}, "
                  f"drifts={r['drift']['n_drifts']}")

    # ── 6. 汇总表格 ──
    print("\n" + "=" * 70)
    print("消融实验汇总 (校准后 MAE)")
    print("=" * 70)

    header = f"{'Config':<12}"
    for h in ['2h', '8h', '12h', '24h']:
        header += f" {'MAE_'+h:<10} {'dR2_'+h:<10}"
    print(header)
    print("-" * 100)

    for config_name in ABLATION_CONFIGS:
        row = f"{config_name:<12}"
        for h in ['2h', '8h', '12h', '24h']:
            r = all_ablation_results[config_name][h]
            row += f" {r['calibrated']['mae']:<10.3f} {r['improvement']['delta_r2']:<+10.4f}"
        print(row)

    # ── 7. 可视化 ──
    print("\n" + "=" * 60)
    print("Step 6: 生成可视化")
    print("=" * 60)

    plot_ablation_comparison(all_ablation_results, RESULTS_DIR)
    plot_drift_detection(all_ablation_results, RESULTS_DIR)

    # ── 8. 保存结果 ──
    print("\n" + "=" * 60)
    print("Step 7: 保存结果")
    print("=" * 60)

    results_file = RESULTS_DIR / "level23_ablation_results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        # drift_positions 可能很长, 只保留前20个
        save_data = {}
        for cfg_name, cfg_results in all_ablation_results.items():
            save_data[cfg_name] = {}
            for h, hr in cfg_results.items():
                hr_copy = json.loads(json.dumps(hr))
                hr_copy['drift']['drift_positions'] = hr_copy['drift']['drift_positions'][:20]
                save_data[cfg_name][h] = hr_copy
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    print(f"  结果: {results_file}")

    print(f"\n完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    return all_ablation_results


if __name__ == '__main__':
    main()
