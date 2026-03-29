"""
支架按站时序数据集 (2h 原始频率版 v4)
========================================
v4: 不做gap过滤(保留全部样本), v1的15特征基础上加真实时间戳周期特征
  - 原始15维: resistance, advance, roll_12h, roll_3d, diff1, roll_std,
              roll_min/max_12h, lag1/6/12, adv_diff, adv_roll, dwt x3
  - 新增2维: sin_shift_16h, cos_shift_16h (16h检修周期)
  - 总计17维
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path
try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False


class SupportStationDataset(Dataset):
    """按站时序数据集，每个样本包含多特征历史窗口 + 站号 + 未来目标。"""

    def __init__(self, features, targets, station_ids, augment=False):
        self.features = torch.from_numpy(features).float()
        self.targets = torch.from_numpy(targets).float()
        self.station_ids = torch.from_numpy(station_ids).long()
        self.augment = augment

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feat = self.features[idx].clone()
        target = self.targets[idx]

        if self.augment:
            if torch.rand(1).item() < 0.5:
                feat = feat + torch.randn_like(feat) * 0.01

        return {
            'support_features': feat,
            'station_id': self.station_ids[idx],
            'target_support': target,
        }


def build_support_datasets(csv_path, history_steps=72, pred_steps=36,
                           start_date='2024-09-26', end_date='2025-06-19',
                           val_ratio=0.15, test_ratio=0.15,
                           resample_freq='2h', gap_threshold_hours=None,
                           extra_features=None):
    """
    从原始综采CSV构建按站时序数据集 (2h频率), v4版。

    参数:
        csv_path: CSV路径
        history_steps: 历史窗口长度 (2h步数, 72=6天)
        pred_steps: 预测步数 (2h步数, 12=24h)
        start_date, end_date: Stage2时间范围
        val_ratio, test_ratio: 验证/测试比例
        resample_freq: 重采样频率 ('2h')
        gap_threshold_hours: None=不过滤, 设置数值则跳过超过此时长gap的样本
        extra_features: dict {station_idx: np.array [T_total, n_extra]} 或 None
                        额外特征矩阵，将拼接到原始17维特征后面

    返回:
        train_ds, val_ds, test_ds: SupportStationDataset
        meta: dict 包含归一化参数等信息
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"支架数据文件不存在: {csv_path}")

    # === 1. 读取原始CSV ===
    df = pd.read_csv(csv_path, encoding='utf-8')
    df.columns = df.columns.str.strip()
    df['时间'] = pd.to_datetime(df['时间'])

    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date) + pd.Timedelta(hours=23, minutes=59)
    df = df[(df['时间'] >= start) & (df['时间'] <= end)].copy()

    stations = sorted(df['站号'].unique())
    station_to_idx = {s: i for i, s in enumerate(stations)}
    num_stations = len(stations)

    print(f"[支架数据集-2h-v4] 站数: {num_stations}, Stage2: {start_date} ~ {end_date}")
    print(f"  原始记录: {len(df)}, history={history_steps}步({history_steps*2}h), pred={pred_steps}步({pred_steps*2}h)")

    # === 2. 按站构建均匀2h时间序列 ===
    full_index = pd.date_range(start, end, freq=resample_freq)
    do_gap_filter = gap_threshold_hours is not None
    gap_threshold_steps = int(gap_threshold_hours / 2) if do_gap_filter else 0

    all_features = []
    all_targets = []
    all_station_ids = []
    samples_per_station_list = []
    total_skipped = 0

    for station in stations:
        sdf = df[df['站号'] == station][['时间', '支架阻力', '进尺']].copy()
        sdf = sdf.set_index('时间').sort_index()

        # 重采样到均匀2h网格
        sdf_resampled = sdf.reindex(full_index)

        # --- Gap检测 (仅当启用时) ---
        if do_gap_filter:
            has_data = sdf_resampled['支架阻力'].notna().values
            gap_distance = np.zeros(len(full_index), dtype=np.int32)
            last_real = -999
            for i in range(len(has_data)):
                if has_data[i]:
                    last_real = i
                gap_distance[i] = i - last_real
            gap_mask = gap_distance > gap_threshold_steps
        else:
            gap_mask = np.zeros(len(full_index), dtype=bool)

        # 填充缺失值
        sdf_resampled = sdf_resampled.ffill().bfill()

        resistance = sdf_resampled['支架阻力'].values.astype(np.float32)
        advance = sdf_resampled['进尺'].values.astype(np.float32)
        T_total = len(resistance)

        # --- 真实时间戳周期特征 (16h检修周期) ---
        timestamps = full_index
        hour_of_day = timestamps.hour.values.astype(np.float32) + timestamps.minute.values.astype(np.float32) / 60.0
        sin_shift_16h = np.sin(2 * np.pi * hour_of_day / 16).astype(np.float32)
        cos_shift_16h = np.cos(2 * np.pi * hour_of_day / 16).astype(np.float32)

        # --- 基础统计特征 ---
        rs = pd.Series(resistance)
        roll_12h = rs.rolling(6, min_periods=1).mean().values.astype(np.float32)
        roll_3d = rs.rolling(36, min_periods=1).mean().values.astype(np.float32)
        diff1 = np.concatenate([[0], np.diff(resistance)]).astype(np.float32)
        roll_std = rs.rolling(6, min_periods=1).std().fillna(0).values.astype(np.float32)

        # --- 滚动极值 (12h) ---
        roll_min_12h = rs.rolling(6, min_periods=1).min().values.astype(np.float32)
        roll_max_12h = rs.rolling(6, min_periods=1).max().values.astype(np.float32)

        # --- Lag特征 ---
        lag1 = np.concatenate([[resistance[0]], resistance[:-1]]).astype(np.float32)
        lag6 = np.concatenate([np.full(6, resistance[0]), resistance[:-6]]).astype(np.float32)
        lag12 = np.concatenate([np.full(12, resistance[0]), resistance[:-12]]).astype(np.float32)

        # --- 进尺变化率 ---
        adv_diff = np.concatenate([[0], np.diff(advance)]).astype(np.float32)
        adv_roll = pd.Series(advance).rolling(12, min_periods=1).mean().values.astype(np.float32)

        # --- DWT特征 ---
        if HAS_PYWT:
            try:
                cA, cD = pywt.dwt(resistance, 'db4', mode='symmetric')
                dwt_approx = np.interp(np.linspace(0, 1, T_total), np.linspace(0, 1, len(cA)), cA).astype(np.float32)
                dwt_detail = np.interp(np.linspace(0, 1, T_total), np.linspace(0, 1, len(cD)), cD).astype(np.float32)
                dwt_energy = pd.Series(dwt_detail**2).rolling(6, min_periods=1).mean().values.astype(np.float32)
            except Exception:
                dwt_approx = roll_3d.copy()
                dwt_detail = diff1.copy()
                dwt_energy = roll_std.copy()
        else:
            dwt_approx = roll_3d.copy()
            dwt_detail = diff1.copy()
            dwt_energy = roll_std.copy()

        # 堆叠特征: [T_total, 17]
        feat_matrix = np.stack([
            resistance, advance, roll_12h, roll_3d, diff1, roll_std,       # 基础6维
            roll_min_12h, roll_max_12h,                                     # 滚动极值2维
            lag1, lag6, lag12,                                              # Lag 3维
            adv_diff, adv_roll,                                            # 进尺变化2维
            dwt_approx, dwt_detail, dwt_energy,                           # DWT 3维
            sin_shift_16h, cos_shift_16h,                                  # 16h检修周期2维
        ], axis=-1)

        # --- 拼接额外特征 (HMM/Markov/Ko) ---
        sid = station_to_idx[station]
        if extra_features is not None and sid in extra_features:
            extra = extra_features[sid]  # [T_total, n_extra]
            if extra.shape[0] == feat_matrix.shape[0]:
                feat_matrix = np.concatenate([feat_matrix, extra], axis=-1)
            else:
                # 长度不匹配时截断或填充到 T_total
                n_extra = extra.shape[1]
                aligned = np.zeros((T_total, n_extra), dtype=np.float32)
                copy_len = min(extra.shape[0], T_total)
                aligned[:copy_len] = extra[:copy_len]
                feat_matrix = np.concatenate([feat_matrix, aligned], axis=-1)

        # --- 滑窗 ---
        n_samples = 0
        n_skipped = 0
        for t in range(history_steps, T_total - pred_steps + 1):
            if do_gap_filter:
                window_start = t - history_steps
                window_end = t + pred_steps
                if gap_mask[window_start:window_end].any():
                    n_skipped += 1
                    continue

            x = feat_matrix[t - history_steps: t]
            y = resistance[t: t + pred_steps]
            all_features.append(x)
            all_targets.append(y)
            all_station_ids.append(sid)
            n_samples += 1

        samples_per_station_list.append(n_samples)
        total_skipped += n_skipped

    all_features = np.array(all_features, dtype=np.float32)
    all_targets = np.array(all_targets, dtype=np.float32)
    all_station_ids = np.array(all_station_ids, dtype=np.int64)

    N = len(all_features)
    num_features = all_features.shape[-1]
    min_samples = min(samples_per_station_list) if samples_per_station_list else 0

    print(f"  每站样本数: {min_samples}~{max(samples_per_station_list)}, 总样本: {N}, 特征数: {num_features}")
    if do_gap_filter:
        print(f"  Gap过滤: 跳过 {total_skipped} 个样本 (gap>{gap_threshold_hours}h)")
    else:
        print(f"  Gap过滤: 关闭 (保留全部样本)")

    # === 3. 按时间顺序切分 ===
    train_idx, val_idx, test_idx = [], [], []
    offset = 0
    for s_idx, n_s in enumerate(samples_per_station_list):
        n_tr = int(n_s * (1 - val_ratio - test_ratio))
        n_va = int(n_s * val_ratio)
        train_idx.extend(range(offset, offset + n_tr))
        val_idx.extend(range(offset + n_tr, offset + n_tr + n_va))
        test_idx.extend(range(offset + n_tr + n_va, offset + n_s))
        offset += n_s

    train_idx = np.array(train_idx)
    val_idx = np.array(val_idx)
    test_idx = np.array(test_idx)

    # === 4. 归一化 ===
    train_feats = all_features[train_idx]
    feat_mean = train_feats.reshape(-1, num_features).mean(axis=0)
    feat_std = train_feats.reshape(-1, num_features).std(axis=0)
    feat_std[feat_std < 1e-8] = 1.0

    all_features = (all_features - feat_mean) / feat_std

    target_mean = float(all_targets[train_idx].mean())
    target_std = float(all_targets[train_idx].std())
    if target_std < 1e-8:
        target_std = 1.0
    all_targets = (all_targets - target_mean) / target_std

    print(f"  目标归一化: mean={target_mean:.4f} MPa, std={target_std:.4f} MPa")
    print(f"  切分: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # === 5. 构建 Dataset ===
    train_ds = SupportStationDataset(all_features[train_idx], all_targets[train_idx], all_station_ids[train_idx])
    val_ds = SupportStationDataset(all_features[val_idx], all_targets[val_idx], all_station_ids[val_idx])
    test_ds = SupportStationDataset(all_features[test_idx], all_targets[test_idx], all_station_ids[test_idx])

    meta = {
        'num_stations': num_stations,
        'num_support_features': num_features,
        'feature_names': [
            'resistance', 'advance', 'roll_12h', 'roll_3d', 'diff1', 'roll_std',
            'roll_min_12h', 'roll_max_12h',
            'lag1', 'lag6', 'lag12',
            'adv_diff', 'adv_roll',
            'dwt_approx', 'dwt_detail', 'dwt_energy',
            'sin_shift_16h', 'cos_shift_16h',
        ],
        'feat_mean': feat_mean,
        'feat_std': feat_std,
        'target_mean': target_mean,
        'target_std': target_std,
        'history_steps': history_steps,
        'pred_steps': pred_steps,
        'resample_freq': resample_freq,
        'stations': stations,
        'station_to_idx': station_to_idx,
        'samples_per_station': samples_per_station_list,
    }

    return train_ds, val_ds, test_ds, meta
