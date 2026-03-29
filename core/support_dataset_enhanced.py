"""
支架按站时序数据集 - 增强版 (周期性特征 + DWT + DTW)
====================================================
在原有特征基础上添加：
1. 周期性特征: 小时、星期、月份的sin/cos编码
2. DWT特征: 离散小波变换提取多尺度特征
3. DTW特征: 动态时间规整捕捉相邻站时序相似性
4. 评估时过滤方差为0的点
5. 支持分站MinMax归一化
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path
import hashlib
import pickle
import pywt


class SupportStationDataset(Dataset):
    """按站时序数据集，每个样本包含多特征历史窗口 + 站号 + 未来目标。"""

    def __init__(self, features, targets, station_ids, valid_mask=None):
        """
        参数:
            features: np.array [N, history_steps, num_features]
            targets:  np.array [N, pred_steps]
            station_ids: np.array [N] int, 站号索引 0-15
            valid_mask: np.array [N, pred_steps] bool, 标记有效预测点（方差>0）
        """
        self.features = torch.from_numpy(features).float()
        self.targets = torch.from_numpy(targets).float()
        self.station_ids = torch.from_numpy(station_ids).long()

        if valid_mask is not None:
            self.valid_mask = torch.from_numpy(valid_mask).bool()
        else:
            self.valid_mask = torch.ones_like(self.targets, dtype=torch.bool)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return {
            'support_features': self.features[idx],    # [T, F]
            'station_id': self.station_ids[idx],        # scalar
            'target_support': self.targets[idx],        # [pred_steps]
            'valid_mask': self.valid_mask[idx],         # [pred_steps]
        }


def add_cyclical_features(timestamps):
    """
    添加周期性特征（sin/cos编码）

    参数:
        timestamps: pd.DatetimeIndex
    返回:
        np.array [T, 6]: hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos
    """
    hour = timestamps.hour
    dow = timestamps.dayofweek  # 0=Monday, 6=Sunday
    month = timestamps.month

    # Sin/Cos编码
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    dow_sin = np.sin(2 * np.pi * dow / 7)
    dow_cos = np.cos(2 * np.pi * dow / 7)
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    return np.stack([hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos], axis=-1).astype(np.float32)


def add_dwt_features(signal, wavelet='db4', level=2):
    """
    添加离散小波变换特征

    参数:
        signal: np.array [T], 原始信号
        wavelet: 小波基函数
        level: 分解层数
    返回:
        np.array [T, level+1]: 近似系数 + 各层细节系数
    """
    # 对信号进行DWT分解
    coeffs = pywt.wavedec(signal, wavelet, level=level)

    # 重构各层系数到原始长度
    features = []
    for i, coeff in enumerate(coeffs):
        # 上采样到原始长度
        upsampled = np.repeat(coeff, len(signal) // len(coeff) + 1)[:len(signal)]
        features.append(upsampled)

    return np.stack(features, axis=-1).astype(np.float32)


def dtw_distance(s1, s2, band_radius=5):
    """
    纯numpy Sakoe-Chiba带约束DTW距离

    参数:
        s1, s2: np.array [T], 两段时序
        band_radius: int, Sakoe-Chiba带宽
    返回:
        float, DTW距离
    """
    n, m = len(s1), len(s2)
    cost = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - band_radius)
        j_hi = min(m, i + band_radius)
        for j in range(j_lo, j_hi + 1):
            d = (s1[i - 1] - s2[j - 1]) ** 2
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(np.sqrt(cost[n, m]))


def compute_station_dtw_features(station_resistance, stations, dtw_window=24):
    """
    计算每站每时刻的DTW特征（与相邻站的时序相似性）

    参数:
        station_resistance: dict {station: np.array [T]}, 各站阻力序列
        stations: list, 排序后的站号列表
        dtw_window: int, DTW滑动窗口长度（步数，默认24=48h）
    返回:
        dict {station: np.array [T, 3]}, dtw_left / dtw_right / dtw_best_corr
    """
    T = len(next(iter(station_resistance.values())))
    n_stations = len(stations)
    dtw_feats = {}

    # 预计算站间相关性矩阵（用于dtw_best_corr）
    corr_matrix = np.zeros((n_stations, n_stations))
    for i in range(n_stations):
        for j in range(i + 1, n_stations):
            r = np.corrcoef(station_resistance[stations[i]],
                            station_resistance[stations[j]])[0, 1]
            corr_matrix[i, j] = r
            corr_matrix[j, i] = r

    for si, station in enumerate(stations):
        feats = np.zeros((T, 3), dtype=np.float32)

        # 找左邻、右邻、最佳相关站
        left_station = stations[si - 1] if si > 0 else None
        right_station = stations[si + 1] if si < n_stations - 1 else None

        # 最佳相关站（排除自身）
        corr_row = corr_matrix[si].copy()
        corr_row[si] = -np.inf
        best_idx = int(np.argmax(corr_row))
        best_station = stations[best_idx]

        s_self = station_resistance[station]

        for t in range(dtw_window, T):
            seg_self = s_self[t - dtw_window:t]

            if left_station is not None:
                seg_left = station_resistance[left_station][t - dtw_window:t]
                feats[t, 0] = dtw_distance(seg_self, seg_left, band_radius=5)

            if right_station is not None:
                seg_right = station_resistance[right_station][t - dtw_window:t]
                feats[t, 1] = dtw_distance(seg_self, seg_right, band_radius=5)

            seg_best = station_resistance[best_station][t - dtw_window:t]
            feats[t, 2] = dtw_distance(seg_self, seg_best, band_radius=5)

        dtw_feats[station] = feats

    return dtw_feats


def get_dtw_cache_path(stations, dtw_window, T_total, cache_dir):
    """根据参数哈希生成DTW缓存路径"""
    key = f"stations={'_'.join(map(str, stations))}_w{dtw_window}_T{T_total}"
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    return Path(cache_dir) / f"dtw_cache_{h}.pkl"


def denormalize_targets(pred, station_ids, meta):
    """
    通用反归一化，自动判断zscore/minmax

    参数:
        pred: np.array [N, pred_steps], 归一化后的预测值
        station_ids: np.array [N], 站号索引
        meta: dict, 包含归一化参数
    返回:
        np.array [N, pred_steps], 原始尺度的预测值
    """
    norm_type = meta.get('normalization', 'zscore')
    if norm_type == 'minmax_per_station':
        result = np.empty_like(pred)
        t_min_map = meta['target_min_per_station']
        t_max_map = meta['target_max_per_station']
        for sid in np.unique(station_ids):
            mask = station_ids == sid
            t_min = t_min_map[sid]
            t_max = t_max_map[sid]
            t_range = t_max - t_min
            if t_range < 1e-8:
                t_range = 1.0
            result[mask] = pred[mask] * t_range + t_min
        return result
    else:
        t_mean = meta['target_mean']
        t_std = meta['target_std']
        return pred * t_std + t_mean


def compute_valid_mask(resistance, history_steps, pred_steps, window_size=6):
    """
    计算有效预测点的mask（过滤方差为0的区域）

    参数:
        resistance: np.array [T], 支架阻力序列
        history_steps: int, 历史窗口长度
        pred_steps: int, 预测步数
        window_size: int, 计算方差的窗口大小
    返回:
        valid_mask: np.array [N, pred_steps] bool
    """
    T = len(resistance)
    valid_mask = []

    for t in range(history_steps, T - pred_steps + 1):
        # 对未来pred_steps个点，检查每个点周围window_size的方差
        mask = np.ones(pred_steps, dtype=bool)
        for i in range(pred_steps):
            idx = t + i
            start = max(0, idx - window_size // 2)
            end = min(T, idx + window_size // 2 + 1)
            local_var = np.var(resistance[start:end])
            if local_var < 1e-6:  # 方差接近0
                mask[i] = False
        valid_mask.append(mask)

    return np.array(valid_mask, dtype=bool)


def compute_data_coverage(df_station_times, full_index, tolerance_hours=1.0):
    """
    计算每个2h网格点是否有真实数据覆盖（向量化实现）

    参数:
        df_station_times: pd.DatetimeIndex, 某站原始采集时间戳
        full_index: pd.DatetimeIndex, 2h均匀网格
        tolerance_hours: float, 容差（±小时）
    返回:
        has_real_data: np.array [T] bool, 每个网格点是否有真实数据
    """
    has_real_data = np.zeros(len(full_index), dtype=bool)
    if len(df_station_times) == 0:
        return has_real_data
    tolerance_ns = int(tolerance_hours * 3600 * 1e9)
    raw_ns = np.sort(pd.DatetimeIndex(df_station_times).astype(np.int64))
    grid_ns = full_index.astype(np.int64)
    # 对每个网格点，用searchsorted找最近的原始数据点
    idx = np.searchsorted(raw_ns, grid_ns)
    for offset in [0, -1]:
        check_idx = np.clip(idx + offset, 0, len(raw_ns) - 1)
        diff = np.abs(grid_ns - raw_ns[check_idx])
        has_real_data |= (diff <= tolerance_ns)
    return has_real_data


def find_valid_segments(has_real_data, max_gap=3, min_length=72):
    """
    找出有效连续段（真实数据密集的区域）

    参数:
        has_real_data: np.array [T] bool
        max_gap: int, 段内允许的最大连续缺失步数（3步=6h）
        min_length: int, 最短有效段长度（72步=6天）
    返回:
        segments: list of (start_idx, end_idx), 左闭右开
    """
    T = len(has_real_data)
    segments = []
    seg_start = None
    gap_count = 0

    for i in range(T):
        if has_real_data[i]:
            if seg_start is None:
                seg_start = i
            gap_count = 0
        else:
            if seg_start is not None:
                gap_count += 1
                if gap_count > max_gap:
                    # 段结束（回退到最后一个有数据的点）
                    seg_end = i - gap_count + 1
                    if seg_end - seg_start >= min_length:
                        segments.append((seg_start, seg_end))
                    seg_start = None
                    gap_count = 0

    # 处理末尾段
    if seg_start is not None:
        seg_end = T - gap_count  # 排除尾部缺失
        if seg_end - seg_start >= min_length:
            segments.append((seg_start, seg_end))

    return segments


def interpolate_with_mask(sdf, full_index, has_real_data, max_interp_gap=3):
    """
    智能插值：短缺失线性插值，长缺失ffill，并生成confidence数组

    参数:
        sdf: DataFrame, 原始数据（已set_index为时间）
        full_index: pd.DatetimeIndex, 2h均匀网格
        has_real_data: np.array [T] bool
        max_interp_gap: int, 线性插值的最大连续缺失步数
    返回:
        result_df: DataFrame, 插值后的数据
        confidence: np.array [T] float, 1.0=真实, 0.5=短插值, 0.0=长缺失ffill
    """
    T = len(full_index)
    confidence = np.ones(T, dtype=np.float32)

    # reindex到完整网格（缺失为NaN）
    result_df = sdf.reindex(full_index)

    # 标记连续缺失段
    is_missing = ~has_real_data
    gap_starts = []
    i = 0
    while i < T:
        if is_missing[i]:
            gap_start = i
            while i < T and is_missing[i]:
                i += 1
            gap_len = i - gap_start
            gap_starts.append((gap_start, gap_len))
        else:
            i += 1

    # 对短缺失做线性插值，长缺失做ffill
    for gap_start, gap_len in gap_starts:
        if gap_len <= max_interp_gap:
            # 短缺失：confidence=0.5（后面线性插值）
            confidence[gap_start:gap_start + gap_len] = 0.5
        else:
            # 长缺失：confidence=0.0
            confidence[gap_start:gap_start + gap_len] = 0.0

    # 线性插值（只对短缺失有效，长缺失的NaN保留）
    # 先标记长缺失位置
    long_gap_mask = confidence == 0.0
    # 临时把长缺失位置设为NaN以外的标记，插值后恢复
    # 策略：先ffill所有，再对短缺失区域用线性插值覆盖

    # Step 1: 全部ffill+bfill作为fallback
    filled_df = result_df.ffill().bfill()

    # Step 2: 对短缺失区域做线性插值
    # 用limit参数限制插值范围
    interp_df = result_df.interpolate(method='linear', limit=max_interp_gap, limit_direction='forward')
    interp_df = interp_df.bfill()  # 处理开头的NaN

    # Step 3: 合并——短缺失用线性插值，长缺失用ffill
    final_df = filled_df.copy()
    for gap_start, gap_len in gap_starts:
        if gap_len <= max_interp_gap:
            final_df.iloc[gap_start:gap_start + gap_len] = interp_df.iloc[gap_start:gap_start + gap_len]

    return final_df, confidence


def build_support_datasets(csv_path, history_steps=72, pred_steps=36,
                           start_date='2024-09-26', end_date='2025-06-19',
                           val_ratio=0.15, test_ratio=0.15,
                           resample_freq='2h',
                           use_cyclical=True, use_dwt=True, use_new_features=False,
                           extra_features=None,
                           normalization='zscore',
                           use_dtw=False, dtw_window=24, dtw_cache_dir=None,
                           interpolation='ffill',
                           filter_segments=False,
                           max_gap_steps=3,
                           min_segment_steps=72,
                           add_confidence_feature=False,
                           split_mode='legacy',
                           split_gap=84):
    """
    从原始综采CSV构建按站时序数据集 (2h频率) - 增强版

    参数:
        csv_path: CSV路径
        history_steps: 历史窗口长度 (2h步数, 72=6天)
        pred_steps: 预测步数 (2h步数, 36=3天)
        start_date, end_date: 时间范围
        val_ratio, test_ratio: 验证/测试比例
        resample_freq: 重采样频率 ('2h')
        use_cyclical: 是否使用周期性特征
        use_dwt: 是否使用DWT特征
        normalization: 'zscore' | 'minmax_per_station'
        use_dtw: 是否使用DTW特征（相邻站时序相似性）
        dtw_window: DTW滑动窗口步数（默认24=48h）
        dtw_cache_dir: DTW缓存目录（None则不缓存）
        interpolation: 'ffill' | 'linear', 插值方式（默认ffill保持向后兼容）
        filter_segments: bool, 是否只用有效连续段
        max_gap_steps: int, 有效段内允许的最大连续缺失步数（3步=6h）
        min_segment_steps: int, 最短有效段长度（72步=6天）
        add_confidence_feature: bool, 是否添加数据可信度特征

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

    # 过滤时间范围
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date) + pd.Timedelta(hours=23, minutes=59)
    df = df[(df['时间'] >= start) & (df['时间'] <= end)].copy()

    stations = sorted(df['站号'].unique())
    station_to_idx = {s: i for i, s in enumerate(stations)}
    num_stations = len(stations)

    print(f"[支架数据集-增强版] 站数: {num_stations}, 时间: {start_date} ~ {end_date}")
    print(f"  原始记录: {len(df)}, history={history_steps}步({history_steps*2}h), pred={pred_steps}步({pred_steps*2}h)")
    print(f"  增强特征: 周期性={use_cyclical}, DWT={use_dwt}, DTW={use_dtw}")
    print(f"  归一化: {normalization}")
    print(f"  数据质量: interpolation={interpolation}, filter_segments={filter_segments}, confidence={add_confidence_feature}")

    # === 2. 按站构建均匀2h时间序列 ===
    full_index = pd.date_range(start, end, freq=resample_freq)

    all_features = []
    all_targets = []
    all_station_ids = []
    all_valid_masks = []
    samples_per_station_list = []

    # 检测新特征列
    new_feature_cols = []
    if use_new_features:
        possible_cols = ['Ko_mean_station', 'Ko_std_station', 'days_since_weighting', 'weighting_cycle_ratio',
                        'P_stable', 'P_accumulation', 'P_adjustment',
                        '推进速度', '推进加速度', '推进速度_7d均值', '推进速度_7d标准差']
        new_feature_cols = [c for c in possible_cols if c in df.columns]

    # === DTW预计算（站循环之前） ===
    dtw_feats_all = None
    if use_dtw:
        # 第一遍：提取各站resistance
        station_resistance = {}
        for station in stations:
            sdf_tmp = df[df['站号'] == station][['时间', '支架阻力']].copy()
            sdf_tmp = sdf_tmp.set_index('时间').sort_index()
            sdf_tmp = sdf_tmp.reindex(full_index).ffill().bfill()
            station_resistance[station] = sdf_tmp['支架阻力'].values.astype(np.float32)

        T_total_dtw = len(full_index)

        # 检查缓存
        cache_path = None
        if dtw_cache_dir is not None:
            Path(dtw_cache_dir).mkdir(parents=True, exist_ok=True)
            cache_path = get_dtw_cache_path(stations, dtw_window, T_total_dtw, dtw_cache_dir)
            if cache_path.exists():
                print(f"  DTW: 加载缓存 {cache_path}")
                with open(cache_path, 'rb') as f:
                    dtw_feats_all = pickle.load(f)

        if dtw_feats_all is None:
            print(f"  DTW: 计算中 (window={dtw_window}, {num_stations}站)...")
            dtw_feats_all = compute_station_dtw_features(station_resistance, stations, dtw_window)
            if cache_path is not None:
                with open(cache_path, 'wb') as f:
                    pickle.dump(dtw_feats_all, f)
                print(f"  DTW: 已缓存到 {cache_path}")

    # === 数据覆盖率预计算（站循环之前） ===
    station_coverage_info = {}
    if interpolation == 'linear' or filter_segments or add_confidence_feature:
        print(f"  数据覆盖率分析:")
        for station in stations:
            raw_times = df[df['站号'] == station]['时间'].values
            has_real = compute_data_coverage(raw_times, full_index, tolerance_hours=1.0)
            coverage = has_real.mean() * 100
            valid_segs = find_valid_segments(has_real, max_gap=max_gap_steps, min_length=min_segment_steps)
            seg_total = sum(e - s for s, e in valid_segs)
            station_coverage_info[station] = {
                'has_real_data': has_real,
                'valid_segments': valid_segs,
                'coverage': coverage,
                'seg_total_steps': seg_total,
            }
            print(f"    站{station}: 覆盖率={coverage:.1f}%, 有效段={len(valid_segs)}个, 有效步数={seg_total}/{len(full_index)}")

    for station in stations:
        base_cols = ['时间', '支架阻力', '进尺'] + new_feature_cols
        sdf = df[df['站号'] == station][base_cols].copy()
        sdf = sdf.set_index('时间').sort_index()

        # 重采样到均匀2h网格
        if interpolation == 'linear' and station in station_coverage_info:
            has_real = station_coverage_info[station]['has_real_data']
            sdf, confidence = interpolate_with_mask(sdf, full_index, has_real, max_interp_gap=max_gap_steps)
        else:
            sdf = sdf.reindex(full_index).ffill().bfill()
            confidence = None

        resistance = sdf['支架阻力'].values.astype(np.float32)
        advance = sdf['进尺'].values.astype(np.float32)
        T_total = len(resistance)

        # === 基础特征工程 ===
        # 滚动统计
        roll_12h = pd.Series(resistance).rolling(6, min_periods=1).mean().values.astype(np.float32)
        roll_3d = pd.Series(resistance).rolling(36, min_periods=1).mean().values.astype(np.float32)
        diff1 = np.concatenate([[0], np.diff(resistance)]).astype(np.float32)
        roll_std = pd.Series(resistance).rolling(6, min_periods=1).std().fillna(0).values.astype(np.float32)

        # Lag特征 (避免数据泄露: 只用历史)
        lag_1d = np.concatenate([np.zeros(12), resistance[:-12]]).astype(np.float32)  # 1天前
        lag_3d = np.concatenate([np.zeros(36), resistance[:-36]]).astype(np.float32)  # 3天前
        lag_7d = np.concatenate([np.zeros(84), resistance[:-84]]).astype(np.float32)  # 7天前

        feature_list = [resistance, advance, roll_12h, roll_3d, diff1, roll_std, lag_1d, lag_3d, lag_7d]
        feature_names = ['resistance', 'advance', 'roll_12h', 'roll_3d', 'diff1', 'roll_std', 'lag_1d', 'lag_3d', 'lag_7d']

        # === 新特征 (K_o/HMM/推进速度) ===
        if use_new_features and new_feature_cols:
            for col in new_feature_cols:
                feat_vals = sdf[col].fillna(0).values.astype(np.float32)
                feature_list.append(feat_vals[:, None] if feat_vals.ndim == 1 else feat_vals)
                feature_names.append(col)

        # === 周期性特征 ===
        if use_cyclical:
            cyclical_feats = add_cyclical_features(full_index)
            feature_list.append(cyclical_feats)
            feature_names.extend(['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos'])

        # === DWT特征 ===
        if use_dwt:
            try:
                dwt_feats = add_dwt_features(resistance, wavelet='db4', level=2)
                feature_list.append(dwt_feats)
                feature_names.extend(['dwt_approx', 'dwt_detail1', 'dwt_detail2'])
            except Exception as e:
                print(f"  警告: 站{station} DWT特征提取失败: {e}")

        # === DTW特征 ===
        if use_dtw and dtw_feats_all is not None:
            dtw_feat = dtw_feats_all[station]  # [T, 3]
            feature_list.append(dtw_feat)
            feature_names.extend(['dtw_left', 'dtw_right', 'dtw_best_corr'])

        # === 数据可信度特征 ===
        if add_confidence_feature and confidence is not None:
            feature_list.append(confidence)
            feature_names.append('data_confidence')

        # 堆叠特征
        feat_matrix = np.concatenate([f if f.ndim == 2 else f[:, None] for f in feature_list], axis=-1)

        # === 计算有效mask (过滤方差为0的点) ===
        valid_mask = compute_valid_mask(resistance, history_steps, pred_steps, window_size=6)

        # === 滑窗 ===
        sid = station_to_idx[station]

        # 拼接额外特征 (HMM/Markov/Ko)
        if extra_features is not None and sid in extra_features:
            extra = extra_features[sid]
            if extra.shape[0] == feat_matrix.shape[0]:
                feat_matrix = np.concatenate([feat_matrix, extra], axis=-1)

        n_samples = 0
        if filter_segments and station in station_coverage_info:
            # 有效段内滑窗：只在真实数据密集的连续段内生成样本
            segments = station_coverage_info[station]['valid_segments']
            for seg_start, seg_end in segments:
                for t in range(max(seg_start + history_steps, history_steps), min(seg_end, T_total) - pred_steps + 1):
                    # 确保历史窗口完全在有效段内
                    if t - history_steps >= seg_start:
                        x = feat_matrix[t - history_steps: t]
                        y = resistance[t: t + pred_steps]
                        # valid_mask需要重新计算对应位置
                        mask_row = np.ones(pred_steps, dtype=bool)
                        for i in range(pred_steps):
                            idx = t + i
                            s = max(0, idx - 3)
                            e = min(T_total, idx + 4)
                            if np.var(resistance[s:e]) < 1e-6:
                                mask_row[i] = False
                        all_features.append(x)
                        all_targets.append(y)
                        all_station_ids.append(sid)
                        all_valid_masks.append(mask_row)
                        n_samples += 1
        else:
            # 原逻辑不变
            for t in range(history_steps, T_total - pred_steps + 1):
                x = feat_matrix[t - history_steps: t]       # [history_steps, F]
                y = resistance[t: t + pred_steps]            # [pred_steps]
                mask = valid_mask[n_samples]                 # [pred_steps]

                all_features.append(x)
                all_targets.append(y)
                all_station_ids.append(sid)
                all_valid_masks.append(mask)
                n_samples += 1

        samples_per_station_list.append(n_samples)

    all_features = np.array(all_features, dtype=np.float32)
    all_targets = np.array(all_targets, dtype=np.float32)
    all_station_ids = np.array(all_station_ids, dtype=np.int64)
    all_valid_masks = np.array(all_valid_masks, dtype=bool)

    N = len(all_features)
    num_features = all_features.shape[-1]
    min_samples = min(samples_per_station_list)

    print(f"  每站样本数: {min_samples}~{max(samples_per_station_list)}, 总样本: {N}, 特征数: {num_features}")
    print(f"  有效预测点比例: {all_valid_masks.mean()*100:.1f}%")

    # === 3. 按时间顺序切分 ===
    train_idx, val_idx, test_idx = [], [], []
    offset = 0

    if split_mode == 'temporal':
        # 60/20/20 时间切分，站间各自切分，含 gap 隔离
        print(f"  切分模式: temporal (gap={split_gap} steps = {split_gap*2}h)")
        for s_idx, n_s in enumerate(samples_per_station_list):
            usable = n_s - 2 * split_gap
            if usable <= 0:
                print(f"  警告: 站{s_idx} 样本数{n_s}不足以切分(需>{2*split_gap}), 跳过gap")
                n_tr = int(n_s * 0.6)
                n_val = int(n_s * 0.2)
                n_test = n_s - n_tr - n_val
                train_idx.extend(range(offset, offset + n_tr))
                val_idx.extend(range(offset + n_tr, offset + n_tr + n_val))
                test_idx.extend(range(offset + n_tr + n_val, offset + n_s))
            else:
                n_tr = int(usable * 0.6)
                n_val = int(usable * 0.2)
                n_test = usable - n_tr - n_val
                train_idx.extend(range(offset, offset + n_tr))
                # skip gap
                val_start = offset + n_tr + split_gap
                val_idx.extend(range(val_start, val_start + n_val))
                # skip gap
                test_start = val_start + n_val + split_gap
                test_idx.extend(range(test_start, test_start + n_test))
            offset += n_s
    else:
        # legacy: 每站末尾300样本做测试集，其余按比例分训练/验证
        test_per_station = 300
        for s_idx, n_s in enumerate(samples_per_station_list):
            n_test = min(test_per_station, n_s)
            n_remain = n_s - n_test
            n_val = int(n_remain * val_ratio / (1 - test_ratio))
            n_tr = n_remain - n_val
            train_idx.extend(range(offset, offset + n_tr))
            val_idx.extend(range(offset + n_tr, offset + n_tr + n_val))
            test_idx.extend(range(offset + n_tr + n_val, offset + n_s))
            offset += n_s

    train_idx = np.array(train_idx)
    val_idx = np.array(val_idx)
    test_idx = np.array(test_idx)

    # === 4. 归一化 ===
    # 特征归一化（始终用zscore，与归一化模式无关）
    train_feats = all_features[train_idx]
    feat_mean = train_feats.reshape(-1, num_features).mean(axis=0)
    feat_std = train_feats.reshape(-1, num_features).std(axis=0)
    feat_std[feat_std < 1e-8] = 1.0

    all_features = (all_features - feat_mean) / feat_std

    # 目标归一化：按模式分支
    target_mean = 0.0
    target_std = 1.0
    target_min_per_station = {}
    target_max_per_station = {}

    if normalization == 'minmax_per_station':
        # 分站MinMax：从训练样本计算每站的min/max
        train_sids = all_station_ids[train_idx]
        train_targets = all_targets[train_idx]
        for sid in range(num_stations):
            mask = train_sids == sid
            if mask.sum() > 0:
                t_min = float(train_targets[mask].min())
                t_max = float(train_targets[mask].max())
            else:
                t_min, t_max = 0.0, 1.0
            if t_max - t_min < 1e-8:
                t_max = t_min + 1.0
            target_min_per_station[sid] = t_min
            target_max_per_station[sid] = t_max

        # 逐站归一化到 [0, 1]
        for sid in range(num_stations):
            mask = all_station_ids == sid
            t_min = target_min_per_station[sid]
            t_max = target_max_per_station[sid]
            all_targets[mask] = (all_targets[mask] - t_min) / (t_max - t_min)

        print(f"  归一化: minmax_per_station, {num_stations}站各自min/max")
    else:
        # 全局zscore
        target_mean = float(all_targets[train_idx].mean())
        target_std = float(all_targets[train_idx].std())
        if target_std < 1e-8:
            target_std = 1.0
        all_targets = (all_targets - target_mean) / target_std
        print(f"  目标归一化(zscore): mean={target_mean:.4f} MPa, std={target_std:.4f} MPa")

    print(f"  特征归一化: feat_mean shape={feat_mean.shape}, feat_std shape={feat_std.shape}")
    print(f"  切分: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # === 5. 构建 Dataset ===
    train_ds = SupportStationDataset(all_features[train_idx], all_targets[train_idx],
                                     all_station_ids[train_idx], all_valid_masks[train_idx])
    val_ds = SupportStationDataset(all_features[val_idx], all_targets[val_idx],
                                   all_station_ids[val_idx], all_valid_masks[val_idx])
    test_ds = SupportStationDataset(all_features[test_idx], all_targets[test_idx],
                                    all_station_ids[test_idx], all_valid_masks[test_idx])

    meta = {
        'num_stations': num_stations,
        'num_support_features': num_features,
        'feature_names': feature_names,
        'feat_mean': feat_mean,
        'feat_std': feat_std,
        'target_mean': target_mean,
        'target_std': target_std,
        'target_min_per_station': target_min_per_station,
        'target_max_per_station': target_max_per_station,
        'normalization': normalization,
        'history_steps': history_steps,
        'pred_steps': pred_steps,
        'resample_freq': resample_freq,
        'stations': stations,
        'station_to_idx': station_to_idx,
        'samples_per_station': samples_per_station_list,
        'use_cyclical': use_cyclical,
        'use_dwt': use_dwt,
        'use_dtw': use_dtw,
        'interpolation': interpolation,
        'filter_segments': filter_segments,
        'add_confidence_feature': add_confidence_feature,
        'split_mode': split_mode,
        'split_gap': split_gap,
        'station_coverage': {str(s): {'coverage': info['coverage'], 'n_segments': len(info['valid_segments']),
                                       'valid_steps': info['seg_total_steps']}
                             for s, info in station_coverage_info.items()} if station_coverage_info else {},
    }

    return train_ds, val_ds, test_ds, meta
