import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import joblib
import os
import scipy.sparse as sp

# --- 支架特征工程 ---
try:
    from support_feature_engineering import engineer_support_features
    SUPPORT_FE_AVAILABLE = True
except ImportError:
    SUPPORT_FE_AVAILABLE = False

# --- 数据集定义 ---

class SequenceDataset(Dataset):
    """
    为时序模型 (Transformer, LSTM, etc.) 创建样本。
    此版本使用由 preprocess.py 预先生成的序列数据，并包含动态权重。
    支持特征消融实验、支架特征工程、增强特征和多任务标签。
    """
    def __init__(self, X, y, weights, feature_ablation_config=None, support_fe_config=None, num_features=3,
                 y_high_energy=None, y_support_risk=None, y_support_future=None,
                 y_he_global=None, y_he_regional=None, dist_to_face=None, window_ids=None,
                 event_features=None, regional_event_features=None,
                 kde_grid_patches=None, kde_patch_window_map=None,
                 lightweight_feat=None, lightweight_window_map=None):
        """
        初始化数据集。
        参数:
            X (np.array): 特征数据，形状为 (样本数, 时间步长, 特征数)
            y (np.array): 目标数据，形状为 (样本数, 1)
            weights (np.array): 每个样本的动态权重，形状为 (样本数, 权重数)
            feature_ablation_config (dict): 特征消融配置，包含 use_micro, use_support, use_rock
            support_fe_config (dict): 支架特征工程配置
            num_features (int): 特征数量（基础3个或增强后更多）
            y_high_energy (np.array): 高能微震事件标签 (样本数, 1)，可选
            y_support_risk (np.array): 高支架阻力风险标签 (样本数, 1)，可选
            y_support_future (np.array): 支架阻力多步回归目标 (样本数, pred_days)，可选 (v21)
            y_he_global (np.array): 全局高能事件标签 (样本数, 1)，可选
            y_he_regional (np.array): 区域高能事件标签 (样本数, n_regions)，可选
            window_ids (np.array): 窗口ID (样本数,)，用于per-window评估，可选
        """
        if not all(isinstance(arr, np.ndarray) for arr in [X, y, weights]):
            raise TypeError("输入数据必须是Numpy数组。")

        if not (X.shape[0] == y.shape[0] == weights.shape[0]):
            raise ValueError(f"特征、目标和权重的样本数必须一致。")

        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()
        self.weights = torch.from_numpy(weights).float()

        # 多任务标签
        self.y_high_energy = torch.from_numpy(y_high_energy).float() if y_high_energy is not None else None
        self.y_support_risk = torch.from_numpy(y_support_risk).float() if y_support_risk is not None else None
        self.y_support_future = torch.from_numpy(y_support_future).float() if y_support_future is not None else None
        self.y_he_global = torch.from_numpy(y_he_global).float() if y_he_global is not None else None
        self.y_he_regional = torch.from_numpy(y_he_regional).float() if y_he_regional is not None else None
        self.dist_to_face = torch.from_numpy(dist_to_face).float() if dist_to_face is not None else None
        self.window_ids = torch.from_numpy(window_ids).long() if window_ids is not None else None
        self.event_features = torch.from_numpy(event_features).float() if event_features is not None else None
        self.regional_event_features = torch.from_numpy(regional_event_features).float() if regional_event_features is not None else None
        # KDE网格patch: per-window存储, 通过window_id索引
        # kde_grid_patches: [n_windows, T, H_crop, W] float32
        # kde_patch_window_map: 将window_id映射到patches数组的索引
        self.kde_grid_patches = torch.from_numpy(kde_grid_patches).float() if kde_grid_patches is not None else None
        self.kde_patch_window_map = kde_patch_window_map  # dict: {window_id: patch_index}
        # 轻量级多模态特征: per-window存储, 通过window_id索引
        # lightweight_feat: [n_windows, T, 2] float32 (pressure_change_rate, advance_change_rate)
        # lightweight_window_map: 将window_id映射到lightweight_feat数组的索引
        self.lightweight_feat = torch.from_numpy(lightweight_feat).float() if lightweight_feat is not None else None
        self.lightweight_window_map = lightweight_window_map  # dict: {window_id: feat_index}
        self.num_features = num_features

        # 特征映射，基础特征顺序: ['岩层厚度', '支架阻力', '微震能量密度']
        # 增强特征顺序: ['岩层厚度', '支架阻力', '微震能量密度', 'support_roll7', 'high_kde_area', 'sin_period', 'cos_period']
        self.feature_map = {'rock': 0, 'support': 1, 'micro': 2}
        if num_features > 3:
            # 增强特征索引
            self.feature_map['support_roll7'] = 3
            if num_features > 4:
                self.feature_map['high_kde_area'] = 4
            if num_features > 5:
                self.feature_map['sin_period'] = 5
            if num_features > 6:
                self.feature_map['cos_period'] = 6

        # 特征消融配置
        self.feature_ablation = feature_ablation_config or {}
        self.use_micro = self.feature_ablation.get('use_micro', True)
        self.use_support = self.feature_ablation.get('use_support', True)
        self.use_rock = self.feature_ablation.get('use_rock', True)

        # 支架特征工程配置
        self.support_fe_config = support_fe_config
        self.use_support_fe = support_fe_config is not None and support_fe_config.get('enabled', False)

        # 预计算支架工程特征（如果启用）
        self.support_engineered = None
        self.support_fe_names = None
        if self.use_support_fe and SUPPORT_FE_AVAILABLE:
            self._precompute_support_features(X)

    def _precompute_support_features(self, X):
        """预计算所有样本的支架工程特征"""
        from support_feature_engineering import engineer_support_features

        support_idx = self.feature_map['support']
        support_data = X[:, :, support_idx]  # [samples, time_steps]

        # 获取特征工程配置
        fe_config = {
            'lags': self.support_fe_config.get('lags', [1, 2]),
            'rolling_windows': self.support_fe_config.get('rolling_windows', [3]),
            'diff_orders': self.support_fe_config.get('diff_orders', [1]),
            'trend_window': self.support_fe_config.get('trend_window', 3)
        }

        # 处理所有样本
        engineered_list = []
        for i in range(len(support_data)):
            features, names = engineer_support_features(support_data[i], fe_config)
            engineered_list.append(features)
            if self.support_fe_names is None:
                self.support_fe_names = names

        self.support_engineered = torch.from_numpy(np.stack(engineered_list)).float()
        print(f"[支架特征工程] 预计算完成: {self.support_engineered.shape}, 特征: {len(self.support_fe_names)}")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        sample_x = self.X[idx]  # Shape: [time_steps, num_features]

        micro_history = sample_x[:, self.feature_map['micro']]
        support_history = sample_x[:, self.feature_map['support']]
        rock_thickness = sample_x[-1, self.feature_map['rock']].unsqueeze(0)
        target_val = self.y[idx]
        weights = self.weights[idx]

        # 应用特征掩码（零化禁用特征）
        if not self.use_micro:
            micro_history = torch.zeros_like(micro_history)
        if not self.use_support:
            support_history = torch.zeros_like(support_history)
        if not self.use_rock:
            rock_thickness = torch.zeros_like(rock_thickness)

        result = {
            'micro_history': micro_history,
            'support_history': support_history,
            'rock_thickness': rock_thickness,
            'weights': weights,
            'target': target_val
        }

        # 添加增强特征（如果存在）
        if self.num_features > 3:
            # 7天滚动支架均值
            if 'support_roll7' in self.feature_map:
                result['support_roll7'] = sample_x[:, self.feature_map['support_roll7']]
            # 高KDE面积
            if 'high_kde_area' in self.feature_map:
                result['high_kde_area'] = sample_x[:, self.feature_map['high_kde_area']]
            # 周期特征
            if 'sin_period' in self.feature_map:
                result['sin_period'] = sample_x[:, self.feature_map['sin_period']]
            if 'cos_period' in self.feature_map:
                result['cos_period'] = sample_x[:, self.feature_map['cos_period']]

        # 添加支架工程特征（如果启用）
        if self.use_support_fe and self.support_engineered is not None:
            result['support_engineered'] = self.support_engineered[idx]

        # 多任务标签
        if self.y_high_energy is not None:
            result['target_high_energy'] = self.y_high_energy[idx]
        if self.y_support_risk is not None:
            result['target_support_risk'] = self.y_support_risk[idx]
        if self.y_support_future is not None:
            result['target_support_pred'] = self.y_support_future[idx]
        if self.y_he_global is not None:
            result['target_he_global'] = self.y_he_global[idx]
        if self.y_he_regional is not None:
            result['target_he_regional'] = self.y_he_regional[idx]
        if self.dist_to_face is not None:
            result['dist_to_face'] = self.dist_to_face[idx]
        if self.window_ids is not None:
            result['window_id'] = self.window_ids[idx]
        if self.event_features is not None:
            result['event_features'] = self.event_features[idx]
        if self.regional_event_features is not None:
            result['regional_event_features'] = self.regional_event_features[idx]
        if self.kde_grid_patches is not None and self.window_ids is not None and self.kde_patch_window_map is not None:
            wid = int(self.window_ids[idx].item())
            patch_idx = self.kde_patch_window_map.get(wid)
            if patch_idx is not None:
                result['kde_grid_patch'] = self.kde_grid_patches[patch_idx]  # [T, H_crop, W]
        if self.lightweight_feat is not None and self.window_ids is not None and self.lightweight_window_map is not None:
            wid = int(self.window_ids[idx].item())
            feat_idx = self.lightweight_window_map.get(wid)
            if feat_idx is not None:
                result['lightweight_feat'] = self.lightweight_feat[feat_idx]  # [T, 2]

        return result

class STGCNDataset(Dataset):
    """为STGCN模型准备数据的数据集类"""
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return {'features': self.X[idx], 'target': self.y[idx]}

# --- 主数据加载函数 ---

def create_dataloaders(config, processed_data_path, run_dir):
    """
    加载预处理数据并为指定的模型类型创建PyTorch DataLoader。
    """
    print("\n--- 创建数据加载器 ---")
    
    # 1. 加载预处理后的数据
    data_path = os.path.join(processed_data_path, 'data.joblib')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"预处理数据文件未找到: {data_path}。请确保 preprocess.py 已正确生成此文件。")
        
    data = joblib.load(data_path)
    (X_train, y_train) = data['train']
    (X_val, y_val) = data['val']
    (X_test, y_test) = data['test']
    
    # --- 核心修改：同时加载验证集和测试集的索引 ---
    # 使用 .get() 方法可以安全地加载，即使旧的 data.joblib 文件中没有 val_indices
    val_indices = data.get('val_indices', []) 
    test_indices = data.get('test_indices', [])
    
    # 加载动态权重
    try:
        weights_train = data['weights_train']
        weights_val = data['weights_val']
        weights_test = data['weights_test']
        print("成功加载动态权重数据。")
    except KeyError:
        print("\n[警告] 未在 data.joblib 中找到预计算的动态权重，将使用默认值。")
        weights_train = np.ones((X_train.shape[0], 3), dtype=np.float32)
        weights_val = np.ones((X_val.shape[0], 3), dtype=np.float32)
        weights_test = np.ones((X_test.shape[0], 3), dtype=np.float32)

    print(f"从 {data_path} 加载数据。")
    print(f"训练集: {X_train.shape[0]} 样本, 验证集: {X_val.shape[0]} 样本, 测试集: {X_test.shape[0]} 样本")

    model_type = config['model_type']
    # 微调场景下可独立设定 batch_size
    ft_cfg = config.get('finetune_params', {}) if config.get('finetune', False) else {}
    batch_size = ft_cfg.get('batch_size', config['batch_size'])

    # 为XGBoost准备扁平化数据
    if model_type == 'xgboost':
        print("为 XGBoost 准备扁平化数据...")
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_val_flat = X_val.reshape(X_val.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)

        # XGBoost 基线默认仅支持单输出；若为多步标签，先退化为预测第 1 步
        if isinstance(y_train, np.ndarray) and y_train.ndim == 2 and y_train.shape[1] > 1:
            print(f"[警告] 检测到多步目标 y.shape={y_train.shape}，XGBoost 将仅训练/评估 step1 (第 1 天) 目标作为基线。")
            y_train_use = y_train[:, 0]
            y_val_use = y_val[:, 0]
            y_test_use = y_test[:, 0]
        else:
            y_train_use = y_train.ravel()
            y_val_use = y_val.ravel()
            y_test_use = y_test.ravel()
        
        # --- 修改：同时返回 val_indices 和 test_indices ---
        return (X_train_flat, y_train_use, X_val_flat, y_val_use, X_test_flat, y_test_use), val_indices, test_indices

    # 为PyTorch模型创建数据集
    if model_type == 'stgnn':
        train_dataset = STGCNDataset(X_train, y_train)
        val_dataset = STGCNDataset(X_val, y_val)
        test_dataset = STGCNDataset(X_test, y_test)
    else: # 处理 LSTM, Transformer 等其他序列模型
        # 提取特征消融配置
        feature_ablation_config = config.get('feature_ablation', {})
        if feature_ablation_config.get('enabled', False):
            print(f"[特征消融] use_micro={feature_ablation_config.get('use_micro', True)}, "
                  f"use_support={feature_ablation_config.get('use_support', True)}, "
                  f"use_rock={feature_ablation_config.get('use_rock', True)}")
        else:
            feature_ablation_config = None

        # 提取支架特征工程配置
        support_fe_config = config.get('support_feature_engineering', {})
        if support_fe_config.get('enabled', False):
            print(f"[支架特征工程] 已启用")
        else:
            support_fe_config = None

        # 获取特征数量（从meta中读取，支持增强特征）
        meta = data.get('meta', {})
        num_features = meta.get('num_features', X_train.shape[-1] if X_train.ndim > 2 else 3)
        feature_names = meta.get('feature_names', ['rock_thickness', 'support', 'micro_kde'])
        use_enhanced = meta.get('use_enhanced_features', False)

        if use_enhanced:
            print(f"[增强特征] 特征数量: {num_features}, 特征列表: {feature_names}")

        train_dataset = SequenceDataset(X_train, y_train, weights_train, feature_ablation_config, support_fe_config, num_features)
        val_dataset = SequenceDataset(X_val, y_val, weights_val, feature_ablation_config, support_fe_config, num_features)
        test_dataset = SequenceDataset(X_test, y_test, weights_test, feature_ablation_config, support_fe_config, num_features)

    # 为所有PyTorch模型创建 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print("数据加载器创建完成。")
    # --- 修改：同时返回 val_indices 和 test_indices ---
    return (train_loader, val_loader, test_loader), val_indices, test_indices