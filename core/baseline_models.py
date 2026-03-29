"""
基线模型定义
============
用于对比实验的各种基线模型架构
"""

import torch
import torch.nn as nn
import math


# ============================================================================
# 微震任务基线模型
# ============================================================================

class LSTM_Micro(nn.Module):
    """LSTM 基线模型 - 微震任务"""
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )

        # KDE 回归头
        self.kde_head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

        # 高能事件分类头
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, micro_history, **kwargs):
        # micro_history: [B, T] or [B, T, 1]
        if micro_history.dim() == 2:
            micro_history = micro_history.unsqueeze(-1)

        # LSTM
        lstm_out, _ = self.lstm(micro_history)  # [B, T, H]
        last_hidden = lstm_out[:, -1, :]  # [B, H]

        # 预测
        kde_pred = self.kde_head(last_hidden)  # [B, 1]
        he_pred = self.classification_head(last_hidden)  # [B, 1]

        return {
            'main': kde_pred,
            'high_energy': he_pred
        }, {}


class GRU_Micro(nn.Module):
    """GRU 基线模型 - 微震任务"""
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )

        # KDE 回归头
        self.kde_head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

        # 高能事件分类头
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, micro_history, **kwargs):
        if micro_history.dim() == 2:
            micro_history = micro_history.unsqueeze(-1)

        gru_out, _ = self.gru(micro_history)
        last_hidden = gru_out[:, -1, :]

        kde_pred = self.kde_head(last_hidden)
        he_pred = self.classification_head(last_hidden)

        return {
            'main': kde_pred,
            'high_energy': he_pred
        }, {}


class Transformer_Micro(nn.Module):
    """标准 Transformer 基线模型 - 微震任务"""
    def __init__(self, d_model=64, nhead=4, num_layers=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        # 输入投影
        self.input_proj = nn.Linear(1, d_model)

        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, max_len=100)

        # Transformer 编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        # KDE 回归头
        self.kde_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

        # 高能事件分类头
        self.classification_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, micro_history, **kwargs):
        if micro_history.dim() == 2:
            micro_history = micro_history.unsqueeze(-1)

        # 输入投影
        x = self.input_proj(micro_history)  # [B, T, D]

        # 位置编码
        x = self.pos_encoder(x)

        # Transformer
        x = self.transformer(x)  # [B, T, D]

        # 使用最后一个时间步
        last_hidden = x[:, -1, :]  # [B, D]

        kde_pred = self.kde_head(last_hidden)
        he_pred = self.classification_head(last_hidden)

        return {
            'main': kde_pred,
            'high_energy': he_pred
        }, {}


# ============================================================================
# 支架任务基线模型
# ============================================================================

class LSTM_Support(nn.Module):
    """LSTM 基线模型 - 支架任务"""
    def __init__(self, input_size=23, hidden_size=64, num_layers=2,
                 num_stations=16, dropout=0.1):
        super().__init__()

        # 站号嵌入
        self.station_embedding = nn.Embedding(num_stations, 32)

        # LSTM
        self.lstm = nn.LSTM(
            input_size + 32, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )

        # 预测头
        self.pred_head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, support_features, station_id, **kwargs):
        # 站号嵌入
        sta_emb = self.station_embedding(station_id)  # [B, 32]
        sta_emb = sta_emb.unsqueeze(1).expand(-1, support_features.size(1), -1)  # [B, T, 32]

        # 拼接特征
        x = torch.cat([support_features, sta_emb], dim=-1)  # [B, T, F+32]

        # LSTM
        lstm_out, _ = self.lstm(x)  # [B, T, H]

        # 预测
        pred = self.pred_head(lstm_out[:, -1, :])  # [B, 1]

        return {'support_pred': pred}, {}


class GRU_Support(nn.Module):
    """GRU 基线模型 - 支架任务"""
    def __init__(self, input_size=23, hidden_size=64, num_layers=2,
                 num_stations=16, dropout=0.1):
        super().__init__()

        self.station_embedding = nn.Embedding(num_stations, 32)

        self.gru = nn.GRU(
            input_size + 32, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )

        self.pred_head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, support_features, station_id, **kwargs):
        sta_emb = self.station_embedding(station_id)
        sta_emb = sta_emb.unsqueeze(1).expand(-1, support_features.size(1), -1)

        x = torch.cat([support_features, sta_emb], dim=-1)

        gru_out, _ = self.gru(x)

        pred = self.pred_head(gru_out[:, -1, :])

        return {'support_pred': pred}, {}


class Transformer_Support(nn.Module):
    """标准 Transformer 基线模型 - 支架任务"""
    def __init__(self, input_size=23, d_model=64, nhead=4, num_layers=3,
                 num_stations=16, dropout=0.1):
        super().__init__()

        # 站号嵌入
        self.station_embedding = nn.Embedding(num_stations, d_model)

        # 输入投影
        self.input_proj = nn.Linear(input_size, d_model)

        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, max_len=100)

        # Transformer 编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        # 预测头
        self.pred_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, support_features, station_id, **kwargs):
        # 输入投影
        x = self.input_proj(support_features)  # [B, T, D]

        # 站号嵌入
        sta_emb = self.station_embedding(station_id)  # [B, D]
        x = x + sta_emb.unsqueeze(1)

        # 位置编码
        x = self.pos_encoder(x)

        # Transformer
        x = self.transformer(x)  # [B, T, D]

        # 预测
        pred = self.pred_head(x[:, -1, :])  # [B, 1]

        return {'support_pred': pred}, {}


# ============================================================================
# 辅助模块
# ============================================================================

class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


# ============================================================================
# 模型工厂
# ============================================================================

def create_baseline_model(model_type, task, **kwargs):
    """
    创建基线模型

    Args:
        model_type: 'lstm', 'gru', 'transformer'
        task: 'micro', 'support'
        **kwargs: 模型参数
    """
    if task == 'micro':
        if model_type == 'lstm':
            return LSTM_Micro(**kwargs)
        elif model_type == 'gru':
            return GRU_Micro(**kwargs)
        elif model_type == 'transformer':
            return Transformer_Micro(**kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    elif task == 'support':
        if model_type == 'lstm':
            return LSTM_Support(**kwargs)
        elif model_type == 'gru':
            return GRU_Support(**kwargs)
        elif model_type == 'transformer':
            return Transformer_Support(**kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    else:
        raise ValueError(f"Unknown task: {task}")


# ============================================================================
# 测试
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("测试基线模型")
    print("="*80)

    # 测试微震模型
    print("\n测试微震任务模型:")
    for model_type in ['lstm', 'gru', 'transformer']:
        model = create_baseline_model(model_type, 'micro')
        x = torch.randn(32, 15)  # [B, T]
        out, _ = model(micro_history=x)
        print(f"  {model_type.upper()}: main={out['main'].shape}, high_energy={out['high_energy'].shape}")
        print(f"    参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 测试支架模型
    print("\n测试支架任务模型:")
    for model_type in ['lstm', 'gru', 'transformer']:
        model = create_baseline_model(model_type, 'support', input_size=23, num_stations=16)
        x = torch.randn(32, 72, 23)  # [B, T, F]
        sid = torch.randint(0, 16, (32,))  # [B]
        out, _ = model(support_features=x, station_id=sid)
        print(f"  {model_type.upper()}: support_pred={out['support_pred'].shape}")
        print(f"    参数量: {sum(p.numel() for p in model.parameters()):,}")

    print("\n" + "="*80)
    print("所有模型测试通过 ✓")
    print("="*80)
