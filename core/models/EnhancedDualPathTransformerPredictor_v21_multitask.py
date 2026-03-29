"""
EnhancedDualPathTransformerPredictor v21 - 真正的多任务多支路Transformer
========================================================================
v21 多支路架构：共享底层特征提取 + 任务特定编码器 + 交叉注意力

架构设计：
  1. 共享编码器：提取通用时序特征（可选）
  2. 任务特定编码器：
     - 微震路径：独立编码 → KDE回归 + 高能事件分类
     - 支架路径：GRU编码器 + 注意力池化 → 支架阻力多步回归
  3. 交叉注意力：两个任务之间的信息交互（可选）
  4. 独立任务头：各自的预测头

forward 支持条件分派：
  - 传入 micro_history → 执行微震路径
  - 传入 support_features + station_id → 执行支架路径
  - 同时传入两者 → 多任务学习（含交叉注意力）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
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


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


class CrossAttentionBlock(nn.Module):
    """交叉注意力：让两个任务互相学习"""
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value):
        """
        query: 当前任务的特征 [B, T_q, D]
        key_value: 另一个任务的特征 [B, T_kv, D]
        """
        attn_out, attn_weights = self.cross_attn(query, key_value, key_value)
        out = self.norm(query + self.dropout(attn_out))
        return out, attn_weights


# ============================================
# Informer Components for Support Path
# ============================================

class ProbSparseSelfAttention(nn.Module):
    """
    ProbSparse Self-Attention from Informer paper.
    Selects top-u queries based on sparsity measurement.
    """
    def __init__(self, d_model, nhead, dropout=0.1, factor=5):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_model // nhead
        self.factor = factor

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        """
        x: [B, L, D]
        Returns: [B, L, D]
        """
        B, L, D = x.shape

        # Project to Q, K, V
        Q = self.q_proj(x).view(B, L, self.nhead, self.d_k).transpose(1, 2)  # [B, H, L, d_k]
        K = self.k_proj(x).view(B, L, self.nhead, self.d_k).transpose(1, 2)
        V = self.v_proj(x).view(B, L, self.nhead, self.d_k).transpose(1, 2)

        # Compute sparsity measurement: M(q_i, K) = max_j(q_i * k_j / sqrt(d_k)) - mean_j(q_i * k_j / sqrt(d_k))
        # Sample U = factor * ln(L) keys for measurement
        U_part = self.factor * int(math.ceil(math.log(L)))
        U_part = min(U_part, L)

        # Random sample U_part keys for sparsity measurement
        if L > U_part:
            index_sample = torch.randint(0, L, (U_part,), device=x.device)
            K_sample = K[:, :, index_sample, :]  # [B, H, U_part, d_k]
        else:
            K_sample = K

        # Compute Q * K_sample
        Q_K_sample = torch.matmul(Q, K_sample.transpose(-2, -1)) / math.sqrt(self.d_k)  # [B, H, L, U_part]

        # Sparsity measurement: max - mean
        M = Q_K_sample.max(dim=-1)[0] - Q_K_sample.mean(dim=-1)  # [B, H, L]

        # Select top-u queries
        u = self.factor * int(math.ceil(math.log(L)))
        u = min(u, L)
        M_top, top_indices = M.topk(u, dim=-1)  # [B, H, u]

        # Gather top-u queries
        top_indices_expanded = top_indices.unsqueeze(-1).expand(-1, -1, -1, self.d_k)  # [B, H, u, d_k]
        Q_reduced = torch.gather(Q, 2, top_indices_expanded)  # [B, H, u, d_k]

        # Compute attention for top-u queries
        attn_scores = torch.matmul(Q_reduced, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # [B, H, u, L]

        if attn_mask is not None:
            attn_scores = attn_scores.masked_fill(attn_mask == 0, -1e9)

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, V)  # [B, H, u, d_k]

        # Scatter back to original positions
        output = torch.zeros(B, self.nhead, L, self.d_k, device=x.device, dtype=x.dtype)
        top_indices_expanded = top_indices.unsqueeze(-1).expand(-1, -1, -1, self.d_k)
        output.scatter_(2, top_indices_expanded, attn_output)

        # For non-selected queries, use V directly (identity mapping)
        mask = torch.ones(B, self.nhead, L, device=x.device, dtype=torch.bool)
        mask.scatter_(2, top_indices, False)
        output[mask] = V[mask]

        # Reshape and project
        output = output.transpose(1, 2).contiguous().view(B, L, D)
        output = self.out_proj(output)

        return output


class DistillingConv1d(nn.Module):
    """
    Distilling operation: 1D convolution with stride=2 to halve sequence length.
    """
    def __init__(self, d_model):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.norm = nn.LayerNorm(d_model)
        self.activation = nn.ELU()

    def forward(self, x):
        """
        x: [B, L, D]
        Returns: [B, L//2, D]
        """
        x = x.transpose(1, 2)  # [B, D, L]
        x = self.conv(x)  # [B, D, L//2]
        x = x.transpose(1, 2)  # [B, L//2, D]
        x = self.activation(x)
        x = self.norm(x)
        return x


class InformerEncoderLayer(nn.Module):
    """
    Informer Encoder Layer: ProbSparse Self-Attention + Distilling + FFN
    """
    def __init__(self, d_model, nhead, dropout=0.1, factor=5):
        super().__init__()
        self.self_attn = ProbSparseSelfAttention(d_model, nhead, dropout, factor)
        self.distilling = DistillingConv1d(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: [B, L, D]
        Returns: [B, L//2, D] (after distilling)
        """
        # Self-attention
        attn_out = self.self_attn(x)
        x = self.norm1(x + self.dropout(attn_out))

        # FFN
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        # Distilling (halve sequence length)
        x = self.distilling(x)

        return x


class InformerEncoder(nn.Module):
    """
    Informer Encoder: Stack of InformerEncoderLayers with distilling.
    Sequence length is halved at each layer.
    """
    def __init__(self, d_model, nhead, num_layers, dropout=0.1, factor=5):
        super().__init__()
        self.layers = nn.ModuleList([
            InformerEncoderLayer(d_model, nhead, dropout, factor)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        """
        x: [B, L, D]
        Returns: [B, L//(2^num_layers), D]
        """
        for layer in self.layers:
            x = layer(x)
        return x


class InformerDecoderLayer(nn.Module):
    """
    Informer Decoder Layer: Masked Self-Attention + Cross-Attention + FFN
    """
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, tgt_mask=None):
        """
        x: [B, L_tgt, D] - decoder input
        enc_output: [B, L_enc, D] - encoder output
        tgt_mask: causal mask for decoder self-attention
        Returns: [B, L_tgt, D]
        """
        # Masked self-attention
        attn_out, _ = self.self_attn(x, x, x, attn_mask=tgt_mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Cross-attention to encoder output
        cross_out, _ = self.cross_attn(x, enc_output, enc_output)
        x = self.norm2(x + self.dropout(cross_out))

        # FFN
        ffn_out = self.ffn(x)
        x = self.norm3(x + ffn_out)

        return x


class InformerDecoder(nn.Module):
    """
    Informer Decoder: Stack of InformerDecoderLayers.
    """
    def __init__(self, d_model, nhead, num_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            InformerDecoderLayer(d_model, nhead, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, enc_output, tgt_mask=None):
        """
        x: [B, L_tgt, D]
        enc_output: [B, L_enc, D]
        Returns: [B, L_tgt, D]
        """
        for layer in self.layers:
            x = layer(x, enc_output, tgt_mask)
        return x


# ============================================
# Main Model
# ============================================

class EnhancedDualPathTransformerPredictor_v21(nn.Module):
    """
    v21 多支路架构: 真正的多任务Transformer
    - 共享编码器（可选）：提取通用时序特征
    - 任务特定编码器：微震和支架各自的专用编码器
      - 支架路径使用GRU编码器 + 注意力池化
    - 交叉注意力（可选）：任务间信息交互
    - 独立任务头：各自的预测头
    """
    def __init__(self, time_steps=15, d_model=64, nhead=4, num_layers=3,
                 dropout=0.1, num_timesteps_output=1, pred_days=3,
                 num_support_features=5, num_stations=16,
                 support_d_model=32, support_nhead=2, support_num_layers=1,
                 support_dropout=0.2,
                 use_shared_encoder=False, shared_num_layers=1,
                 use_cross_attention=False,
                 informer_factor=5, informer_decoder_layers=2, label_len=36,
                 use_separate_he_encoder=False, he_split_layer=2, he_num_layers=2,
                 n_he_regions=0, n_event_features=0,
                 use_cnn_he=False, cnn_he_dim=48, cnn_he_gru_dim=96, cnn_he_dropout=0.2,
                 **kwargs):
        super().__init__()
        self.d_model = d_model
        self.pred_days = pred_days
        self.use_shared_encoder = use_shared_encoder
        self.use_cross_attention = use_cross_attention
        self.use_separate_he_encoder = use_separate_he_encoder
        self.he_split_layer = he_split_layer
        self.n_he_regions = n_he_regions
        self.n_event_features = n_event_features
        self.use_cnn_he = use_cnn_he

        # === 共享编码器（可选，用于提取通用时序特征）===
        if use_shared_encoder:
            # 使用较大的共享维度
            shared_d = max(d_model, support_d_model)
            self.shared_encoder = nn.ModuleList([
                TransformerEncoderBlock(shared_d, max(nhead, support_nhead), dropout)
                for _ in range(shared_num_layers)
            ])
            # 投影层：将输入投影到共享维度
            self.micro_to_shared = nn.Linear(d_model, shared_d)
            self.support_to_shared = nn.Linear(support_d_model, shared_d)
            # 投影层：从共享维度投影回任务特定维度
            self.shared_to_micro = nn.Linear(shared_d, d_model)
            self.shared_to_support = nn.Linear(shared_d, support_d_model)

        # === 微震路径编码器 ===
        self.micro_embedding = nn.Linear(1, d_model)
        self.micro_pos = PositionalEncoding(d_model, max_len=time_steps)
        self.micro_encoder = nn.ModuleList([
            TransformerEncoderBlock(d_model, nhead, dropout) for _ in range(num_layers)
        ])

        # 微震融合层
        self.micro_fusion = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model // 2),
        )

        # 输出头1: KDE 回归
        self.head_kde = nn.Linear(d_model // 2, num_timesteps_output)

        # 输出头2: 高能事件分类 (logit)
        self.head_high_energy = nn.Sequential(
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, 1),
        )

        # === 独立 HE 编码器（可选）===
        if use_separate_he_encoder:
            self.he_encoder = nn.ModuleList([
                TransformerEncoderBlock(d_model, nhead, dropout)
                for _ in range(he_num_layers)
            ])
            # 注意力池化：聚焦异常时间步
            self.he_attn_pool = nn.Linear(d_model, 1)
            # 独立融合层
            self.he_fusion = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(d_model // 2),
            )

        # === 事件级特征编码器 (SeisGen-inspired) ===
        if n_event_features > 0:
            self.event_feat_encoder = nn.Sequential(
                nn.Linear(n_event_features, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        # === 多分辨率 HE 预测头（可选）===
        he_input_dim = d_model // 2 + (d_model // 2 if n_event_features > 0 else 0)
        self.n_regional_feat_dim = 12  # per-region 特征维度 (8 event + 4 KDE/neighbor)
        if n_he_regions > 0:
            self.head_he_global = nn.Sequential(
                nn.Linear(he_input_dim, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1),
            )
            # 全局特征压缩: D//2 → D//4 (降低全局信号主导)
            self.he_global_proj = nn.Linear(d_model // 2, d_model // 4)
            # 区域特征编码器: [B, R, 12] → [B, R, D//2] (提升区域信号)
            self.region_feat_encoder = nn.Sequential(
                nn.Linear(self.n_regional_feat_dim, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            # 区域位置编码
            self.region_pos_embedding = nn.Embedding(n_he_regions, d_model // 4)
            # 区域间注意力 (D//2 维度, 4 heads)
            self.region_self_attn = nn.MultiheadAttention(
                d_model // 2, num_heads=4, batch_first=True, dropout=dropout
            )
            self.region_attn_norm = nn.LayerNorm(d_model // 2)
            # 区域头: he_proj(D//4) + reg_enc(D//2) + pos_emb(D//4) = D
            self.head_he_regional = nn.Sequential(
                nn.Linear(d_model // 4 + d_model // 2 + d_model // 4, d_model // 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 4, 1),
            )
            # 区域先验偏置 (用训练集正样本率的 log-odds 初始化)
            self.region_bias = nn.Parameter(torch.zeros(n_he_regions))

        # === CNN + Space-Time Transformer HE 预测头 ===
        if use_cnn_he and n_he_regions > 0:
            # 逐帧CNN: 每天的KDE网格 → 空间特征图
            self.cnn_frame_encoder = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.BatchNorm2d(16),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, cnn_he_dim, 3, padding=1),
                nn.BatchNorm2d(cnn_he_dim),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((3, 5)),  # [cnn_dim, 3, 5]
            )
            # 空间注意力: 15个spatial token (3x5 grid) per frame
            self.cnn_spatial_proj = nn.Linear(cnn_he_dim, cnn_he_gru_dim)
            self.cnn_spatial_pe = PositionalEncoding(cnn_he_gru_dim, max_len=20)
            _sp_layer = nn.TransformerEncoderLayer(
                cnn_he_gru_dim, nhead=4, dim_feedforward=cnn_he_gru_dim * 2,
                dropout=cnn_he_dropout, batch_first=True, activation='gelu')
            self.cnn_spatial_tf = nn.TransformerEncoder(_sp_layer, num_layers=1)
            # 时间注意力: T个temporal token
            self.cnn_temporal_pe = PositionalEncoding(cnn_he_gru_dim)
            _tp_layer = nn.TransformerEncoderLayer(
                cnn_he_gru_dim, nhead=4, dim_feedforward=cnn_he_gru_dim * 2,
                dropout=cnn_he_dropout, batch_first=True, activation='gelu')
            self.cnn_temporal_tf = nn.TransformerEncoder(_tp_layer, num_layers=2)
            # Attention pooling + 区域预测头
            self.cnn_attn_pool = nn.Linear(cnn_he_gru_dim, 1)
            self.cnn_region_head = nn.Sequential(
                nn.Dropout(cnn_he_dropout),
                nn.Linear(cnn_he_gru_dim, n_he_regions),
            )

            # === 轻量级多模态特征编码器 ===
            # 2个变化率特征 (pressure_change_rate + advance_change_rate) → 16维
            self.lightweight_encoder = nn.Sequential(
                nn.Linear(2, 16),
                nn.GELU(),
                nn.Dropout(cnn_he_dropout),
            )
            # 融合层: CNN空间特征(cnn_he_dim * 15) + 轻量级特征(16) → fusion_dim
            cnn_spatial_feat_dim = cnn_he_dim * 15  # 48 * 15 = 720
            fusion_dim = cnn_he_gru_dim  # 96
            self.fusion_layer = nn.Sequential(
                nn.Linear(cnn_spatial_feat_dim + 16, fusion_dim),
                nn.GELU(),
                nn.Dropout(cnn_he_dropout),
            )

            self._cnn_cache = {}

        # 输出头3: 支架阻力预测（从微震路径）
        self.micro_station_embedding = nn.Embedding(num_stations, d_model // 2)
        self.head_micro_support = nn.Sequential(
            nn.Linear(d_model // 2 + d_model // 2, d_model // 2),  # 融合站号嵌入
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, pred_days),
        )

        # === 支架路径 GRU 编码器 (对齐GRU_Support设计) ===
        sd = support_d_model
        self.support_pooling = kwargs.get('support_pooling', 'last')
        sta_dim = 32  # 站号嵌入维度，与GRU_Support一致
        self.station_embedding = nn.Embedding(num_stations, sta_dim)

        # GRU Encoder: 输入=特征+站号concat, 与GRU_Support一致
        self.support_gru = nn.GRU(
            num_support_features + sta_dim, sd, num_layers=support_num_layers,
            batch_first=True, dropout=support_dropout if support_num_layers > 1 else 0.0
        )

        # 保留attention pooling选项，但默认用last
        if self.support_pooling == 'attention':
            self.support_attn_pool = nn.Linear(sd, 1)

        # Support prediction head: 与GRU_Support一致
        self.support_head = nn.Sequential(
            nn.Linear(sd, sd // 2),
            nn.ReLU(),
            nn.Dropout(support_dropout),
            nn.Linear(sd // 2, pred_days),
        )

        # === 交叉注意力（可选，用于任务间信息交互）===
        if use_cross_attention:
            # 需要统一维度才能做交叉注意力
            cross_d = max(d_model, sd)
            self.micro_cross_attn = CrossAttentionBlock(cross_d, nhead, dropout)
            self.support_cross_attn = CrossAttentionBlock(cross_d, support_nhead, support_dropout)

            # 投影层：统一到交叉注意力维度
            if d_model != cross_d:
                self.micro_to_cross = nn.Linear(d_model, cross_d)
                self.cross_to_micro = nn.Linear(cross_d, d_model)
            else:
                self.micro_to_cross = nn.Identity()
                self.cross_to_micro = nn.Identity()

            if sd != cross_d:
                self.support_to_cross = nn.Linear(sd, cross_d)
                self.cross_to_support = nn.Linear(cross_d, sd)
            else:
                self.support_to_cross = nn.Identity()
                self.cross_to_support = nn.Identity()

    def _cnn_he_forward_dedup(self, kde_grid_patch, window_id=None, lightweight_feat=None):
        """
        去重CNN + Space-Time Transformer前向。
        同一window的cell共享同一个KDE patch，只计算一次再广播。
        """
        B, T, H, W = kde_grid_patch.shape

        if window_id is not None and B > 1:
            unique_wids, inverse_idx = torch.unique(window_id, return_inverse=True)
            n_unique = len(unique_wids)
            if n_unique < B:
                first_indices = []
                for i in range(n_unique):
                    first_indices.append((inverse_idx == i).nonzero(as_tuple=True)[0][0])
                first_indices = torch.stack(first_indices)
                unique_patches = kde_grid_patch[first_indices]
                # 如果有轻量级特征，也需要去重
                unique_lightweight = lightweight_feat[first_indices] if lightweight_feat is not None else None
                unique_logit = self._cnn_spacetime_forward(unique_patches, unique_lightweight)
                return unique_logit[inverse_idx]

        return self._cnn_spacetime_forward(kde_grid_patch, lightweight_feat)

    def _cnn_spacetime_forward(self, patches, lightweight_feat=None):
        """
        轻量级多模态Transformer架构
        CNN逐帧提取 → 轻量级特征融合 → Transformer时序建模 → 区域预测
        """
        B, T, H, W = patches.shape

        # CNN逐帧提取空间特征
        frames = patches.reshape(B * T, 1, H, W)
        feat = self.cnn_frame_encoder(frames)  # [B*T, cd, 3, 5]
        spatial_feat = feat.flatten(1).reshape(B, T, -1)  # [B, T, cd*15]

        # 如果有轻量级特征，进行融合
        if lightweight_feat is not None and hasattr(self, 'lightweight_encoder'):
            # 轻量级特征编码
            lightweight_encoded = self.lightweight_encoder(lightweight_feat)  # [B, T, 16]
            # 特征融合
            fused_feat = torch.cat([spatial_feat, lightweight_encoded], dim=-1)
            fused_feat = self.fusion_layer(fused_feat)  # [B, T, fusion_dim]
        else:
            # 如果没有轻量级特征，使用原有的空间-时间Transformer
            # 空间token: [B*T, 15, cd] → proj → spatial transformer
            cd = feat.size(1)
            spatial = feat.view(B * T, cd, -1).permute(0, 2, 1)  # [B*T, 15, cd]
            spatial = self.cnn_spatial_proj(spatial)  # [B*T, 15, d]
            spatial = self.cnn_spatial_tf(self.cnn_spatial_pe(spatial))  # [B*T, 15, d]
            # pool空间 → 每帧一个向量
            frame_feat = spatial.mean(dim=1)  # [B*T, d]
            fused_feat = frame_feat.view(B, T, -1)  # [B, T, d]

        # Transformer时序建模
        temporal = self.cnn_temporal_tf(self.cnn_temporal_pe(fused_feat))  # [B, T, d]

        # 平均池化（替代attention pooling，更稳定）
        pooled = temporal.mean(dim=1)  # [B, d]

        return self.cnn_region_head(pooled)

    def forward(self, micro_history=None, support_features=None,
                station_id=None, support_history=None, event_features=None,
                regional_event_features=None, kde_grid_patch=None, window_id=None,
                lightweight_feat=None, **kwargs):
        """
        条件分派 forward:
          - 微震路径: 当 micro_history 不为 None 时执行
            - 输出1: KDE回归 (main)
            - 输出2: 高能事件分类 (high_energy)
            - 输出3: 支架阻力预测 (micro_support_pred, 需要 station_id)
          - 支架路径: 当 support_features 不为 None 时执行
            - 使用GRU编码器 + 注意力池化进行多步预测
          - 多任务学习: 两者都不为 None 时，执行交叉注意力

        参数:
            micro_history:    [B, T] 或 [B, T, 1] — 微震KDE历史
            support_features: [B, T, F] — 多特征支架历史
            station_id:       [B] — 站号索引 (0-15)
            support_history:  (兼容旧接口, 忽略)
        返回:
            pred_dict, aux
        """
        result = {}
        aux = {}

        # ============================================
        # 1. 输入嵌入
        # ============================================
        micro_feat = None
        support_feat = None

        if micro_history is not None:
            if micro_history.dim() == 2:
                micro_history = micro_history.unsqueeze(-1)
            micro_feat = self.micro_embedding(micro_history)   # [B, T_micro, D]
            micro_feat = self.micro_pos(micro_feat)

        if support_features is not None:
            # 站号嵌入concat（与GRU_Support一致）
            if station_id is not None:
                sta_emb = self.station_embedding(station_id)     # [B, 32]
                sta_emb = sta_emb.unsqueeze(1).expand(-1, support_features.size(1), -1)  # [B, T, 32]
                support_feat = torch.cat([support_features, sta_emb], dim=-1)  # [B, T, F+32]
            else:
                support_feat = support_features

        # ============================================
        # 2. 共享编码器（可选）
        # ============================================
        if self.use_shared_encoder and micro_feat is not None and support_feat is not None:
            # 投影到共享维度
            micro_shared = self.micro_to_shared(micro_feat)
            support_shared = self.support_to_shared(support_feat)

            # 共享编码器
            for layer in self.shared_encoder:
                micro_shared = layer(micro_shared)
                support_shared = layer(support_shared)

            # 投影回任务特定维度
            micro_feat = self.shared_to_micro(micro_shared)
            support_feat = self.shared_to_support(support_shared)

        # ============================================
        # 3. 任务特定编码器
        # ============================================
        # 微震路径
        micro_feat_he = None
        if micro_feat is not None:
            if self.use_separate_he_encoder:
                # 共享前 he_split_layer 层
                for i in range(self.he_split_layer):
                    micro_feat = self.micro_encoder[i](micro_feat)

                # 在分离点 clone 特征，分别走 KDE 和 HE 路径
                micro_feat_he = micro_feat.clone()

                # KDE 路径：继续走剩余的 micro_encoder 层
                for i in range(self.he_split_layer, len(self.micro_encoder)):
                    micro_feat = self.micro_encoder[i](micro_feat)

                # HE 路径：走独立的 he_encoder
                for layer in self.he_encoder:
                    micro_feat_he = layer(micro_feat_he)
            else:
                # 原始共享路径（向后兼容）
                for layer in self.micro_encoder:
                    micro_feat = layer(micro_feat)                 # [B, T_micro, D]

        # 支架路径 - GRU Encoder
        support_enc_output = None
        if support_feat is not None:
            support_enc_output, _ = self.support_gru(support_feat)  # [B, T_support, D_s]

        # ============================================
        # 4. 交叉注意力（可选，仅在多任务学习时）
        # ============================================
        if self.use_cross_attention and micro_feat is not None and support_enc_output is not None:
            # 投影到交叉注意力维度
            micro_cross = self.micro_to_cross(micro_feat)
            support_cross = self.support_to_cross(support_enc_output)

            # 微震从支架学习
            micro_enhanced, micro_attn = self.micro_cross_attn(micro_cross, support_cross)
            aux['micro_cross_attn'] = micro_attn

            # 支架从微震学习
            support_enhanced, support_attn = self.support_cross_attn(support_cross, micro_cross)
            aux['support_cross_attn'] = support_attn

            # 投影回原维度并残差连接
            micro_feat = micro_feat + self.cross_to_micro(micro_enhanced)
            support_enc_output = support_enc_output + self.cross_to_support(support_enhanced)

        # ============================================
        # 5. 任务头
        # ============================================
        # 微震路径
        if micro_feat is not None:
            # KDE 路径：mean pool → fusion → head_kde
            micro_pooled = micro_feat.mean(dim=1)              # [B, D]
            micro_fused = self.micro_fusion(micro_pooled)      # [B, D//2]
            result['main'] = self.head_kde(micro_fused)        # [B, 1]

            # HE 路径
            if self.use_separate_he_encoder and micro_feat_he is not None:
                # 注意力池化：聚焦异常时间步
                he_attn_w = F.softmax(self.he_attn_pool(micro_feat_he).squeeze(-1), dim=1)  # [B, T]
                he_pooled = (micro_feat_he * he_attn_w.unsqueeze(-1)).sum(dim=1)  # [B, D]
                he_fused = self.he_fusion(he_pooled)           # [B, D//2]
                result['high_energy'] = self.head_high_energy(he_fused)  # [B, 1]

                # 拼接事件级特征 (SeisGen-inspired)
                if self.n_event_features > 0 and event_features is not None:
                    evt_enc = self.event_feat_encoder(event_features)  # [B, D//2]
                    he_input = torch.cat([he_fused, evt_enc], dim=-1)  # [B, D]
                else:
                    he_input = he_fused  # [B, D//2]

                # 多分辨率 HE 头（如果启用）
                if self.n_he_regions > 0:
                    he_global_logit = self.head_he_global(he_input)      # [B, 1]
                    result['he_global'] = he_global_logit

                    # === CNN视频帧式区域HE预测 (去重优化) ===
                    if self.use_cnn_he and kde_grid_patch is not None:
                        regional_logit = self._cnn_he_forward_dedup(kde_grid_patch, window_id, lightweight_feat)
                        if not self.training:
                            # 硬门控：he_global < 0.5 时，区域预测直接置0
                            global_gate = (torch.sigmoid(he_global_logit) >= 0.5).float()
                            regional_logit = regional_logit * global_gate
                        result['he_regional'] = regional_logit
                    else:
                        # === 原有区域头 (fallback) ===
                        # 3. 全局-区域门控: 全局无事件时压制区域输出
                        # 硬门控：he_global < 0.5 时，区域预测直接置0
                        global_gate = (torch.sigmoid(he_global_logit) >= 0.5).float()  # [B, 1]

                        # 区域头: per-region 特征 + 位置编码 + 自注意力 + 压缩全局特征
                        region_ids = torch.arange(self.n_he_regions, device=he_fused.device)
                        pos_emb = self.region_pos_embedding(region_ids)  # [R, D//4]
                        pos_emb = pos_emb.unsqueeze(0).expand(he_fused.size(0), -1, -1)  # [B, R, D//4]

                        if regional_event_features is not None:
                            reg_enc = self.region_feat_encoder(regional_event_features)  # [B, R, D//2]
                        else:
                            reg_enc = torch.zeros(he_fused.size(0), self.n_he_regions, self.d_model // 2, device=he_fused.device)

                        # 区域间自注意力 (在 D//2 维度上)
                        reg_attn_out, _ = self.region_self_attn(reg_enc, reg_enc, reg_enc)
                        reg_enc = self.region_attn_norm(reg_enc + reg_attn_out)  # [B, R, D//2]

                        # 全局特征压缩后广播
                        he_proj = self.he_global_proj(he_fused)  # [B, D//4]
                        he_exp = he_proj.unsqueeze(1).expand(-1, self.n_he_regions, -1)  # [B, R, D//4]
                        reg_input = torch.cat([he_exp, reg_enc, pos_emb], dim=-1)  # [B, R, D//4+D//2+D//4=D]
                        regional_logit = self.head_he_regional(reg_input).squeeze(-1)  # [B, R]
                        regional_logit = regional_logit + self.region_bias  # 区域先验偏置
                        # 全局门控: 仅推理时应用
                        if not self.training:
                            regional_logit = regional_logit * global_gate
                        result['he_regional'] = regional_logit
            else:
                # 原始共享路径
                result['high_energy'] = self.head_high_energy(micro_fused)  # [B, 1]

                if self.n_he_regions > 0:
                    # 拼接事件级特征
                    if self.n_event_features > 0 and event_features is not None:
                        evt_enc = self.event_feat_encoder(event_features)
                        he_input = torch.cat([micro_fused, evt_enc], dim=-1)
                    else:
                        he_input = micro_fused
                    he_global_logit = self.head_he_global(he_input)
                    result['he_global'] = he_global_logit

                    # === CNN视频帧式区域HE预测 (去重优化) ===
                    if self.use_cnn_he and kde_grid_patch is not None:
                        regional_logit = self._cnn_he_forward_dedup(kde_grid_patch, window_id, lightweight_feat)
                        if not self.training:
                            # 硬门控：he_global < 0.5 时，区域预测直接置0
                            global_gate = (torch.sigmoid(he_global_logit) >= 0.5).float()
                            regional_logit = regional_logit * global_gate
                        result['he_regional'] = regional_logit
                    else:
                        # === 原有区域头 (fallback) ===
                        global_gate = torch.sigmoid(he_global_logit)  # [B, 1]

                        region_ids = torch.arange(self.n_he_regions, device=micro_fused.device)
                        pos_emb = self.region_pos_embedding(region_ids).unsqueeze(0).expand(micro_fused.size(0), -1, -1)

                        if regional_event_features is not None:
                            reg_enc = self.region_feat_encoder(regional_event_features)
                        else:
                            reg_enc = torch.zeros(micro_fused.size(0), self.n_he_regions, self.d_model // 2, device=micro_fused.device)

                        reg_attn_out, _ = self.region_self_attn(reg_enc, reg_enc, reg_enc)
                        reg_enc = self.region_attn_norm(reg_enc + reg_attn_out)

                        he_proj = self.he_global_proj(micro_fused)  # [B, D//4]
                        he_exp = he_proj.unsqueeze(1).expand(-1, self.n_he_regions, -1)
                        reg_input = torch.cat([he_exp, reg_enc, pos_emb], dim=-1)
                        regional_logit = self.head_he_regional(reg_input).squeeze(-1)
                        regional_logit = regional_logit + self.region_bias
                        if not self.training:
                            global_gate = torch.sigmoid(he_global_logit)
                            regional_logit = regional_logit * global_gate
                        result['he_regional'] = regional_logit

            # 输出头3: 支架阻力预测（需要站号信息）
            if station_id is not None:
                sta_emb = self.micro_station_embedding(station_id)  # [B, D//2]
                micro_with_station = torch.cat([micro_fused, sta_emb], dim=-1)  # [B, D]
                result['micro_support_pred'] = self.head_micro_support(micro_with_station)  # [B, pred_days]

        # 支架路径 - Pooling + Head
        if support_enc_output is not None:
            if self.support_pooling == 'attention':
                attn_w = F.softmax(self.support_attn_pool(support_enc_output).squeeze(-1), dim=1)
                pooled = (support_enc_output * attn_w.unsqueeze(-1)).sum(dim=1)
            else:
                pooled = support_enc_output[:, -1, :]  # last hidden
            support_pred = self.support_head(pooled)
            result['support_pred'] = support_pred

        return result, aux


class V21WithDist(nn.Module):
    """
    V21 模型 + 距离特征注入 HE 分支。
    KDE 路径不变（可冻结），距离特征与 HE 融合层拼接后预测高能事件。
    """
    def __init__(self, base_model, d_model=64):
        super().__init__()
        self.base = base_model

        # 距离特征编码: scalar -> D/2
        self.dist_encoder = nn.Sequential(
            nn.Linear(1, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        # 融合 HE 头: he_fused(D/2) + dist_feat(D/2) -> 1
        self.head_he_combined = nn.Sequential(
            nn.Linear(d_model // 2 + d_model // 2, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )

    def forward(self, micro_history=None, dist_to_face=None, event_features=None, regional_event_features=None, **kwargs):
        # 先跑 base model 拿到 KDE 等输出（传入 event_features + regional_event_features）
        result, aux = self.base(micro_history=micro_history, event_features=event_features,
                                regional_event_features=regional_event_features, **kwargs)

        if dist_to_face is not None and micro_history is not None:
            # 重新提取 HE 融合特征
            mh = micro_history.unsqueeze(-1) if micro_history.dim() == 2 else micro_history
            feat = self.base.micro_embedding(mh)
            feat = self.base.micro_pos(feat)

            if self.base.use_separate_he_encoder:
                for i in range(self.base.he_split_layer):
                    feat = self.base.micro_encoder[i](feat)
                feat_he = feat.clone()
                for layer in self.base.he_encoder:
                    feat_he = layer(feat_he)
                he_attn_w = F.softmax(
                    self.base.he_attn_pool(feat_he).squeeze(-1), dim=1)
                he_pooled = (feat_he * he_attn_w.unsqueeze(-1)).sum(dim=1)
                he_fused = self.base.he_fusion(he_pooled)
            else:
                for layer in self.base.micro_encoder:
                    feat = layer(feat)
                he_fused = self.base.micro_fusion(feat.mean(dim=1))

            dist_feat = self.dist_encoder(dist_to_face)
            combined = torch.cat([he_fused, dist_feat], dim=-1)
            result['high_energy'] = self.head_he_combined(combined)

        return result, aux


# ============================================================
# 三级自适应系统 (集成到v21)
# ============================================================

import numpy as np
from collections import deque


class TemperatureScaling:
    """L2: 温度缩放校准HE概率 — p_calib = sigmoid(logit / T)"""

    def __init__(self, window_size=100):
        self.temperature = 1.0
        self.window_size = window_size
        self.logits_buf = deque(maxlen=window_size)
        self.labels_buf = deque(maxlen=window_size)

    def update(self, logits, labels):
        self.logits_buf.extend(logits.flatten())
        self.labels_buf.extend(labels.flatten())
        if len(self.logits_buf) >= 20:
            l = np.array(self.logits_buf)
            y = np.array(self.labels_buf)
            best_t, best_nll = 1.0, float('inf')
            for t in np.linspace(0.5, 3.0, 26):
                p = np.clip(1 / (1 + np.exp(-l / t)), 1e-7, 1 - 1e-7)
                nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
                if nll < best_nll:
                    best_nll, best_t = nll, t
            self.temperature = best_t

    def calibrate(self, logits):
        return 1 / (1 + np.exp(-logits / self.temperature))

    def get_params(self):
        return {'temperature': self.temperature, 'n_samples': len(self.logits_buf)}


class ResidualCalibrator:
    """L2: 按站残差偏置修正 — pred_calib = pred + rolling_mean(residual)"""

    def __init__(self, num_stations=16, window_size=50):
        self.window_size = window_size
        self.buffers = {i: deque(maxlen=window_size) for i in range(num_stations)}
        self.bias = {i: 0.0 for i in range(num_stations)}
        self.std = {i: 1.0 for i in range(num_stations)}

    def update(self, station_ids, predictions, targets):
        residuals = targets - predictions
        for sid, res in zip(station_ids, residuals):
            sid = int(sid)
            if sid not in self.buffers:
                self.buffers[sid] = deque(maxlen=self.window_size)
                self.bias[sid] = 0.0
                self.std[sid] = 1.0
            self.buffers[sid].append(res)
            if len(self.buffers[sid]) >= 10:
                buf = np.array(self.buffers[sid])
                self.bias[sid] = float(buf.mean())
                self.std[sid] = max(float(buf.std()), 0.1)

    def calibrate(self, station_ids, predictions):
        cal = predictions.copy()
        for i, sid in enumerate(station_ids):
            cal[i] += self.bias.get(int(sid), 0.0)
        return cal

    def get_params(self):
        return {'bias': dict(self.bias), 'std': dict(self.std)}


class KDEDriftCalibrator:
    """L2: KDE全局残差偏置修正"""

    def __init__(self, window_size=100):
        self.buf = deque(maxlen=window_size)
        self.bias = 0.0

    def update(self, predictions, targets):
        self.buf.extend((targets - predictions).flatten())
        if len(self.buf) >= 20:
            self.bias = float(np.mean(self.buf))

    def calibrate(self, predictions):
        return predictions + self.bias

    def get_params(self):
        return {'bias': self.bias, 'n_samples': len(self.buf)}


class DriftDetector:
    """L3: 残差漂移检测器"""

    def __init__(self, window_size=50, threshold_mean=2.0, threshold_std=1.5):
        self.window_size = window_size
        self.threshold_mean = threshold_mean
        self.threshold_std = threshold_std
        self.buf = deque(maxlen=window_size)
        self.baseline_mean = 0.0
        self.baseline_std = 1.0

    def update(self, residuals):
        self.buf.extend(residuals.flatten())
        if len(self.buf) >= 20:
            b = np.array(self.buf)
            self.baseline_mean = float(b.mean())
            self.baseline_std = float(b.std())

    def detect(self):
        if len(self.buf) < self.window_size:
            return False, {}
        b = np.array(self.buf)
        half = self.window_size // 2
        recent_mean = float(b[-half:].mean())
        recent_std = float(b[-half:].std())
        mean_drift = abs(recent_mean - self.baseline_mean) > self.threshold_mean
        std_drift = abs(recent_std - self.baseline_std) > self.threshold_std
        return mean_drift or std_drift, {
            'baseline_mean': self.baseline_mean, 'recent_mean': recent_mean,
            'baseline_std': self.baseline_std, 'recent_std': recent_std,
            'mean_drift': mean_drift, 'std_drift': std_drift,
        }

    def get_params(self):
        return {'baseline_mean': self.baseline_mean, 'baseline_std': self.baseline_std,
                'n_samples': len(self.buf)}


class LoRAAdapter(nn.Module):
    """L3: LoRA轻量适应层 — h' = h + α * W_up(W_down(h))"""

    def __init__(self, in_features, rank=8, alpha=1.0):
        super().__init__()
        self.alpha = alpha
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, in_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.alpha * self.up(self.down(x))


class V21AdaptiveSystem:
    """
    三级自适应系统 — v21完整推理+校准+适应框架

    Level-1: 滚动预测 (predict)
    Level-2: 在线校准 (update) — 温度缩放 + 残差偏置修正
    Level-3: 漂移检测 + 触发适应 (detect in update / adapt)

    用法:
        system = V21AdaptiveSystem(model, device)
        preds = system.predict(micro_history=..., support_features=..., station_id=...)
        status = system.update(preds, targets)
        if status['drift_detected']:
            system.adapt(train_loader, strategy='head_only')
    """

    def __init__(self, model, device='cuda', num_stations=16):
        self.model = model
        self.device = device

        # L2
        self.he_calibrator = TemperatureScaling(window_size=100)
        self.support_calibrator = ResidualCalibrator(num_stations=num_stations, window_size=50)
        self.kde_calibrator = KDEDriftCalibrator(window_size=100)

        # L3
        self.kde_drift = DriftDetector(window_size=50, threshold_mean=2.0, threshold_std=1.5)
        self.support_drift = DriftDetector(window_size=50, threshold_mean=2.0, threshold_std=1.5)
        self._lora_adapters = {}

        self.n_predictions = 0
        self.n_calibrations = 0
        self.n_adaptations = 0
        self.drift_history = []

    def predict(self, use_calibration=True, **model_kwargs):
        """L1 滚动预测 + L2 可选校准"""
        self.model.eval()
        with torch.no_grad():
            for k, v in model_kwargs.items():
                if isinstance(v, np.ndarray):
                    dtype = torch.long if v.dtype in (np.int32, np.int64) else torch.float32
                    model_kwargs[k] = torch.tensor(v, dtype=dtype).to(self.device)
            pred, aux = self.model(**model_kwargs)

        result = {f'{k}_raw': v.cpu().numpy() for k, v in pred.items()}

        if use_calibration:
            if 'high_energy_raw' in result:
                result['high_energy_calibrated'] = self.he_calibrator.calibrate(result['high_energy_raw'])
            if 'he_global_raw' in result:
                result['he_global_calibrated'] = self.he_calibrator.calibrate(result['he_global_raw'])
            if 'main_raw' in result:
                result['main_calibrated'] = self.kde_calibrator.calibrate(result['main_raw'])
            if 'support_pred_raw' in result and 'station_id' in model_kwargs:
                sids = model_kwargs['station_id']
                if isinstance(sids, torch.Tensor):
                    sids = sids.cpu().numpy()
                result['support_pred_calibrated'] = self.support_calibrator.calibrate(
                    sids, result['support_pred_raw'])

        self.n_predictions += 1
        return result

    def update(self, predictions, targets, check_drift=True):
        """L2校准更新 + L3漂移检测"""
        status = {'calibration_updated': False, 'drift_detected': False, 'drift_info': {}}

        if 'kde' in targets and 'main_raw' in predictions:
            self.kde_calibrator.update(predictions['main_raw'].flatten(), targets['kde'].flatten())
            status['calibration_updated'] = True
        if 'high_energy' in targets and 'high_energy_raw' in predictions:
            self.he_calibrator.update(predictions['high_energy_raw'].flatten(), targets['high_energy'].flatten())
            status['calibration_updated'] = True
        if 'support' in targets and 'support_pred_raw' in predictions and 'station_ids' in targets:
            self.support_calibrator.update(
                targets['station_ids'], predictions['support_pred_raw'].flatten(), targets['support'].flatten())
            status['calibration_updated'] = True
        self.n_calibrations += 1

        if check_drift:
            if 'kde' in targets and 'main_raw' in predictions:
                r = targets['kde'].flatten() - predictions['main_raw'].flatten()
                self.kde_drift.update(r)
                det, info = self.kde_drift.detect()
                if det:
                    status['drift_detected'] = True
                    status['drift_info']['kde'] = info
                    self.drift_history.append({'step': self.n_predictions, 'task': 'kde', **info})
            if 'support' in targets and 'support_pred_raw' in predictions:
                r = targets['support'].flatten() - predictions['support_pred_raw'].flatten()
                self.support_drift.update(r)
                det, info = self.support_drift.detect()
                if det:
                    status['drift_detected'] = True
                    status['drift_info']['support'] = info
                    self.drift_history.append({'step': self.n_predictions, 'task': 'support', **info})
        return status

    def adapt(self, train_loader, val_loader=None, strategy='head_only',
              epochs=10, lr=1e-4, loss_fn=None):
        """L3 触发式轻量适应"""
        if strategy == 'head_only':
            trainable = {'support_head', 'head_kde', 'head_high_energy',
                         'head_he_global', 'head_he_regional', 'cnn_region_head'}
        elif strategy == 'station_embedding':
            trainable = {'station_embedding'}
        elif strategy == 'lora':
            return self._adapt_lora(train_loader, val_loader, epochs, lr, loss_fn)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        for name, param in self.model.named_parameters():
            parts = name.split('.')
            top = parts[1] if parts[0] == 'base' and len(parts) > 1 else parts[0]
            param.requires_grad = top in trainable

        params = [p for p in self.model.parameters() if p.requires_grad]
        print(f"  [Adapt] strategy={strategy}, params={sum(p.numel() for p in params):,}, epochs={epochs}")
        optimizer = torch.optim.Adam(params, lr=lr)

        self.model.train()
        for epoch in range(epochs):
            total = 0
            for batch in train_loader:
                optimizer.zero_grad()
                if isinstance(batch, dict):
                    for k in batch:
                        if isinstance(batch[k], torch.Tensor):
                            batch[k] = batch[k].to(self.device)
                    pred, _ = self.model(**{k: v for k, v in batch.items() if k != 'target'})
                    if loss_fn:
                        loss = loss_fn(pred, batch)
                    elif 'support_pred' in pred and 'target' in batch:
                        loss = F.mse_loss(pred['support_pred'], batch['target'])
                    else:
                        continue
                else:
                    inputs, targets = batch
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    pred, _ = self.model(support_features=inputs)
                    loss = F.mse_loss(pred.get('support_pred', list(pred.values())[0]), targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                total += loss.item()
            if (epoch + 1) % 5 == 0:
                print(f"    Epoch {epoch+1}/{epochs}: loss={total/max(len(train_loader),1):.6f}")

        for p in self.model.parameters():
            p.requires_grad = True
        self.n_adaptations += 1
        self.model.eval()

    def _adapt_lora(self, train_loader, val_loader, epochs, lr, loss_fn):
        base = self.model.base if hasattr(self.model, 'base') else self.model
        for p in self.model.parameters():
            p.requires_grad = False
        adapter = LoRAAdapter(base.d_model, rank=8).to(self.device)
        self._lora_adapters['support'] = adapter
        optimizer = torch.optim.Adam(adapter.parameters(), lr=lr)
        print(f"  [LoRA] rank=8, params={sum(p.numel() for p in adapter.parameters()):,}")
        for epoch in range(epochs):
            adapter.train()
            total = 0
            for batch in train_loader:
                optimizer.zero_grad()
                if isinstance(batch, dict) and loss_fn:
                    for k in batch:
                        if isinstance(batch[k], torch.Tensor):
                            batch[k] = batch[k].to(self.device)
                    pred, _ = self.model(**{k: v for k, v in batch.items() if k != 'target'})
                    loss = loss_fn(pred, batch)
                    loss.backward()
                    optimizer.step()
                    total += loss.item()
            if (epoch + 1) % 5 == 0:
                print(f"    LoRA Epoch {epoch+1}/{epochs}: loss={total/max(len(train_loader),1):.6f}")
        for p in self.model.parameters():
            p.requires_grad = True
        self.n_adaptations += 1

    def get_status(self):
        return {
            'n_predictions': self.n_predictions,
            'n_calibrations': self.n_calibrations,
            'n_adaptations': self.n_adaptations,
            'he_calibrator': self.he_calibrator.get_params(),
            'support_calibrator': self.support_calibrator.get_params(),
            'kde_calibrator': self.kde_calibrator.get_params(),
            'kde_drift': self.kde_drift.get_params(),
            'support_drift': self.support_drift.get_params(),
            'drift_history': self.drift_history,
        }

    def save_state(self, path):
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({
                'he_cal': self.he_calibrator, 'sup_cal': self.support_calibrator,
                'kde_cal': self.kde_calibrator, 'kde_drift': self.kde_drift,
                'sup_drift': self.support_drift, 'n_pred': self.n_predictions,
                'n_cal': self.n_calibrations, 'n_adapt': self.n_adaptations,
                'drift_hist': self.drift_history,
            }, f)

    def load_state(self, path):
        import pickle
        with open(path, 'rb') as f:
            s = pickle.load(f)
        self.he_calibrator = s['he_cal']
        self.support_calibrator = s['sup_cal']
        self.kde_calibrator = s['kde_cal']
        self.kde_drift = s['kde_drift']
        self.support_drift = s['sup_drift']
        self.n_predictions = s['n_pred']
        self.n_calibrations = s['n_cal']
        self.n_adaptations = s['n_adapt']
        self.drift_history = s['drift_hist']
