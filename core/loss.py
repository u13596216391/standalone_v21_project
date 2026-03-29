import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.modules.loss import _Loss


class FocalBCEWithLogitsLoss(nn.Module):
    """Focal Loss for binary classification (SeisGen-inspired)."""
    def __init__(self, gamma=2.0, alpha=0.25, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p = torch.sigmoid(logits)
        pt = p * targets + (1 - p) * (1 - targets)
        focal_weight = (1 - pt) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            focal_weight = alpha_t * focal_weight
        loss = focal_weight * bce
        if self.reduction == 'mean':
            return loss.mean()
        return loss.sum()


class RegionWeightedFocalBCE(nn.Module):
    """Focal BCE with per-region adaptive alpha based on historical positive rates."""
    def __init__(self, gamma=2.0, region_pos_rates=None):
        super().__init__()
        self.gamma = gamma
        if region_pos_rates is not None:
            # alpha_r = 1 - pos_rate_r: 低活跃区域重罚虚警
            alpha = 1.0 - torch.tensor(region_pos_rates, dtype=torch.float32)
            alpha = alpha.clamp(0.3, 0.95)
        else:
            alpha = torch.full((30,), 0.75)
        self.register_buffer('alpha', alpha)  # [n_regions]

    def forward(self, logits, targets):
        # logits: [B, R], targets: [B, R]
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p = torch.sigmoid(logits)
        pt = p * targets + (1 - p) * (1 - targets)
        focal_weight = (1 - pt) ** self.gamma
        # per-region alpha: alpha for negatives, (1-alpha) for positives
        alpha_t = self.alpha.unsqueeze(0) * (1 - targets) + (1 - self.alpha.unsqueeze(0)) * targets
        loss = alpha_t * focal_weight * bce
        return loss.mean()


class SpatialSmoothnessLoss(nn.Module):
    """Penalize isolated positive predictions in the 6x5 region grid."""
    def __init__(self, n_bands_y=6, n_regions_x=5, weight=0.1):
        super().__init__()
        self.weight = weight
        # Precompute neighbor indices for each region
        neighbors = []
        for yi in range(n_bands_y):
            for xi in range(n_regions_x):
                nbrs = []
                if yi > 0: nbrs.append((yi - 1) * n_regions_x + xi)
                if yi < n_bands_y - 1: nbrs.append((yi + 1) * n_regions_x + xi)
                if xi > 0: nbrs.append(yi * n_regions_x + (xi - 1))
                if xi < n_regions_x - 1: nbrs.append(yi * n_regions_x + (xi + 1))
                neighbors.append(nbrs)
        self.neighbors = neighbors
        # Build adjacency matrix for vectorized computation
        n_regions = n_bands_y * n_regions_x
        adj = torch.zeros(n_regions, n_regions)
        for ri, nbrs in enumerate(neighbors):
            for ni in nbrs:
                adj[ri, ni] = 1.0
        # Normalize: each row sums to 1 (or 0 if no neighbors)
        row_sum = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
        self.register_buffer('adj_norm', adj / row_sum)  # [R, R]

    def forward(self, logits):
        """logits: [B, R]"""
        probs = torch.sigmoid(logits)  # [B, R]
        # Mean neighbor probability for each region
        neighbor_mean = torch.matmul(probs, self.adj_norm.t())  # [B, R]
        # Isolation: high self-prob but low neighbor-prob
        isolation = probs * (1 - neighbor_mean)  # [B, R]
        return self.weight * isolation.mean()

class MicroseismicLoss(_Loss):
    """
    微震能量预测模型的综合损失函数
    结合MSE、MAE和注意力正则化
    """
    
    def __init__(self, mse_weight=1.0, mae_weight=0.5, attention_weight=0.1, 
                smooth_l1_weight=0.3, reduction='mean'):
        """
        初始化损失函数
        
        参数:
            mse_weight (float): MSE损失权重
            mae_weight (float): MAE损失权重
            attention_weight (float): 注意力正则化权重
            smooth_l1_weight (float): Smooth L1损失权重
            reduction (str): 'mean', 'sum', 'none'
        """
        super(MicroseismicLoss, self).__init__(reduction=reduction)
        self.mse_weight = mse_weight
        self.mae_weight = mae_weight
        self.attention_weight = attention_weight
        self.smooth_l1_weight = smooth_l1_weight
        
        # 基础损失函数
        self.mse_loss = nn.MSELoss(reduction=reduction)
        self.mae_loss = nn.L1Loss(reduction=reduction)
        self.smooth_l1_loss = nn.SmoothL1Loss(reduction=reduction)
    
    def forward(self, pred, target, attention_weights=None):
        """
        计算损失
        
        参数:
            pred (Tensor): 预测值 [batch_size, 1]
            target (Tensor): 目标值 [batch_size, 1]
            attention_weights (dict): 注意力权重字典
            
        返回:
            loss (Tensor): 综合损失值
            loss_dict (dict): 各部分损失组成
        """
        # 计算MSE损失
        mse = self.mse_loss(pred, target)
        
        # 计算MAE损失
        mae = self.mae_loss(pred, target)
        
        # 计算Smooth L1损失
        smooth_l1 = self.smooth_l1_loss(pred, target)
        
        # 注意力正则化损失
        attention_loss = torch.tensor(0.0, device=pred.device)
        
        if attention_weights is not None and self.attention_weight > 0:
            # 对注意力权重进行正则化，鼓励关注不同的时间点
            for key, attn in attention_weights.items():
                # 修复：支持EDTP模型的tsa_attn和sta_attn键名
                if 'micro_attention' in key or 'time_attention' in key or 'tsa_attn' in key:
                    # TSA注意力通常已经是1.0，不需要过多正则化
                    # 处理时序注意力，鼓励分散注意力到不同时间点
                    if attn.dim() == 4:  # [batch_size, num_heads, seq_len, seq_len]
                        # 对于每个头的注意力，计算熵
                        for head_idx in range(attn.size(1)):
                            head_attn = attn[:, head_idx, :, :]  # [batch_size, seq_len, seq_len]
                            # 取最后一个时间步的注意力分布
                            last_step_attn = head_attn[:, -1, :]  # [batch_size, seq_len]
                            # 计算熵，高熵表示注意力更加分散
                            entropy = -torch.sum(last_step_attn * torch.log(last_step_attn + 1e-10), dim=1).mean()
                            # 使用熵的倒数作为正则化（鼓励高熵/分散注意力）
                            # 避免负损失：使用 max_entropy - entropy 形式
                            max_entropy = torch.log(torch.tensor(last_step_attn.size(1), dtype=torch.float, device=attn.device))
                            attention_loss = attention_loss + (max_entropy - entropy) / attn.size(1)
                    elif attn.dim() == 2:  # [batch_size, seq_len]
                        # 简化版本，直接计算熵
                        entropy = -torch.sum(attn * torch.log(attn + 1e-10), dim=1).mean()
                        max_entropy = torch.log(torch.tensor(attn.size(1), dtype=torch.float, device=attn.device))
                        attention_loss = attention_loss + (max_entropy - entropy)

                # 特别处理STA注意力：鼓励集中而非均匀
                elif 'sta_attn' in key or 'sta_attn_modulated' in key:
                    if attn.dim() == 4:  # [batch_size, num_heads, 1, seq_len]
                        # 计算平均注意力分布
                        attn_mean = attn.mean(dim=1).squeeze(1)  # [batch_size, seq_len]

                        # 计算熵：熵越小越集中
                        entropy = -torch.sum(attn_mean * torch.log(attn_mean + 1e-10), dim=1).mean()

                        # 鼓励低熵（集中分布）：直接使用熵作为损失
                        attention_loss = attention_loss + 0.2 * entropy
        
        # 计算总损失
        total_loss = (
            self.mse_weight * mse + 
            self.mae_weight * mae + 
            self.smooth_l1_weight * smooth_l1 + 
            self.attention_weight * attention_loss
        )
        
        # 创建损失字典，用于记录
        loss_dict = {
            'total_loss': total_loss.item(),
            'mse_loss': mse.item(),
            'mae_loss': mae.item(),
            'smooth_l1_loss': smooth_l1.item(),
            'attention_loss': attention_loss.item()
        }
        
        return total_loss, loss_dict

class FocalMSELoss(_Loss):
    """
    焦点MSE损失函数，针对大误差样本给予更高权重
    """
    
    def __init__(self, alpha=2.0, reduction='mean'):
        """
        初始化焦点MSE损失
        
        参数:
            alpha (float): 聚焦参数，较大值会更加关注难分类样本
            reduction (str): 'mean', 'sum', 'none'
        """
        super(FocalMSELoss, self).__init__(reduction=reduction)
        self.alpha = alpha
        
    def forward(self, pred, target):
        """
        计算焦点MSE损失
        
        参数:
            pred (Tensor): 预测值 [batch_size, 1]
            target (Tensor): 目标值 [batch_size, 1]
            
        返回:
            loss (Tensor): 损失值
        """
        # 计算MSE
        mse = F.mse_loss(pred, target, reduction='none')
        
        # 计算权重，误差越大，权重越高
        weights = torch.pow(mse, self.alpha / 2.0)
        
        # 应用权重
        focal_mse = weights * mse
        
        # 应用缩减
        if self.reduction == 'mean':
            return focal_mse.mean()
        elif self.reduction == 'sum':
            return focal_mse.sum()
        else:  # 'none'
            return focal_mse


class StratifiedWeightedLoss(_Loss):
    """
    分层加权损失函数 - 专为v12设计
    根据目标值的大小分层,对高值样本增加权重
    
    解决问题: 极值样本稀少(约10%),模型对其学习不足
    策略: 将样本分为低/中/高三层,高值层权重更大
    """
    
    def __init__(self, low_percentile=33, high_percentile=67,
                 low_weight=0.5, mid_weight=1.0, high_weight=2.0,
                 use_smooth_l1=True, reduction='mean'):
        """
        初始化分层加权损失
        
        参数:
            low_percentile: 低值层百分位阈值 (默认33%)
            high_percentile: 高值层百分位阈值 (默认67%)
            low_weight: 低值层权重
            mid_weight: 中值层权重
            high_weight: 高值层权重
            use_smooth_l1: 是否使用Smooth L1 (对异常值更鲁棒)
            reduction: 'mean', 'sum', 'none'
        """
        super(StratifiedWeightedLoss, self).__init__(reduction=reduction)
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
        self.low_weight = low_weight
        self.mid_weight = mid_weight
        self.high_weight = high_weight
        self.use_smooth_l1 = use_smooth_l1
        
    def forward(self, pred, target):
        """
        计算分层加权损失
        
        参数:
            pred: 预测值 [batch_size, 1]
            target: 目标值 [batch_size, 1]
            
        返回:
            loss: 加权损失值
        """
        # 计算目标值的分位数
        target_flat = target.view(-1)
        low_thresh = torch.quantile(target_flat, self.low_percentile / 100.0)
        high_thresh = torch.quantile(target_flat, self.high_percentile / 100.0)
        
        # 创建权重掩码
        weights = torch.ones_like(target)
        
        # 低值层
        low_mask = target <= low_thresh
        weights[low_mask] = self.low_weight
        
        # 中值层
        mid_mask = (target > low_thresh) & (target <= high_thresh)
        weights[mid_mask] = self.mid_weight
        
        # 高值层
        high_mask = target > high_thresh
        weights[high_mask] = self.high_weight
        
        # 计算基础损失
        if self.use_smooth_l1:
            # Smooth L1对异常值更鲁棒
            loss = F.smooth_l1_loss(pred, target, reduction='none')
        else:
            # MSE损失
            loss = F.mse_loss(pred, target, reduction='none')
        
        # 应用权重
        weighted_loss = loss * weights
        
        # 应用缩减
        if self.reduction == 'mean':
            return weighted_loss.mean()
        elif self.reduction == 'sum':
            return weighted_loss.sum()
        else:  # 'none'
            return weighted_loss, weights


class PeakAwareLoss(_Loss):
    """
    峰值感知损失 - 结合分层加权和额外的峰值惩罚
    专为v12模型设计
    """
    
    def __init__(self, peak_percentile=90, peak_weight=3.0,
                 stratified_weight=0.7, peak_penalty_weight=0.3,
                 reduction='mean'):
        """
        初始化峰值感知损失
        
        参数:
            peak_percentile: 峰值阈值百分位 (默认90%)
            peak_weight: 峰值样本权重
            stratified_weight: 分层损失权重
            peak_penalty_weight: 峰值惩罚权重
            reduction: 'mean', 'sum', 'none'
        """
        super(PeakAwareLoss, self).__init__(reduction=reduction)
        self.peak_percentile = peak_percentile
        self.peak_weight = peak_weight
        self.stratified_weight = stratified_weight
        self.peak_penalty_weight = peak_penalty_weight
        
        # 分层损失
        self.stratified_loss = StratifiedWeightedLoss(
            low_percentile=33,
            high_percentile=67,
            low_weight=0.5,
            mid_weight=1.0,
            high_weight=2.0,
            use_smooth_l1=True,
            reduction=reduction
        )
        
    def forward(self, pred, target):
        """
        计算峰值感知损失
        
        参数:
            pred: 预测值 [batch_size, 1]
            target: 目标值 [batch_size, 1]
            
        返回:
            loss: 总损失
            loss_dict: 损失组成字典
        """
        # 1. 分层加权损失
        stratified_loss_val = self.stratified_loss(pred, target)
        
        # 2. 峰值惩罚 - 对极值样本的预测误差额外惩罚
        target_flat = target.view(-1)
        peak_thresh = torch.quantile(target_flat, self.peak_percentile / 100.0)
        
        peak_mask = target >= peak_thresh
        
        if peak_mask.any():
            # 峰值样本的额外惩罚
            peak_pred = pred[peak_mask]
            peak_target = target[peak_mask]
            
            # 使用相对误差 (MAPE风格)
            relative_error = torch.abs((peak_pred - peak_target) / (peak_target + 1e-8))
            peak_penalty = relative_error.mean() * self.peak_weight
        else:
            peak_penalty = torch.tensor(0.0, device=pred.device)
        
        # 总损失
        total_loss = (self.stratified_weight * stratified_loss_val + 
                     self.peak_penalty_weight * peak_penalty)
        
        # 损失字典
        loss_dict = {
            'total_loss': total_loss.item(),
            'stratified_loss': stratified_loss_val.item(),
            'peak_penalty': peak_penalty.item() if isinstance(peak_penalty, torch.Tensor) else peak_penalty,
            'peak_samples': peak_mask.sum().item()
        }
        
        return total_loss, loss_dict


class ExtremeValueFocusedLoss(_Loss):
    """
    极值聚焦损失 - 专为v13设计
    激进策略:
    1. 对极值(>90%)使用5倍权重 (v12是3倍)
    2. 使用相对误差而非绝对误差
    3. 添加"上界突破奖励" - 鼓励预测大值
    """
    
    def __init__(self, extreme_percentile=90, extreme_weight=5.0,
                 relative_weight=0.6, absolute_weight=0.4,
                 breakthrough_bonus=0.2,
                 reduction='mean'):
        """
        初始化极值聚焦损失
        
        参数:
            extreme_percentile: 极值阈值 (默认90%)
            extreme_weight: 极值样本权重 (5倍)
            relative_weight: 相对误差权重
            absolute_weight: 绝对误差权重
            breakthrough_bonus: 上界突破奖励权重
            reduction: 'mean', 'sum', 'none'
        """
        super(ExtremeValueFocusedLoss, self).__init__(reduction=reduction)
        self.extreme_percentile = extreme_percentile
        self.extreme_weight = extreme_weight
        self.relative_weight = relative_weight
        self.absolute_weight = absolute_weight
        self.breakthrough_bonus = breakthrough_bonus
        
    def forward(self, pred, target):
        """
        计算极值聚焦损失
        
        参数:
            pred: 预测值 [batch_size, 1]
            target: 目标值 [batch_size, 1]
            
        返回:
            loss: 总损失
            loss_dict: 损失组成
        """
        # 1. 基础权重 - 根据目标值大小分配
        target_flat = target.view(-1)
        extreme_thresh = torch.quantile(target_flat, self.extreme_percentile / 100.0)
        
        weights = torch.ones_like(target)
        extreme_mask = target >= extreme_thresh
        weights[extreme_mask] = self.extreme_weight
        
        # 2. 相对误差损失 (对大值更敏感)
        relative_error = torch.abs((pred - target) / (target + 1e-8))
        relative_loss = (relative_error * weights).mean()
        
        # 3. 绝对误差损失 (Smooth L1)
        absolute_loss = F.smooth_l1_loss(pred * weights, target * weights, reduction='mean')
        
        # 4. 上界突破奖励
        # 鼓励预测值突破历史最大值,避免饱和
        if extreme_mask.any():
            extreme_pred = pred[extreme_mask]
            extreme_target = target[extreme_mask]
            
            # 如果预测值低于目标值,额外惩罚
            underestimate_mask = extreme_pred < extreme_target
            if underestimate_mask.any():
                underestimate_penalty = torch.abs(extreme_pred[underestimate_mask] - extreme_target[underestimate_mask]).mean()
                breakthrough_term = underestimate_penalty
            else:
                breakthrough_term = torch.tensor(0.0, device=pred.device)
        else:
            breakthrough_term = torch.tensor(0.0, device=pred.device)
        
        # 总损失
        total_loss = (self.relative_weight * relative_loss + 
                     self.absolute_weight * absolute_loss + 
                     self.breakthrough_bonus * breakthrough_term)
        
        # 损失字典
        loss_dict = {
            'total_loss': total_loss.item(),
            'relative_loss': relative_loss.item(),
            'absolute_loss': absolute_loss.item(),
            'breakthrough_term': breakthrough_term.item() if isinstance(breakthrough_term, torch.Tensor) else breakthrough_term,
            'extreme_samples': extreme_mask.sum().item(),
            'extreme_threshold': extreme_thresh.item()
        }

        return total_loss, loss_dict


class MultiTaskLoss(_Loss):
    """
    多任务损失函数 - 用于v20多任务模型
    任务1 (主任务): 微震KDE回归 (MSE + MAE + SmoothL1)
    任务2: 高能微震事件空间概率 (BCEWithLogits, 带正样本加权)
    任务3: 高支架阻力风险 (BCEWithLogits, 带正样本加权)
    """

    def __init__(self, main_weight=1.0, high_energy_weight=0.3,
                 support_risk_weight=0.3, high_energy_pos_weight=None,
                 support_risk_pos_weight=None, reduction='mean'):
        super(MultiTaskLoss, self).__init__(reduction=reduction)
        self.main_weight = main_weight
        self.high_energy_weight = high_energy_weight
        self.support_risk_weight = support_risk_weight

        # 主任务回归损失
        self.mse_loss = nn.MSELoss(reduction=reduction)
        self.mae_loss = nn.L1Loss(reduction=reduction)
        self.smooth_l1_loss = nn.SmoothL1Loss(reduction=reduction)

        # 分类损失 (带正样本权重以处理类别不平衡)
        he_pw = torch.tensor([high_energy_pos_weight]) if high_energy_pos_weight else None
        sr_pw = torch.tensor([support_risk_pos_weight]) if support_risk_pos_weight else None
        self.bce_high_energy = nn.BCEWithLogitsLoss(reduction=reduction, pos_weight=he_pw)
        self.bce_support_risk = nn.BCEWithLogitsLoss(reduction=reduction, pos_weight=sr_pw)

    def forward(self, pred, target, attention_weights=None):
        """
        参数:
            pred: dict {'main': [B, T], 'high_energy': [B, 1], 'support_risk': [B, 1]}
                  或 Tensor [B, T] (单任务兼容)
            target: dict {'main': [B], 'high_energy': [B], 'support_risk': [B]}
                    或 Tensor [B] (单任务兼容)
        """
        # 单任务兼容
        if not isinstance(pred, dict):
            mse = self.mse_loss(pred, target)
            mae = self.mae_loss(pred, target)
            smooth_l1 = self.smooth_l1_loss(pred, target)
            total = mse + 0.5 * mae + 0.3 * smooth_l1
            return total, {'total_loss': total.item(), 'mse_loss': mse.item()}

        # === 主任务: 回归 ===
        pred_main = pred['main'].squeeze()
        target_main = target['main'].squeeze()
        mse = self.mse_loss(pred_main, target_main)
        mae = self.mae_loss(pred_main, target_main)
        smooth_l1 = self.smooth_l1_loss(pred_main, target_main)
        main_loss = mse + 0.5 * mae + 0.3 * smooth_l1

        # === 任务2: 高能微震事件 ===
        pred_he = pred['high_energy'].squeeze()
        target_he = target['high_energy'].squeeze().float()
        he_loss = self.bce_high_energy(pred_he, target_he)

        # === 任务3: 高支架阻力风险 ===
        pred_sr = pred['support_risk'].squeeze()
        target_sr = target['support_risk'].squeeze().float()
        sr_loss = self.bce_support_risk(pred_sr, target_sr)

        # === 总损失 ===
        total = (self.main_weight * main_loss +
                 self.high_energy_weight * he_loss +
                 self.support_risk_weight * sr_loss)

        loss_dict = {
            'total_loss': total.item(),
            'main_loss': main_loss.item(),
            'mse_loss': mse.item(),
            'mae_loss': mae.item(),
            'smooth_l1_loss': smooth_l1.item(),
            'high_energy_loss': he_loss.item(),
            'support_risk_loss': sr_loss.item(),
        }

        return total, loss_dict


class MultiTaskLossV21(_Loss):
    """
    v21 多任务损失函数 — 双路径独立预测
    任务1 (主任务): 微震KDE回归 (MSE + 0.5*MAE + 0.3*SmoothL1)
    任务2: 高能微震事件分类 (BCEWithLogits, 带正样本加权)
    任务2a: 全局高能事件分类 (可选)
    任务2b: 区域高能事件分类 (可选)
    任务3: 支架阻力多步回归 (MSE)
    """

    def __init__(self, kde_weight=1.0, high_energy_weight=0.3,
                 support_weight=0.5, high_energy_pos_weight=None,
                 he_global_weight=0.0, he_regional_weight=0.0,
                 he_global_pos_weight=None, he_regional_pos_weight=None,
                 use_focal_loss=False, region_pos_rates=None,
                 reduction='mean'):
        super(MultiTaskLossV21, self).__init__(reduction=reduction)
        self.kde_weight = kde_weight
        self.high_energy_weight = high_energy_weight
        self.support_weight = support_weight
        self.he_global_weight = he_global_weight
        self.he_regional_weight = he_regional_weight

        # KDE 回归损失组件
        self.mse_loss = nn.MSELoss(reduction=reduction)
        self.mae_loss = nn.L1Loss(reduction=reduction)
        self.smooth_l1_loss = nn.SmoothL1Loss(reduction=reduction)

        # 高能事件分类损失 (fine-level)
        he_pw = torch.tensor([high_energy_pos_weight]) if high_energy_pos_weight is not None else None
        self.bce_high_energy = nn.BCEWithLogitsLoss(reduction=reduction, pos_weight=he_pw)

        # 全局高能事件分类损失
        if he_global_weight > 0:
            if use_focal_loss:
                self.bce_he_global = FocalBCEWithLogitsLoss(gamma=2.0, alpha=0.6, reduction=reduction)
            else:
                he_g_pw = torch.tensor([he_global_pos_weight]) if he_global_pos_weight is not None else None
                self.bce_he_global = nn.BCEWithLogitsLoss(reduction=reduction, pos_weight=he_g_pw)

        # 区域高能事件分类损失
        if he_regional_weight > 0:
            if use_focal_loss and region_pos_rates is not None:
                self.bce_he_regional = RegionWeightedFocalBCE(
                    gamma=2.0, region_pos_rates=region_pos_rates)
            elif use_focal_loss:
                self.bce_he_regional = FocalBCEWithLogitsLoss(gamma=2.0, alpha=0.75, reduction=reduction)
            else:
                he_r_pw = torch.tensor([he_regional_pos_weight]) if he_regional_pos_weight is not None else None
                self.bce_he_regional = nn.BCEWithLogitsLoss(reduction=reduction, pos_weight=he_r_pw)
            self.spatial_smoothness = SpatialSmoothnessLoss(weight=0.1)

        # 支架回归损失
        self.support_mse = nn.MSELoss(reduction=reduction)

    def forward(self, pred, target, attention_weights=None):
        """
        参数:
            pred: dict {'main': [B, T], 'high_energy': [B, 1],
                        'he_global': [B, 1], 'he_regional': [B, n_regions],
                        'support_pred': [B, pred_days]}
                  或 Tensor [B, T] (单任务兼容)
            target: dict {'main': [B], 'high_energy': [B],
                          'he_global': [B, 1], 'he_regional': [B, n_regions],
                          'support_pred': [B, pred_days]}
                    或 Tensor [B] (单任务兼容)
        """
        # 单任务兼容
        if not isinstance(pred, dict):
            mse = self.mse_loss(pred, target)
            mae = self.mae_loss(pred, target)
            smooth_l1 = self.smooth_l1_loss(pred, target)
            total = mse + 0.5 * mae + 0.3 * smooth_l1
            return total, {'total_loss': total.item(), 'mse_loss': mse.item()}

        # === 任务1: KDE 回归 ===
        pred_main = pred['main'].squeeze()
        target_main = target['main'].squeeze()
        mse = self.mse_loss(pred_main, target_main)
        mae = self.mae_loss(pred_main, target_main)
        smooth_l1 = self.smooth_l1_loss(pred_main, target_main)
        kde_loss = mse + 0.5 * mae + 0.3 * smooth_l1

        # === 任务2: 高能微震事件分类 (fine-level) ===
        pred_he = pred['high_energy'].squeeze()
        target_he = target['high_energy'].squeeze().float()
        he_loss = self.bce_high_energy(pred_he, target_he)

        # === 任务2a: 全局高能事件分类 (可选) ===
        he_global_loss = torch.tensor(0.0, device=kde_loss.device)
        if self.he_global_weight > 0 and 'he_global' in pred:
            pred_g = pred['he_global'].squeeze()
            target_g = target['he_global'].squeeze().float()
            he_global_loss = self.bce_he_global(pred_g, target_g)

        # === 任务2b: 区域高能事件分类 (可选) ===
        he_regional_loss = torch.tensor(0.0, device=kde_loss.device)
        if self.he_regional_weight > 0 and 'he_regional' in pred:
            pred_r = pred['he_regional']
            target_r = target['he_regional'].float()
            he_regional_loss = self.bce_he_regional(pred_r, target_r)
            # 空间平滑正则: 惩罚孤立预测
            if hasattr(self, 'spatial_smoothness'):
                he_regional_loss = he_regional_loss + self.spatial_smoothness(pred_r)

        # === 任务3: 支架阻力多步回归 (可选) ===
        if 'support_pred' in pred and self.support_weight > 0:
            pred_support = pred['support_pred']
            target_support = target['support_pred'].float()
            support_loss = self.support_mse(pred_support, target_support)
        else:
            support_loss = torch.tensor(0.0, device=kde_loss.device)

        # === 总损失 ===
        total = (self.kde_weight * kde_loss +
                 self.high_energy_weight * he_loss +
                 self.he_global_weight * he_global_loss +
                 self.he_regional_weight * he_regional_loss +
                 self.support_weight * support_loss)

        loss_dict = {
            'total_loss': total.item(),
            'kde_loss': kde_loss.item(),
            'mse_loss': mse.item(),
            'mae_loss': mae.item(),
            'smooth_l1_loss': smooth_l1.item(),
            'high_energy_loss': he_loss.item(),
            'he_global_loss': he_global_loss.item(),
            'he_regional_loss': he_regional_loss.item(),
            'support_loss': support_loss.item(),
        }

        return total, loss_dict


class SupportRegressionLoss(_Loss):
    """
    支架阻力多步回归损失 — 独立于微震路径使用。
    Huber loss + 按步衰减权重，对异常值比 MSE 更鲁棒。
    """

    def __init__(self, pred_days=3, step_weights=None, delta=1.0, reduction='mean'):
        super(SupportRegressionLoss, self).__init__(reduction=reduction)
        if step_weights is None:
            # 线性衰减权重，从1.0到0.5，适配任意步数
            step_weights = [1.0 - 0.5 * i / max(pred_days - 1, 1) for i in range(pred_days)]
        self.register_buffer('step_weights', torch.tensor(step_weights, dtype=torch.float32))
        self.delta = delta

    def forward(self, pred, target):
        """
        参数:
            pred:   [B, pred_days]
            target: [B, pred_days]
        返回:
            loss, loss_dict
        """
        huber = F.smooth_l1_loss(pred, target, beta=self.delta, reduction='none')  # [B, pred_days]
        weighted = huber * self.step_weights.to(huber.device)

        if self.reduction == 'mean':
            loss = weighted.mean()
        elif self.reduction == 'sum':
            loss = weighted.sum()
        else:
            loss = weighted

        with torch.no_grad():
            per_step_mse = ((pred - target) ** 2).mean(dim=0)

        loss_dict = {
            'support_loss': loss.item() if isinstance(loss, torch.Tensor) and loss.dim() == 0 else 0.0,
        }
        for d in range(pred.shape[1]):
            loss_dict[f'support_mse_step{d+1}'] = per_step_mse[d].item()

        return loss, loss_dict
        for d in range(pred.shape[1]):
            loss_dict[f'support_mse_step{d+1}'] = per_step_mse[d].item()

        return loss, loss_dict
