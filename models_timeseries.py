"""
时间序列扩散模型 - DiT for Time Series with Cross-Attention
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict


def modulate(x, shift, scale):
    """应用仿射变换: out = x * (1 + scale) + shift"""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """扩散步时间嵌入器"""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size

        # 正弦位置编码
        self.time_dim = hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.SiLU(),
            nn.Linear(hidden_size * 4, hidden_size)
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (B,) 时间步索引 [0, num_timesteps)

        Returns:
            emb: (B, hidden_size) 时间嵌入
        """
        # 创建位置编码
        device = t.device
        half_dim = self.time_dim // 2
        emb = torch.arange(half_dim, device=device, dtype=torch.float32)
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1) * emb
        emb = torch.exp(-emb)  # (half_dim,)

        # 应用sin/cos
        emb = t[:, None] * emb[None, :]  # (B, half_dim)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)  # (B, hidden_size)

        emb = self.mlp(emb)  # (B, hidden_size)
        return emb


class FinalLayer(nn.Module):
    """最终输出层"""

    def __init__(self, hidden_size: int, out_channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, hidden_size, p)

        Returns:
            out: (B, out_channels, p)
        """
        # x: (B, hidden_size, p) -> (B, p, hidden_size)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.linear(x)
        # (B, p, out_channels) -> (B, out_channels, p)
        x = x.transpose(1, 2)
        return x


class MLPBlock(nn.Module):
    """MLP块"""

    def __init__(self, hidden_size: int, mlp_ratio: float = 4.0):
        super().__init__()
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, hidden_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DiTBlockWithCrossAttn(nn.Module):
    """
    DiT块，包含自注意和交叉注意机制
    """

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads

        # 自注意
        self.norm1 = nn.LayerNorm(hidden_size)
        self.self_attn = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            batch_first=False,  # (T, B, D)
            dropout=0.1
        )

        # 交叉注意（条件）
        self.norm2 = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            batch_first=False,
            dropout=0.1
        )

        # MLP
        self.norm3 = nn.LayerNorm(hidden_size)
        self.mlp = MLPBlock(hidden_size, mlp_ratio)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        x_mask: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: (B, D, p) 目标嵌入
            context: (B, D, p) 条件嵌入
            x_mask: 可选的注意力掩码
            context_mask: 可选的条件掩码

        Returns:
            out: (B, D, p)
        """
        # 自注意（在目标内部）
        # (B, D, p) -> (p, B, D) for MultiheadAttention
        x_t = x.transpose(0, 2)  # (p, B, D)
        x_norm = self.norm1(x_t)

        attn_out, _ = self.self_attn(
            x_norm, x_norm, x_norm,
            attn_mask=x_mask
        )
        x_t = x_t + attn_out

        # 交叉注意（查询来自目标，key/value来自条件）
        # context: (B, D, p) -> (p, B, D)
        context_t = context.transpose(0, 2)  # (p, B, D)

        x_norm = self.norm2(x_t)
        context_norm = self.norm2(context_t)

        cross_attn_out, _ = self.cross_attn(
            query=x_norm,
            key=context_norm,
            value=context_norm,
            attn_mask=context_mask
        )
        x_t = x_t + cross_attn_out

        # MLP
        x_norm = self.norm3(x_t)
        x_t = x_t + self.mlp(x_norm)

        # (p, B, D) -> (B, D, p)
        x = x_t.transpose(0, 2)

        return x


class DiTTimeSeries(nn.Module):
    """
    Diffusion Transformer for Time Series with Cross-Attention

    处理多变量时间序列生成任务，支持条件变量。
    """

    def __init__(
        self,
        seq_len: int,
        num_targets: int,
        num_conditions: int,
        hidden_size: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        learn_sigma: bool = True
    ):
        """
        Args:
            seq_len: 序列长度 (p)
            num_targets: 目标变量数 (k)
            num_conditions: 条件变量数 (l)
            hidden_size: 隐藏维度 (D)
            depth: Transformer深度
            num_heads: 多头数
            mlp_ratio: MLP隐层比例
            dropout: Dropout比例
            learn_sigma: 是否学习方差
        """
        super().__init__()
        self.seq_len = seq_len
        self.num_targets = num_targets
        self.num_conditions = num_conditions
        self.hidden_size = hidden_size
        self.depth = depth
        self.learn_sigma = learn_sigma

        # 时间步嵌入
        self.time_embedder = TimestepEmbedder(hidden_size)

        # 目标变量嵌入
        # 输入: (B, k, p) -> (B, D, p)
        self.targets_embedder = nn.Linear(num_targets, hidden_size)

        # 条件变量嵌入
        # 输入: (B, l, p) -> (B, D, p)
        self.conditions_embedder = nn.Linear(num_conditions, hidden_size)

        # 位置编码（可选，针对时间步）
        self.pos_embed = nn.Parameter(torch.randn(1, hidden_size, seq_len) * 0.02)

        # Transformer块
        self.blocks = nn.ModuleList([
            DiTBlockWithCrossAttn(hidden_size, num_heads, mlp_ratio)
            for _ in range(depth)
        ])

        # 最终输出
        out_channels = num_targets * 2 if learn_sigma else num_targets
        self.final_layer = FinalLayer(hidden_size, out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        """权重初始化"""
        # 标准权重初始化
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            x_t: (B, k, p) 加噪后的目标变量
            t: (B,) 扩散时间步
            condition: (B, l, p) 条件变量

        Returns:
            out: (B, k, p) 或 (B, 2k, p) if learn_sigma
        """
        B, k, p = x_t.shape

        # 嵌入
        # (B, k, p) -> (B, D, p)
        x_emb = self.targets_embedder(x_t.transpose(1, 2)).transpose(1, 2)

        # (B, l, p) -> (B, D, p)
        c_emb = self.conditions_embedder(condition.transpose(1, 2)).transpose(1, 2)

        # 时间步嵌入 (B,) -> (B, D)
        t_emb = self.time_embedder(t)

        # 添加位置编码
        x = x_emb + self.pos_embed

        # 通过Transformer块
        for block in self.blocks:
            x = block(x, c_emb)

        # 最终输出层
        out = self.final_layer(x)

        return out  # (B, k, p) 或 (B, 2k, p)


class DiTTimeSeriesConfig:
    """配置类"""

    def __init__(
        self,
        seq_len: int = 48,
        num_targets: int = 4,
        num_conditions: int = 3,
        hidden_size: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        model_type: str = "DiT-S"
    ):
        self.seq_len = seq_len
        self.num_targets = num_targets
        self.num_conditions = num_conditions

        # 根据model_type设置超参数
        model_configs = {
            "DiT-S": {"hidden_size": 384, "depth": 12, "num_heads": 6},
            "DiT-B": {"hidden_size": 768, "depth": 12, "num_heads": 12},
            "DiT-L": {"hidden_size": 1024, "depth": 24, "num_heads": 16},
            "DiT-XL": {"hidden_size": 1152, "depth": 28, "num_heads": 16},
        }

        if model_type in model_configs:
            cfg = model_configs[model_type]
            self.hidden_size = cfg["hidden_size"]
            self.depth = cfg["depth"]
            self.num_heads = cfg["num_heads"]
        else:
            self.hidden_size = hidden_size
            self.depth = depth
            self.num_heads = num_heads

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'seq_len': self.seq_len,
            'num_targets': self.num_targets,
            'num_conditions': self.num_conditions,
            'hidden_size': self.hidden_size,
            'depth': self.depth,
            'num_heads': self.num_heads,
        }


def create_dit_timeseries(config: DiTTimeSeriesConfig, **kwargs) -> DiTTimeSeries:
    """创建DiT模型"""
    return DiTTimeSeries(
        seq_len=config.seq_len,
        num_targets=config.num_targets,
        num_conditions=config.num_conditions,
        hidden_size=config.hidden_size,
        depth=config.depth,
        num_heads=config.num_heads,
        **kwargs
    )
