"""逐通道门控网络（Channel-wise Gating）。

门控网络只负责控制 SANA 修正量 ΔX 的 **大小**，不学习修正方向；修正方向仍由 SANA
原有的时空建模模块决定。每个通道独立输入自己的漂移特征 z_j，共享同一套 MLP 参数：

    g_j = Sigmoid(MLP(z_j)),      G = [g_1, ..., g_C] ∈ R^(1×1×C)
    X'  = X + G ⊙ ΔX

形状约定（与 CANDI 的数据流一致）：
* ``features`` = ``[C, F]``  → ``G`` = ``[1, 1, C]``（同一个 batch 内所有窗口共享）；
* ``features`` = ``[B, C, F]`` → ``G`` = ``[B, 1, C]``（逐窗口特征时使用）。

门控值按通道广播到 ``[B, L, C]``，因此同一通道的所有时间步共享同一个门控值，
不同通道可以有不同的门控值。
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class ChannelWiseGate(nn.Module):
    """基于通道级漂移特征的共享 MLP 门控网络。

    参数：
        input_dim: 每个通道的漂移特征维数（默认 3：KS 统计量、标准化均值偏移、归一化斜率）。
        hidden_dim: MLP 隐藏层宽度（参数量 ≈ input_dim × hidden_dim + hidden_dim）。
        init_bias: 输出层偏置初值。门控初始值 ≈ sigmoid(init_bias)，
            默认 2.0 → ≈ 0.88，即初始时几乎放行 SANA 原有的修正量。
        output_std: 输出层权重初始化标准差（取小值，使初始门控在各通道间近似相同，
            同时保证 MLP 的所有层在第一轮反向传播时都能拿到非零梯度）。
    """

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 16,
        init_bias: float = 2.0,
        output_std: float = 0.01,
    ) -> None:
        super().__init__()
        if not isinstance(input_dim, int) or input_dim < 1:
            raise ValueError(f"input_dim 必须是 >= 1 的整数，实际为 {input_dim!r}")
        if not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError(f"hidden_dim 必须是 >= 1 的整数，实际为 {hidden_dim!r}")

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.init_bias = float(init_bias)

        # 门控的构造与初始化放在 fork_rng 中：不消耗全局随机流，
        # 保证"开门控 / 关门控"的 A/B 对比中 SANA 其余部分（尤其是随后创建的 sana_out）
        # 的初始化与不挂门控时完全一致；同时用本地 generator 让门控初始化可复现。
        with torch.random.fork_rng(devices=[]):
            self.mlp = nn.Sequential(
                nn.Linear(self.input_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, 1),
            )
            generator = torch.Generator().manual_seed(0)
            for layer in (self.mlp[0], self.mlp[2]):
                bound = 1.0 / float(layer.in_features) ** 0.5
                nn.init.uniform_(layer.weight, -bound, bound, generator=generator)
                nn.init.uniform_(layer.bias, -bound, bound, generator=generator)
            # 输出层：小权重 + 正偏置 → 初始门控 ≈ sigmoid(init_bias)，几乎放行原修正量，
            # 同时保证所有层在第一轮反向传播时都能拿到非零梯度。
            nn.init.normal_(self.mlp[2].weight, std=float(output_std), generator=generator)
            nn.init.constant_(self.mlp[2].bias, self.init_bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """由漂移特征生成门控权重 G（形状 ``[1, 1, C]`` 或 ``[B, 1, C]``）。"""
        if not isinstance(features, torch.Tensor):
            raise TypeError(f"features 必须是 torch.Tensor，实际为 {type(features)!r}")
        if features.dim() not in (2, 3):
            raise ValueError(
                f"features 必须是 [C, F] 或 [B, C, F]，实际为 {features.dim()} 维，"
                f"shape={tuple(features.shape)}"
            )
        if features.shape[-1] != self.input_dim:
            raise ValueError(
                f"features 的特征维为 {features.shape[-1]}，与 input_dim={self.input_dim} 不一致"
            )

        logits = self.mlp(features)  # [C, 1] 或 [B, C, 1]
        gates = torch.sigmoid(logits)

        if features.dim() == 2:
            return gates.view(1, 1, -1)  # [1, 1, C]
        return gates.squeeze(-1).unsqueeze(1)  # [B, C] -> [B, 1, C]

    def apply(self, delta: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """返回 ``G ⊙ ΔX``，形状与 ``delta``（``[B, L, C]``）一致。"""
        if delta.dim() != 3:
            raise ValueError(f"delta 必须是 [B, L, C]，实际 shape={tuple(delta.shape)}")

        # 特征与修正量保持在同一设备/精度上（特征来自 CPU 上的漂移统计量时只做一次搬运）
        features = features.to(device=delta.device, dtype=delta.dtype)
        gate = self.forward(features)

        if gate.shape[-1] != delta.shape[-1]:
            raise ValueError(
                f"门控的通道数为 {gate.shape[-1]}，与 ΔX 的通道数 {delta.shape[-1]} 不一致"
            )
        if gate.shape[0] not in (1, delta.shape[0]):
            raise ValueError(
                f"门控的 batch 维为 {gate.shape[0]}，无法广播到 ΔX 的 batch 维 {delta.shape[0]}"
            )
        return delta * gate


class KSDriftModulation(nn.Module):
    """基于 KS 统计量的分布漂移感知调制（无参数、不参与梯度）。

    逐通道归一化漂移强度::

        r_j = clip((D_KS,j - tau1) / (tau2 - tau1), 0, 1)

    门控调制项::

        G_effective = G_base ⊙ (1 + alpha * R)

    其中 ``G_base`` 是 SANA 原有的可学习通道门控（``tanh(gating)``），
    ``alpha`` 控制漂移信息的影响强度；``R`` 只由 KS 统计量决定，**不参与反向传播**。

    行为：
        * ``D_KS,j <= tau1`` → ``r_j = 0`` → 调制项 = 1（保持原修正强度）；
        * ``D_KS,j >= tau2`` → ``r_j = 1`` → 调制项 = ``1 + alpha``（按比例增强）；
        * 中间区间线性插值。
    """

    def __init__(self, tau1: float = 0.1, tau2: float = 0.5, alpha: float = 0.5) -> None:
        super().__init__()
        if not np.isfinite(tau1) or not np.isfinite(tau2):
            raise ValueError(f"tau1/tau2 必须是有限数，实际为 {tau1!r}/{tau2!r}")
        if not float(tau2) > float(tau1):
            raise ValueError(f"必须满足 tau2 > tau1，实际为 tau1={tau1!r}, tau2={tau2!r}")
        if not np.isfinite(alpha) or float(alpha) < 0.0:
            raise ValueError(f"alpha 必须是有限非负数，实际为 {alpha!r}")

        self.tau1 = float(tau1)
        self.tau2 = float(tau2)
        self.alpha = float(alpha)
        self.last_strength: Optional[torch.Tensor] = None  # 便于调试查看 R

    def strength(self, ks_statistics) -> torch.Tensor:
        """把逐通道 KS 统计量映射为漂移强度 ``R``（值域 [0, 1]，不参与梯度）。"""
        if isinstance(ks_statistics, torch.Tensor):
            values = ks_statistics.detach().to(dtype=torch.float32).clone()
        else:
            values = torch.as_tensor(np.asarray(ks_statistics, dtype=np.float32))
        if values.dim() not in (1, 2):
            raise ValueError(
                f"KS 统计量必须是 [C] 或 [B, C]，实际 shape={tuple(values.shape)}"
            )
        values = torch.nan_to_num(values, nan=0.0, posinf=self.tau2, neginf=0.0)
        strength = (values - self.tau1) / (self.tau2 - self.tau1)
        strength = strength.clamp(0.0, 1.0)
        self.last_strength = strength
        return strength

    def modulation(self, ks_statistics) -> torch.Tensor:
        """返回调制系数 ``1 + alpha * R``，形状 ``[1, 1, C]`` 或 ``[B, 1, C]``。"""
        strength = self.strength(ks_statistics)
        modulation = 1.0 + self.alpha * strength
        if strength.dim() == 1:
            return modulation.view(1, 1, -1)
        return modulation.unsqueeze(1)

    def forward(self, delta: torch.Tensor, ks_statistics) -> torch.Tensor:
        """返回 ``(1 + alpha * R) ⊙ ΔX``，形状与 ``delta``（``[B, L, C]``）一致。"""
        if delta.dim() != 3:
            raise ValueError(f"delta 必须是 [B, L, C]，实际 shape={tuple(delta.shape)}")

        modulation = self.modulation(ks_statistics).to(device=delta.device, dtype=delta.dtype)
        if modulation.shape[-1] != delta.shape[-1]:
            raise ValueError(
                f"KS 统计量的通道数为 {modulation.shape[-1]}，"
                f"与 ΔX 的通道数 {delta.shape[-1]} 不一致"
            )
        if modulation.shape[0] not in (1, delta.shape[0]):
            raise ValueError(
                f"KS 统计量的 batch 维为 {modulation.shape[0]}，"
                f"无法广播到 ΔX 的 batch 维 {delta.shape[0]}"
            )
        return delta * modulation
