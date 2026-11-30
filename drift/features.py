"""逐通道漂移特征提供器：把已有漂移检测模块的输出整理成门控网络的输入。

门控网络每个通道的输入为::

    z_j = [D_KS,j, δ_j, b_j]

* ``D_KS,j``：通道 j 的 KS 统计量，来自 ``drift.ks.ChannelKSDetector``。
  该模块目前只在"整段测试集 vs 训练参考"的粒度上提供统计量（静态、非因果），
  因此这里把它当作静态通道特征使用（可通过 ``ks_statistics=None`` 关闭，对应位置填 0）。
* ``δ_j``：标准化均值偏移 ``|mu_t,j - mu_ref,j| / (sigma_ref,j + eps)``，逐窗口在线计算。
* ``b_j``：最近 K 个窗口均值的归一化线性斜率，逐窗口在线计算。

δ 与 b 直接复用 ``drift.drift_type.ChannelDriftTypeDetector``（不重新实现），
参考均值 / 标准差也与 KS 模块使用同一份训练参考数据。
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np
import torch

from drift.drift_type import ChannelDriftTypeDetector

ArrayLike = Union[np.ndarray, torch.Tensor]

FEATURE_NAMES = ("ks_statistic", "normalized_shift", "normalized_slope")


class DriftFeatureProvider:
    """把漂移统计量组装成门控输入 z_j（形状 ``[C, 3]`` / ``[B, C, 3]``）。

    参数：
        reference_mean / reference_std: 训练阶段逐通道参考均值 / 标准差。
        ks_statistics: 可选的逐通道 KS 统计量（长度 C）。为 None 时该特征位置填 0，
            并通过 ``ks_available`` 标记出来，避免伪造数据。
        config: 传给 ``ChannelDriftTypeDetector`` 的配置（复用 ``TEST.DRIFT_TYPE``）。
        feature_clip: 特征裁剪阈值，避免近常数通道产生过大的数值影响共享 MLP。
    """

    def __init__(
        self,
        reference_mean: ArrayLike,
        reference_std: ArrayLike,
        ks_statistics: Optional[ArrayLike] = None,
        config=None,
        feature_clip: float = 10.0,
    ) -> None:
        self.detector = ChannelDriftTypeDetector(reference_mean, reference_std, config=config)
        self.feature_clip = float(feature_clip)
        self.ks_available = ks_statistics is not None

        n_channels = self.detector.n_channels
        if ks_statistics is None:
            ks = np.zeros(n_channels, dtype=np.float64)
        else:
            ks = np.asarray(ks_statistics, dtype=np.float64).ravel()
            if ks.size != n_channels:
                raise ValueError(
                    f"ks_statistics 的长度为 {ks.size}，与通道数 {n_channels} 不一致"
                )
            # NaN / Inf 视为该通道没有可用的 KS 统计量
            ks = np.where(np.isfinite(ks), ks, 0.0)
        self._ks = np.clip(ks, -self.feature_clip, self.feature_clip)

    @classmethod
    def from_reference_data(
        cls,
        reference_data,
        ks_statistics: Optional[ArrayLike] = None,
        config=None,
        feature_clip: float = 10.0,
    ) -> "DriftFeatureProvider":
        """用训练阶段参考数据 ``[N, C]`` / ``[B, L, C]`` 构造（统计量与 KS 模块一致）。"""
        detector = ChannelDriftTypeDetector.from_reference_data(reference_data, config=config)
        return cls(
            detector.reference_mean,
            detector.reference_std,
            ks_statistics=ks_statistics,
            config=config,
            feature_clip=feature_clip,
        )

    # ------------------------------------------------------------------ 属性
    @property
    def n_channels(self) -> int:
        return self.detector.n_channels

    @property
    def feature_dim(self) -> int:
        return len(FEATURE_NAMES)

    @property
    def ks_statistics(self) -> np.ndarray:
        return self._ks.copy()

    def reset(self) -> None:
        """清空漂移历史（KS 静态特征保留）。"""
        self.detector.reset()

    # ------------------------------------------------------------------ 更新
    def update(self, window) -> np.ndarray:
        """处理一个窗口，返回 ``[C, 3]`` 的特征矩阵。"""
        result = self.detector.update(window)
        return self._assemble(result)

    def update_batch(self, windows) -> np.ndarray:
        """处理一个 batch 的窗口（``[B, L, C]``，按时间顺序），返回 ``[B, C, 3]``。"""
        results = self.detector.update_batch(windows)
        return np.stack([self._assemble(result) for result in results], axis=0)

    def _assemble(self, result: Dict[str, list]) -> np.ndarray:
        shift = np.asarray(result["normalized_shift"], dtype=np.float64)
        slope = np.asarray(result["normalized_slope"], dtype=np.float64)

        # NaN / Inf（历史不足、无效通道）统一置 0，避免污染共享 MLP 的参数
        shift = np.nan_to_num(shift, nan=0.0, posinf=self.feature_clip, neginf=-self.feature_clip)
        slope = np.nan_to_num(slope, nan=0.0, posinf=self.feature_clip, neginf=-self.feature_clip)

        features = np.stack([self._ks, shift, slope], axis=1)
        return np.clip(features, -self.feature_clip, self.feature_clip)
