"""逐通道 Kolmogorov-Smirnov（KS）漂移检测模块。

对多变量时间序列的每个通道 j 分别计算训练阶段参考数据与当前测试数据的经验
累积分布函数（ECDF）之间的最大距离：

    D_j = sup_x |F_ref,j(x) - F_test,j(x)|

* F_ref,j：参考数据（来自训练阶段）中第 j 个通道的 ECDF
* F_test,j：当前测试窗口中第 j 个通道的 ECDF
* D_j：第 j 个通道的 KS 统计量

设计约束（与 CANDI 的集成方式保持一致）：
* 每个通道独立计算，绝不把多个通道展平后混合成一个样本集合；
* 参考分布只在测试开始前计算一次，之后在每个测试窗口上复用；
* 本模块只输出统计量，不参与 FPM / SANA / 异常评分 / 测试时参数更新，
  KS 结果不用于决定是否发生漂移，也不用于模型更新。

数据形状约定（与 CANDI 的 ``TSDataset`` 一致）：
* ``[N, C]``：C 个通道、N 个时间步（或样本）；
* ``[B, L, C]``：B 个窗口、窗口长度 L、通道数 C；
  该形状只在 batch 维与时间维上展平为 ``[B * L, C]``，通道维始终保持独立。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

import numpy as np
import torch
from scipy.stats import ks_2samp

ArrayLike = Union[np.ndarray, torch.Tensor]

# compute() 的返回值中每个键对应的列表长度均为通道数 C
KS_RESULT_KEYS = (
    "ks_statistic",
    "p_value",
    "valid",
    "reference_sample_count",
    "test_sample_count",
)


def _to_numpy(data: ArrayLike, name: str) -> np.ndarray:
    """把 NumPy 数组 / PyTorch Tensor 安全地转换成可参与统计计算的 NumPy 数组。"""
    if isinstance(data, torch.Tensor):
        # detach + cpu：兼容 requires_grad / GPU 上的张量，且不修改原张量
        data = data.detach().cpu().numpy()
    elif not isinstance(data, np.ndarray):
        raise TypeError(
            f"{name} 必须是 numpy.ndarray 或 torch.Tensor，实际类型为 {type(data)!r}"
        )

    if not np.issubdtype(data.dtype, np.floating):
        # 整数 / 布尔输入统一转成浮点，便于后续用 np.isfinite 做有效性检查
        data = data.astype(np.float64)
    return data


def _to_channel_matrix(data: ArrayLike, name: str) -> np.ndarray:
    """把 ``[N, C]`` 或 ``[B, L, C]`` 输入转换成按通道汇总的 ``[N', C]`` 矩阵。

    ``[B, L, C]`` 只在 batch 维与时间维上展平，通道维保持独立，
    因此不会把不同通道的样本混到一个 ECDF 里。
    """
    data = _to_numpy(data, name)

    if data.ndim == 2:  # [N, C]
        return data
    if data.ndim == 3:  # [B, L, C] -> [B * L, C]
        batch, length, channels = data.shape
        return data.reshape(batch * length, channels)

    raise ValueError(
        f"{name} 的维度必须是 2（[N, C]）或 3（[B, L, C]），实际为 {data.ndim} 维，"
        f"shape={data.shape}。若只有单通道，请显式 reshape 成 [N, 1]。"
    )


class ChannelKSDetector:
    """逐通道 KS 统计量计算器。

    典型用法一（整段数据一次性比较，参考分布只计算一次）::

        detector = ChannelKSDetector(min_samples=30)
        results = detector.compute(reference_data=X_train, test_data=X_test)

    典型用法二（先固定参考数据，再在每个测试窗口上复用）::

        detector = ChannelKSDetector(min_samples=30).set_reference(X_train)
        for x_test in test_windows:
            results = detector.compute(test_data=x_test)

    参数：
        min_samples:
            每个通道上参考数据与测试数据各自所需的最少有效（有限值）样本数。
            任一通道不足该数量时，该通道 ``valid=False``，KS 统计量与 p 值置为 NaN，
            避免用极少样本静默给出不可靠的统计量。
        method:
            传给 ``scipy.stats.ks_2samp`` 的 ``method``。默认 ``"asymp"``：
            在大样本（CANDI 的整段测试集可达 10^5 量级）下更快且不因大量并列值报警。
    """

    def __init__(self, min_samples: int = 30, method: str = "asymp") -> None:
        if not isinstance(min_samples, (int, np.integer)) or int(min_samples) < 2:
            raise ValueError(f"min_samples 必须是 >= 2 的整数，实际为 {min_samples!r}")
        if method not in ("auto", "exact", "asymp"):
            raise ValueError(
                f"method 必须是 'auto' / 'exact' / 'asymp' 之一，实际为 {method!r}"
            )
        self.min_samples = int(min_samples)
        self.method = method

        # 参考数据按通道保存为一维数组（已剔除 NaN / Inf），长度等于通道数 C
        self._reference: Optional[List[np.ndarray]] = None

    # ------------------------------------------------------------------ 参考数据
    def set_reference(self, reference_data: ArrayLike) -> "ChannelKSDetector":
        """保存（并预先清洗）训练阶段的参考数据，返回自身以便链式调用。

        ``reference_data`` 形状为 ``[N, C]`` 或 ``[B, L, C]``，C 由数据本身推断。
        参考数据的 ECDF 只在这里计算一次，供后续所有测试窗口复用。
        """
        matrix = _to_channel_matrix(reference_data, "reference_data")
        if matrix.shape[0] == 0:
            raise ValueError("reference_data 为空（没有可用的时间步/样本）")

        finite = np.isfinite(matrix)  # (N', C)，同时过滤 NaN 与 ±Inf
        self._reference = [matrix[finite[:, j], j] for j in range(matrix.shape[1])]
        return self

    @property
    def n_channels(self) -> Optional[int]:
        """参考数据的通道数；尚未调用 ``set_reference`` 时为 None。"""
        return None if self._reference is None else len(self._reference)

    @property
    def reference_sample_count(self) -> Optional[List[int]]:
        """每个通道在参考数据中的有效（有限值）样本数。"""
        if self._reference is None:
            return None
        return [int(len(ref_j)) for ref_j in self._reference]

    # ------------------------------------------------------------------ 统计量
    def compute(
        self,
        reference_data: Optional[ArrayLike] = None,
        test_data: Optional[ArrayLike] = None,
    ) -> Dict[str, List]:
        """计算每个通道的 KS 统计量。

        参数：
            reference_data: 参考数据。若已通过 ``set_reference`` 固定过参考数据，
                可以传 None 直接复用；传入则会覆盖旧的参考数据。
            test_data: 当前测试数据，形状 ``[L, C]`` / ``[N, C]`` / ``[B, L, C]``。

        返回：字典，每个值的列表长度均为通道数 C，顺序与输入的通道顺序一致。

            * ``ks_statistic``: 每个通道的 KS 统计量 D_j（无效通道为 NaN）
            * ``p_value``: 每个通道的双侧 p 值（仅作调试参考，不用于判定漂移）
            * ``valid``: 该通道结果是否有效（两侧样本数是否都 >= min_samples）
            * ``reference_sample_count``: 参考数据在该通道上的有效样本数
            * ``test_sample_count``: 测试数据在该通道上的有效样本数
        """
        if reference_data is not None:
            self.set_reference(reference_data)
        if self._reference is None:
            raise RuntimeError(
                "尚未提供参考数据：请传入 reference_data=... 或先调用 set_reference()"
            )
        if test_data is None:
            raise ValueError("test_data 不能为 None")

        test_matrix = _to_channel_matrix(test_data, "test_data")
        if test_matrix.shape[0] == 0:
            raise ValueError("test_data 为空（没有可用的时间步/样本）")

        n_channels = len(self._reference)
        if test_matrix.shape[1] != n_channels:
            raise ValueError(
                f"通道数不匹配：reference_data 有 {n_channels} 个通道，"
                f"test_data 有 {test_matrix.shape[1]} 个通道"
            )

        test_finite = np.isfinite(test_matrix)

        results: Dict[str, List] = {key: [] for key in KS_RESULT_KEYS}

        for j in range(n_channels):
            ref_j = self._reference[j]
            test_j = test_matrix[test_finite[:, j], j]
            n_ref, n_test = int(len(ref_j)), int(len(test_j))

            results["reference_sample_count"].append(n_ref)
            results["test_sample_count"].append(n_test)

            # 有效样本不足（含空通道）时不做检验，避免静默给出不可靠结果
            if n_ref < self.min_samples or n_test < self.min_samples:
                results["ks_statistic"].append(float("nan"))
                results["p_value"].append(float("nan"))
                results["valid"].append(False)
                continue

            statistic, p_value = ks_2samp(
                ref_j, test_j, alternative="two-sided", method=self.method
            )
            statistic, p_value = float(statistic), float(p_value)

            if not np.isfinite(statistic):
                results["ks_statistic"].append(float("nan"))
                results["p_value"].append(float("nan"))
                results["valid"].append(False)
                continue

            results["ks_statistic"].append(statistic)
            results["p_value"].append(p_value)
            results["valid"].append(True)

        return results
