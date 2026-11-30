"""逐通道均值漂移类型识别模块（None / Abrupt / Gradual / Uncertain）。

模块只使用 **当前及历史测试窗口** 的通道均值轨迹，以及训练阶段的固定参考统计量
（``mu_ref`` / ``sigma_ref``），把每个通道的均值漂移状态独立地划分为：

* ``None``      : 没有检测到明显的均值漂移；
* ``Abrupt``    : 突变漂移（单次大幅跳变，且被后续窗口持续确认）；
* ``Gradual``   : 渐进漂移（连续多个窗口的均值趋势一致且持续）；
* ``Uncertain`` : 检测到均值变化迹象，但历史不足/候选未确认/方向不稳定，暂时无法判断。

关键约束：
* 逐通道独立判定，通道之间互不影响；
* 只使用当前与历史窗口，绝不使用未来窗口的数据；
* 不做任何标准化（不重新 fit），归一化只用训练阶段的 ``mu_ref`` / ``sigma_ref``；
* 不修改 CANDI 的 FPM / SANA / 异常评分 / 参数更新逻辑，识别结果仅用于记录。

数据形状（与 CANDI 的 ``TSDataset`` 一致）：
* 单个窗口 ``[L, C]`` → 按时间维求均值得到 ``[C]``；
* 批次窗口 ``[B, L, C]`` → 先求 ``[B, C]``，再按 batch 内的原始时间顺序逐个窗口更新。

调参提示：CANDI 默认 ``WIN_SIZE=10``、``TEST_STEP=1`` 的重叠窗口，会把原始信号中的一次
阶跃摊成约 L 个窗口的缓升（相邻窗口均值每步只变化 Δ / L）。若希望把这种情况判为
``Abrupt``，需要把 ``JUMP_THRESHOLD`` 调低（例如 0.2 ~ 0.3）；保持默认 0.8 时，
这类阶跃通常会先被判为 ``Gradual``。
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]

DRIFT_NONE = "None"
DRIFT_ABRUPT = "Abrupt"
DRIFT_GRADUAL = "Gradual"
DRIFT_UNCERTAIN = "Uncertain"

# update() 返回值中每个键对应的列表长度均为通道数 C
RESULT_KEYS = (
    "drift_type",
    "normalized_shift",
    "adjacent_change",
    "normalized_slope",
    "candidate_status",
    "valid",
)

# 所有可配置参数的默认值（与 config.py 中的 TEST.DRIFT_TYPE 保持一致）
DEFAULT_CONFIG = {
    "HISTORY_WINDOW": 5,       # 趋势观察窗口数量 K
    "DRIFT_THRESHOLD": 1.0,    # 累计偏移阈值 tau_d（单位：sigma_ref）
    "JUMP_THRESHOLD": 0.8,     # 单次跳变阈值 tau_v（单位：sigma_ref）
    "SLOPE_THRESHOLD": 0.05,   # 归一化斜率阈值 tau_b（单位：sigma_ref / 窗口）
    "PERSISTENCE_WINDOW": 2,   # 突变确认 / 渐进确认所需的连续窗口数
    "STABILITY_THRESHOLD": 0.3,  # 突变候选新水平的稳定性阈值 tau_s
    "MAX_DIRECTION_FLIPS": 1,  # 最近 K 个窗口中允许的方向反转次数
    "RELEASE_WINDOW": 2,       # 连续多少个窗口回到参考范围后解除已确认漂移
}

_INT_KEYS = ("HISTORY_WINDOW", "PERSISTENCE_WINDOW", "MAX_DIRECTION_FLIPS", "RELEASE_WINDOW")
_FLOAT_KEYS = ("DRIFT_THRESHOLD", "JUMP_THRESHOLD", "SLOPE_THRESHOLD", "STABILITY_THRESHOLD")


def _as_numpy(data: ArrayLike, name: str) -> np.ndarray:
    """把 NumPy 数组 / PyTorch Tensor 安全地转换成 NumPy 数组（不改动原数据）。"""
    if isinstance(data, torch.Tensor):
        data = data.detach().cpu().numpy()
    elif not isinstance(data, np.ndarray):
        raise TypeError(
            f"{name} 必须是 numpy.ndarray 或 torch.Tensor，实际类型为 {type(data)!r}"
        )
    if not np.issubdtype(data.dtype, np.floating):
        data = data.astype(np.float64)
    return data


def _nan_aware_mean(data: np.ndarray, axis: int) -> np.ndarray:
    """对 ``axis`` 求均值，逐元素忽略 NaN / Inf；全无效时返回 NaN（不产生警告）。"""
    finite = np.isfinite(data)
    counts = finite.sum(axis=axis)
    sums = np.where(finite, data, 0.0).sum(axis=axis)
    means = np.full(sums.shape, np.nan, dtype=np.float64)
    np.divide(sums, counts, out=means, where=counts > 0)
    return means


def _to_channel_matrix(data: ArrayLike, name: str) -> np.ndarray:
    """``[N, C]`` 或 ``[B, L, C]`` → ``[N', C]``（只在 batch/时间维展平，通道保持独立）。"""
    data = _as_numpy(data, name)
    if data.ndim == 2:
        return data
    if data.ndim == 3:
        batch, length, channels = data.shape
        return data.reshape(batch * length, channels)
    raise ValueError(
        f"{name} 的维度必须是 2（[N, C]）或 3（[B, L, C]），实际为 {data.ndim} 维，"
        f"shape={data.shape}"
    )


def _resolve_config(config: Optional[Union[Mapping, object]]) -> Dict[str, float]:
    """把 dict / yacs CfgNode / None 解析成完整的参数字典，并做合法性检查。"""
    cfg: Dict[str, float] = dict(DEFAULT_CONFIG)
    if config is not None:
        for key in DEFAULT_CONFIG:
            if hasattr(config, "get"):
                value = config.get(key, None)
            else:  # pragma: no cover - 兜底，正常不会走到
                value = getattr(config, key, None)
            if value is not None:
                cfg[key] = value

    for key in _INT_KEYS:
        if not isinstance(cfg[key], (int, np.integer)):
            raise ValueError(f"{key} 必须是整数，实际为 {cfg[key]!r}")
        cfg[key] = int(cfg[key])
    for key in _FLOAT_KEYS:
        cfg[key] = float(cfg[key])

    if cfg["HISTORY_WINDOW"] < 2:
        raise ValueError("HISTORY_WINDOW 必须 >= 2（至少要能算一个斜率）")
    if cfg["PERSISTENCE_WINDOW"] < 1:
        raise ValueError("PERSISTENCE_WINDOW 必须 >= 1")
    if cfg["RELEASE_WINDOW"] < 1:
        raise ValueError("RELEASE_WINDOW 必须 >= 1")
    if cfg["MAX_DIRECTION_FLIPS"] < 0 or cfg["MAX_DIRECTION_FLIPS"] > cfg["HISTORY_WINDOW"] - 2:
        raise ValueError("MAX_DIRECTION_FLIPS 必须在 [0, HISTORY_WINDOW - 2] 之间")
    for key in _FLOAT_KEYS:
        if not np.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"{key} 必须是有限非负数，实际为 {cfg[key]!r}")
    return cfg


class ChannelDriftTypeDetector:
    """逐通道均值漂移类型识别器。

    典型用法::

        detector = ChannelDriftTypeDetector(
            reference_mean=mu_ref,        # [C]，训练阶段参考均值
            reference_std=sigma_ref,      # [C]，训练阶段参考标准差
            config=cfg.TEST.DRIFT_TYPE,   # dict / CfgNode，缺省用 DEFAULT_CONFIG
        )
        for window in test_windows:       # 按时间顺序到达，[L, C] 或 [C]
            result = detector.update(window)

    参考统计量也可以直接从训练参考数据算出来（与 KS 模块使用同一份参考数据）::

        detector = ChannelDriftTypeDetector.from_reference_data(
            reference_data=X_train, config=cfg.TEST.DRIFT_TYPE
        )
    """

    def __init__(
        self,
        reference_mean: ArrayLike,
        reference_std: ArrayLike,
        config: Optional[Union[Mapping, object]] = None,
        eps: float = 1e-8,
    ) -> None:
        mu_ref = self._as_float_1d(reference_mean, "reference_mean")
        sigma_ref = self._as_float_1d(reference_std, "reference_std")

        if mu_ref.size == 0:
            raise ValueError("reference_mean 为空：至少需要一个通道")
        if mu_ref.size != sigma_ref.size:
            raise ValueError(
                f"reference_mean 与 reference_std 的通道数不一致："
                f"{mu_ref.size} vs {sigma_ref.size}"
            )
        if not np.all(np.isfinite(mu_ref)):
            bad = np.where(~np.isfinite(mu_ref))[0].tolist()
            raise ValueError(f"reference_mean 在通道 {bad} 上不是有限值")
        if np.any(sigma_ref < 0) or not np.all(np.isfinite(sigma_ref)):
            bad = np.where(~np.isfinite(sigma_ref) | (sigma_ref < 0))[0].tolist()
            raise ValueError(f"reference_std 在通道 {bad} 上非法（需为有限非负数）")

        self.eps = float(eps)
        self.config = _resolve_config(config)

        self._mu_ref = mu_ref
        self._sigma_ref = sigma_ref
        # sigma_ref == 0（训练期恒定的通道）无法可靠归一化：这些通道只输出 Uncertain
        self._channel_valid = sigma_ref > 0
        self._sigma_eff = np.where(self._channel_valid, sigma_ref, self.eps)

        k = self.config["HISTORY_WINDOW"]
        x_mean = (k - 1) / 2.0
        self._slope_denominator = sum((i - x_mean) ** 2 for i in range(k))

        self._states: List[Dict] = [self._init_state() for _ in range(mu_ref.size)]
        self._window_index = -1

    # ------------------------------------------------------------------ 构造辅助
    @staticmethod
    def _as_float_1d(values: ArrayLike, name: str) -> np.ndarray:
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        try:
            arr = np.asarray(values, dtype=np.float64).ravel()
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} 无法转换为浮点数组：{exc}") from exc
        return arr

    @staticmethod
    def _init_state() -> Dict:
        return {
            "mean_history": [],      # 按窗口到达顺序保存的通道均值
            "drift_type": DRIFT_NONE,  # 已确认状态：None / Abrupt / Gradual
            "candidate_type": None,  # 未确认候选：None / Abrupt / Gradual
            "candidate_mean": None,  # 突变候选的新水平
            "candidate_count": 0,    # 突变确认计数 / 渐进连续满足次数
            "release_count": 0,      # 连续回到参考范围的窗口数
        }

    @classmethod
    def from_reference_data(
        cls,
        reference_data: ArrayLike,
        config: Optional[Union[Mapping, object]] = None,
        eps: float = 1e-8,
    ) -> "ChannelDriftTypeDetector":
        """用训练阶段参考数据 ``[N, C]`` / ``[B, L, C]`` 估计 ``mu_ref`` / ``sigma_ref``。

        与 KS 模块使用同一份参考数据（训练 split 的窗口池化结果）时，
        两个模块的参考统计量完全一致。
        """
        matrix = _to_channel_matrix(reference_data, "reference_data")
        if matrix.shape[0] == 0:
            raise ValueError("reference_data 为空（没有可用的时间步/样本）")

        mu_ref = _nan_aware_mean(matrix, axis=0)
        # 与 np.std(ddof=0) 等价，但逐通道忽略 NaN / Inf
        var_ref = _nan_aware_mean((matrix - mu_ref) ** 2, axis=0)
        sigma_ref = np.sqrt(np.clip(var_ref, 0.0, None))
        return cls(mu_ref, sigma_ref, config=config, eps=eps)

    # ------------------------------------------------------------------ 属性
    @property
    def n_channels(self) -> int:
        return int(self._mu_ref.size)

    @property
    def reference_mean(self) -> np.ndarray:
        return self._mu_ref.copy()

    @property
    def reference_std(self) -> np.ndarray:
        return self._sigma_ref.copy()

    @property
    def window_index(self) -> int:
        """已处理的窗口数 - 1（未处理任何窗口时为 -1）。"""
        return self._window_index

    @property
    def drift_types(self) -> List[str]:
        """各通道当前已确认的漂移类型（None / Abrupt / Gradual）。"""
        return [st["drift_type"] for st in self._states]

    @property
    def mean_history(self) -> List[List[float]]:
        """各通道已记录的窗口均值轨迹（按时间顺序）。"""
        return [list(st["mean_history"]) for st in self._states]

    def get_states(self) -> List[Dict]:
        """返回各通道的状态副本，便于调试（不会影响内部状态）。"""
        return [
            {key: (list(value) if isinstance(value, list) else value)
             for key, value in st.items()}
            for st in self._states
        ]

    def reset(self) -> None:
        """清空所有历史与状态，恢复到初始状态（参考统计量保留）。"""
        self._states = [self._init_state() for _ in range(self.n_channels)]
        self._window_index = -1

    # ------------------------------------------------------------------ 更新
    def update(self, window: ArrayLike) -> Dict[str, list]:
        """处理一个测试窗口，返回该窗口所有通道的识别结果。

        参数：
            window: ``[C]``（已算好的窗口均值）或 ``[L, C]``（原始窗口，按时间维求均值）。
                批次输入 ``[B, L, C]`` 请用 :meth:`update_batch`，以保证逐窗口的时间顺序。

        返回：字典，每个值的列表长度均为通道数 C。
            * ``drift_type``: None / Abrupt / Gradual / Uncertain
            * ``normalized_shift``: d_{t,j} = |mu_t - mu_ref| / (sigma_ref + eps)
            * ``adjacent_change``: v_{t,j} = |mu_t - mu_{t-1}| / (sigma_ref + eps)
            * ``normalized_slope``: 最近 K 个窗口的线性斜率 / (sigma_ref + eps)
            * ``candidate_status``: 未确认候选类型（None / Abrupt / Gradual）
            * ``valid``: 该窗口该通道是否参与判定（参考统计量可用且均值有限）
        """
        means = self._as_window_mean(window)
        if means.size != self.n_channels:
            raise ValueError(
                f"窗口的通道数为 {means.size}，与参考统计量的通道数 {self.n_channels} 不一致"
            )

        self._window_index += 1
        result: Dict[str, list] = {key: [] for key in RESULT_KEYS}
        for j in range(self.n_channels):
            drift_type, d, v, slope, candidate, valid = self._update_channel(
                j, float(means[j])
            )
            result["drift_type"].append(drift_type)
            result["normalized_shift"].append(d)
            result["adjacent_change"].append(v)
            result["normalized_slope"].append(slope)
            result["candidate_status"].append(candidate)
            result["valid"].append(valid)
        result["window_index"] = self._window_index
        return result

    def update_batch(self, windows: ArrayLike) -> List[Dict[str, list]]:
        """按 batch 内的原始时间顺序逐个窗口调用 :meth:`update`。

        参数 ``windows`` 形状为 ``[B, L, C]``（DataLoader 的 batch 形状）。
        返回长度为 B 的列表，第 b 个元素对应 batch 中第 b 个窗口，
        不会把整个 batch 合并成一个窗口。
        """
        arr = _as_numpy(windows, "windows")
        if arr.ndim != 3:
            raise ValueError(
                f"update_batch 需要 [B, L, C] 的三维输入，实际为 {arr.ndim} 维，"
                f"shape={arr.shape}；单窗口请使用 update()"
            )
        if arr.shape[0] == 0:
            raise ValueError("windows 为空（batch 数为 0）")
        if arr.shape[1] == 0:
            raise ValueError("窗口长度 L 为 0")
        if arr.shape[2] != self.n_channels:
            raise ValueError(
                f"窗口的通道数为 {arr.shape[2]}，与参考统计量的通道数 {self.n_channels} 不一致"
            )
        batch_means = _nan_aware_mean(arr, axis=1)  # (B, C)
        return [self.update(batch_means[b]) for b in range(batch_means.shape[0])]

    def _as_window_mean(self, window: ArrayLike) -> np.ndarray:
        arr = _as_numpy(window, "window")
        if arr.ndim == 1:
            return arr
        if arr.ndim == 2:
            if arr.shape[0] == 0:
                raise ValueError("window 为空（长度为 0）")
            return _nan_aware_mean(arr, axis=0)
        raise ValueError(
            f"window 必须是 [C] 或 [L, C]，实际为 {arr.ndim} 维，shape={arr.shape}；"
            f"批次输入请使用 update_batch()"
        )

    # ------------------------------------------------------------------ 单通道状态机
    def _update_channel(self, j: int, mean_value: float):
        st = self._states[j]

        # 训练期恒定通道：无法归一化，永不判定为漂移
        if not self._channel_valid[j]:
            return DRIFT_UNCERTAIN, np.nan, np.nan, np.nan, None, False

        # 当前窗口该通道无效：不写入历史、不改状态，避免污染轨迹
        if not np.isfinite(mean_value):
            return st["drift_type"], np.nan, np.nan, np.nan, st["candidate_type"], False

        hist = st["mean_history"]
        prev_mean = hist[-1] if hist else None
        hist.append(mean_value)

        sigma = float(self._sigma_eff[j])
        d = abs(mean_value - self._mu_ref[j]) / sigma
        v = abs(mean_value - prev_mean) / sigma if prev_mean is not None else float("nan")
        slope = self._normalized_slope(hist, sigma)

        drift_type = self._classify(st, sigma, d, v, slope)
        return drift_type, d, v, slope, st["candidate_type"], True

    def _normalized_slope(self, hist: List[float], sigma: float) -> float:
        """最近 K 个窗口均值的线性回归斜率，并按 sigma_ref 归一化。"""
        k = self.config["HISTORY_WINDOW"]
        if len(hist) < k:
            return float("nan")
        values = hist[-k:]
        x_mean = (k - 1) / 2.0
        y_mean = sum(values) / k
        numerator = sum((i - x_mean) * (values[i] - y_mean) for i in range(k))
        return numerator / self._slope_denominator / sigma

    def _classify(self, st: Dict, sigma: float, d: float, v: float, slope: float) -> str:
        cfg = self.config
        tau_d = cfg["DRIFT_THRESHOLD"]
        tau_v = cfg["JUMP_THRESHOLD"]
        tau_s = cfg["STABILITY_THRESHOLD"]
        persistence = cfg["PERSISTENCE_WINDOW"]

        # 1) 均值回到参考范围：取消未确认候选；连续 RELEASE_WINDOW 个窗口后解除已确认状态
        if d <= tau_d:
            st["release_count"] += 1
            st["candidate_type"] = None
            st["candidate_mean"] = None
            st["candidate_count"] = 0
            if st["release_count"] >= cfg["RELEASE_WINDOW"]:
                st["drift_type"] = DRIFT_NONE
            # 迟滞：未达到释放次数前保持原状态，避免 None / Abrupt 频繁切换
            return st["drift_type"]
        st["release_count"] = 0

        # 2) 突变候选的持续性确认（此时已知 d > tau_d）
        if st["candidate_type"] == DRIFT_ABRUPT:
            if np.isfinite(v) and v > tau_v:
                # 又出现一次大幅跳变：以新的水平重新锚定候选
                st["candidate_mean"] = st["mean_history"][-1]
                st["candidate_count"] = 0
                return DRIFT_UNCERTAIN

            distance = abs(st["mean_history"][-1] - st["candidate_mean"]) / sigma
            if distance <= tau_s:
                st["candidate_count"] += 1
                if st["candidate_count"] >= persistence:
                    st["drift_type"] = DRIFT_ABRUPT
                    st["candidate_type"] = None
                    st["candidate_mean"] = None
                    st["candidate_count"] = 0
                    return DRIFT_ABRUPT
                return DRIFT_UNCERTAIN

            # 既没保持在新水平、也没回到参考范围：候选失效，继续按下面的规则判断
            st["candidate_type"] = None
            st["candidate_mean"] = None
            st["candidate_count"] = 0

        # 3) 触发新的突变候选（单次大幅跳变 且 已明显偏离参考均值）
        if np.isfinite(v) and v > tau_v:
            st["candidate_type"] = DRIFT_ABRUPT
            st["candidate_mean"] = st["mean_history"][-1]
            st["candidate_count"] = 0
            # 需要后续窗口确认，不能仅凭一次跳变就判为 Abrupt
            return DRIFT_UNCERTAIN

        # 4) 渐进漂移候选：需要连续 PERSISTENCE_WINDOW 个窗口满足趋势条件
        if self._is_gradual_candidate(st["mean_history"], sigma, d, slope):
            if st["drift_type"] == DRIFT_GRADUAL:
                # 已确认的渐进漂移仍在持续，直接保持，无需重新累积确认
                st["candidate_type"] = None
                st["candidate_count"] = 0
                return DRIFT_GRADUAL
            st["candidate_type"] = DRIFT_GRADUAL
            st["candidate_count"] += 1
            if st["candidate_count"] >= persistence:
                st["drift_type"] = DRIFT_GRADUAL
                st["candidate_type"] = None
                st["candidate_count"] = 0
                return DRIFT_GRADUAL
            return DRIFT_UNCERTAIN
        st["candidate_count"] = 0
        st["candidate_type"] = None

        # 5) 已确认的漂移状态在 d > tau_d 期间保持（迟滞）
        if st["drift_type"] in (DRIFT_ABRUPT, DRIFT_GRADUAL):
            return st["drift_type"]

        # 6) 有偏移但既不满足突变也不满足渐进：暂时无法判断
        return DRIFT_UNCERTAIN

    def _is_gradual_candidate(
        self, hist: List[float], sigma: float, d: float, slope: float
    ) -> bool:
        cfg = self.config
        k = cfg["HISTORY_WINDOW"]
        if len(hist) < k or not np.isfinite(slope):
            return False  # 历史窗口不足 K 个：不强行判定
        if d <= cfg["DRIFT_THRESHOLD"]:
            return False
        if abs(slope) <= cfg["SLOPE_THRESHOLD"]:
            return False

        values = hist[-k:]
        changes = [values[i] - values[i - 1] for i in range(1, k)]

        # 最近 K 个窗口内不能存在明显的单次大幅跳变
        if any(abs(change) / sigma > cfg["JUMP_THRESHOLD"] for change in changes):
            return False

        # 方向持续性：与斜率同向的变化步数至少要达到 (K-1) - MAX_DIRECTION_FLIPS
        direction = 1.0 if slope > 0 else -1.0
        agree = sum(1 for change in changes if change * direction > 0)
        return agree >= len(changes) - cfg["MAX_DIRECTION_FLIPS"]
