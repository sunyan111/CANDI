"""FPM 适应集的逐通道漂移类型跟踪（None / Abrupt / Gradual / Uncertain）。

与 ``drift.drift_type.ChannelDriftTypeDetector`` 的区别只在于**输入轨迹的来源**：

* 原来的检测器回放"测试窗口流"（按时间顺序的所有窗口）；
* 这里的跟踪器只回放"被 FPM 选进适应集的窗口"，并按这些窗口的**全局索引**排序后
  依次喂给同一个检测器，因此逐通道的均值轨迹、跳变、斜率都只由适应集样本决定。

需要注意（也是本模块只在诊断层面使用的原因）：

* 适应集是"挑出来的子集"，相邻两个被选中窗口在时间上可能相隔很远，
  所以 "相邻变化 v" 是"相邻两个**被选中**窗口之间的变化"，不是真正相邻时刻的变化；
  输出里会记录样本总数、最后窗口索引与索引间隔中位数，便于判断轨迹的稀疏程度；
* 被选中的样本本身是"高异常分"子集，轨迹带有选择偏差，结论应解读为
  "适应集样本在通道上的均值怎么变"，而不是"整个测试集怎么变"；
* 只读诊断：不参与任何模型更新、阈值或 FPM 选择。
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

# 与 adaptation_ks 同属 drift 包，复用其数组转换与 CSV 格式化工具
from drift.adaptation_ks import _as_numpy, _fmt
from drift.drift_type import ChannelDriftTypeDetector

ArrayLike = Union[np.ndarray, torch.Tensor, Sequence]

DRIFT_TYPES = ("None", "Abrupt", "Gradual", "Uncertain")
TYPE_TO_CODE = {label: index for index, label in enumerate(DRIFT_TYPES)}

CSV_COLUMNS = (
    "channel",
    "drift_type",
    "normalized_shift",
    "adjacent_change",
    "normalized_slope",
    "candidate_status",
    "valid",
    "windows_seen",
    "last_window_index",
    "median_index_gap",
)


class AdaptationDriftTypeTracker:
    """按窗口索引回放适应集样本，输出逐通道当前的漂移类型。

    典型用法::

        tracker = AdaptationDriftTypeTracker.from_reference_data(train_windows)
        rows = tracker.update(new_windows, new_window_indices, tag="update_001_hard")
        tracker.save(out_dir, "update_001_hard")

    参数：
        reference_mean / reference_std: 训练阶段的逐通道参考均值 / 标准差。
        config: 传给 ``ChannelDriftTypeDetector`` 的配置（复用 ``TEST.DRIFT_TYPE``）。
        max_figures: 轨迹图里最多画多少个通道。
    """

    def __init__(
        self,
        reference_mean: ArrayLike,
        reference_std: ArrayLike,
        config=None,
        max_figures: int = 4,
    ) -> None:
        self.detector = ChannelDriftTypeDetector(reference_mean, reference_std, config=config)
        self.max_figures = int(max_figures)
        if self.max_figures < 0:
            raise ValueError(f"max_figures 必须 >= 0，实际为 {max_figures!r}")

        self._indices: List[int] = []  # 已回放窗口的全局索引（升序）
        self._channel_indices: List[List[int]] = [[] for _ in range(self.detector.n_channels)]
        self._type_history: List[List[str]] = []

        self.rows: List[Dict] = []
        self.history: List[Dict] = []
        self.figures: List[str] = []

    @classmethod
    def from_reference_data(
        cls, reference_data: ArrayLike, config=None, max_figures: int = 4
    ) -> "AdaptationDriftTypeTracker":
        detector = ChannelDriftTypeDetector.from_reference_data(reference_data, config=config)
        return cls(
            detector.reference_mean,
            detector.reference_std,
            config=config,
            max_figures=max_figures,
        )

    # ------------------------------------------------------------------ 属性
    @property
    def n_channels(self) -> int:
        return self.detector.n_channels

    @property
    def indices(self) -> List[int]:
        return list(self._indices)

    @property
    def windows_seen(self) -> int:
        return len(self._indices)

    @property
    def mean_history(self) -> List[List[float]]:
        return self.detector.mean_history

    @property
    def type_history(self) -> np.ndarray:
        """每次 update 后的逐通道类型编码 ``(n_updates, C)``，-1 表示未知。"""
        if not self._type_history:
            return np.zeros((0, self.n_channels), dtype=np.int8)
        return np.asarray(
            [[TYPE_TO_CODE.get(label, -1) for label in row] for row in self._type_history],
            dtype=np.int8,
        )

    def reset(self) -> None:
        self.detector.reset()
        self._indices = []
        self._channel_indices = [[] for _ in range(self.n_channels)]
        self._type_history = []
        self.rows = []
        self.history = []

    # ------------------------------------------------------------------ 更新
    def update(self, windows: ArrayLike, indices: Sequence[int], tag: str = "") -> List[Dict]:
        """回放一批新选中的适应集窗口。

        参数：
            windows: ``[n, L, C]``（窗口）或 ``[n, C]``（已算好的窗口均值）。
            indices: 长度为 n 的全局窗口索引；必须严格大于此前已回放的索引。
            tag: 本轮更新的标签（写入历史与图片标题）。
        """
        arr = _as_numpy(windows, "windows")
        if arr.ndim not in (2, 3):
            raise ValueError(
                f"windows 必须是 [n, L, C] 或 [n, C]，实际为 {arr.ndim} 维，shape={arr.shape}"
            )
        if arr.shape[-1] != self.n_channels:
            raise ValueError(
                f"窗口的通道数为 {arr.shape[-1]}，与参考统计量的通道数 {self.n_channels} 不一致"
            )

        idx = np.asarray(indices, dtype=np.int64).ravel()
        if idx.size != arr.shape[0]:
            raise ValueError(
                f"窗口数 {arr.shape[0]} 与索引数 {idx.size} 不一致（每个窗口必须对应一个索引）"
            )
        if idx.size == 0:
            return self.rows

        order = np.argsort(idx, kind="stable")
        idx, arr = idx[order], arr[order]
        if np.unique(idx).size != idx.size:
            raise ValueError("存在重复的窗口索引（同一个窗口不能被回放两次）")
        if self._indices and int(idx[0]) <= self._indices[-1]:
            raise ValueError(
                f"新的窗口索引必须大于已回放的最大索引 {self._indices[-1]}，"
                f"实际从 {int(idx[0])} 开始；请按时间顺序提供适应集样本"
            )

        last = None
        for row in range(arr.shape[0]):
            last = self.detector.update(arr[row])  # [L, C] 或 [C] → 检测器内部求通道均值
            window_index = int(idx[row])
            self._indices.append(window_index)
            for j in range(self.n_channels):
                if last["valid"][j]:
                    self._channel_indices[j].append(window_index)

        gaps = np.diff(self._indices) if len(self._indices) > 1 else np.array([])
        median_gap = float(np.median(gaps)) if gaps.size else float("nan")

        rows: List[Dict] = []
        for j in range(self.n_channels):
            rows.append({
                "channel": j,
                "drift_type": last["drift_type"][j],
                "normalized_shift": float(last["normalized_shift"][j]),
                "adjacent_change": float(last["adjacent_change"][j]),
                "normalized_slope": float(last["normalized_slope"][j]),
                "candidate_status": last["candidate_status"][j] or "",
                "valid": bool(last["valid"][j]),
                "windows_seen": len(self._indices),
                "last_window_index": self._indices[-1],
                "median_index_gap": median_gap,
            })

        self.rows = rows
        self.validate(rows)
        self._type_history.append([row["drift_type"] for row in rows])
        self.history.extend([{**row, "update": tag} for row in rows])
        return rows

    # ------------------------------------------------------------------ 校验
    def validate(self, rows: Optional[List[Dict]] = None) -> List[str]:
        """检查通道对齐、类型合法、有效通道指标非缺失；返回统计性告警。"""
        rows = self.rows if rows is None else rows
        if len(rows) != self.n_channels:
            raise ValueError(f"结果行数为 {len(rows)}，与通道数 {self.n_channels} 不一致")
        channels = [row["channel"] for row in rows]
        if channels != list(range(self.n_channels)):
            raise ValueError(f"通道序号必须从 0 连续到 {self.n_channels - 1}，实际为 {channels}")

        warnings: List[str] = []
        for row in rows:
            if row["drift_type"] not in DRIFT_TYPES:
                raise ValueError(f"通道 {row['channel']} 的类型非法：{row['drift_type']}")
            if row["windows_seen"] != len(self._indices):
                raise ValueError(f"通道 {row['channel']} 的已回放窗口数与跟踪器状态不一致")
            if row["valid"]:
                if not np.isfinite(row["normalized_shift"]):
                    raise ValueError(f"通道 {row['channel']} 标记为有效但累计偏移缺失")
            elif row["drift_type"] != "Uncertain":
                warnings.append(
                    f"通道 {row['channel']} 当前窗口无效（参考标准差为 0 或均值非有限），"
                    f"但类型为 {row['drift_type']}"
                )
        return warnings

    # ------------------------------------------------------------------ 落盘
    def save(self, out_dir: str, stem: str, save_figures: bool = True) -> Dict[str, str]:
        """写出逐通道类型表、类型汇总说明、跨轮次类型矩阵与（可选）轨迹图。"""
        if not self.rows:
            raise RuntimeError("没有可保存的结果：请先调用 update() 回放至少一个窗口")
        os.makedirs(out_dir, exist_ok=True)
        paths: Dict[str, str] = {}

        csv_path = os.path.join(out_dir, f"{stem}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)
            for row in self.rows:
                writer.writerow([_fmt(row[column]) for column in CSV_COLUMNS])
        paths["csv"] = csv_path

        summary_path = os.path.join(out_dir, f"{stem}_summary.txt")
        with open(summary_path, "w") as f:
            f.write(self._format_summary(stem))
        paths["summary"] = summary_path

        matrix_path = os.path.join(out_dir, "adapt_drift_type_matrix.npz")
        np.savez_compressed(
            matrix_path,
            type_code=self.type_history,
            labels=np.asarray(DRIFT_TYPES),
        )
        paths["matrix"] = matrix_path

        self.figures = []
        if save_figures and self.max_figures >= 0:
            figure_path = self._save_figure(out_dir, stem)
            if figure_path is not None:
                self.figures = [figure_path]
                paths["figure"] = figure_path
        return paths

    def append_history_csv(self, path: str, stem: str) -> str:
        """把所有轮次的逐通道记录追加到长表 CSV。"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new_file = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(("update",) + CSV_COLUMNS)
            for row in self.rows:
                writer.writerow([stem] + [_fmt(row[column]) for column in CSV_COLUMNS])
        return path

    # ------------------------------------------------------------------ 内部
    def _format_summary(self, stem: str) -> str:
        counts = {label: 0 for label in DRIFT_TYPES}
        groups: Dict[str, List[int]] = {label: [] for label in DRIFT_TYPES}
        for row in self.rows:
            counts[row["drift_type"]] += 1
            groups[row["drift_type"]].append(row["channel"])

        lines = [
            f"# {stem}",
            f"adaptation windows replayed = {self.windows_seen} "
            f"(last window index = {self._indices[-1] if self._indices else -1}, "
            f"median index gap = {self.rows[0]['median_index_gap']:.6f})",
            "note: gaps are measured between consecutive *selected* windows, "
            "not between consecutive time steps",
        ]
        for label in DRIFT_TYPES:
            channels = groups[label]
            lines.append(f"{label}: {counts[label]}/{self.n_channels} -> {channels}")
        return "\n".join(lines) + "\n"

    def _save_figure(self, out_dir: str, stem: str) -> Optional[str]:
        if self.max_figures == 0:
            return None

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        colors = {
            "None": "tab:blue",
            "Abrupt": "tab:red",
            "Gradual": "tab:orange",
            "Uncertain": "tab:gray",
        }
        channels = [row["channel"] for row in self.rows]
        fig, axes = plt.subplots(2, 1, figsize=(max(8.0, 0.28 * len(channels)), 5.4), dpi=150,
                                 gridspec_kw={"height_ratios": [1.0, 1.6]})

        # 上：逐通道当前类型（颜色条）
        axes[0].barh(channels, [1] * len(channels),
                     color=[colors[row["drift_type"]] for row in self.rows], height=0.85)
        axes[0].set_xlim(0, 1)
        axes[0].set_xticks([])
        axes[0].set_ylabel("channel")
        axes[0].invert_yaxis()
        axes[0].set_title(
            f"{stem}: per-channel drift type of the adaptation set "
            f"(windows seen = {self.windows_seen}, last index = {self._indices[-1]})"
        )
        present = {row["drift_type"] for row in self.rows}
        axes[0].legend(handles=[Patch(color=colors[label], label=label)
                                for label in DRIFT_TYPES if label in present],
                       fontsize=7, ncol=4, loc="upper right")

        # 下：均值轨迹（优先画非 None 的通道）
        candidates = [row for row in self.rows if row["drift_type"] != "None"] or self.rows
        candidates = sorted(
            candidates,
            key=lambda row: -np.nan_to_num(abs(row["normalized_shift"]), nan=-1.0),
        )[: self.max_figures]
        means = self.detector.mean_history
        for row in candidates:
            j = row["channel"]
            x = self._channel_indices[j]
            y = means[j][: len(x)]
            if not x:
                continue
            axes[1].plot(x, y, lw=1.0, label=f"ch{j:02d} ({row['drift_type']})")
        axes[1].set_xlabel("test window index (selected adaptation windows only)")
        axes[1].set_ylabel("window mean")
        if candidates:
            axes[1].legend(fontsize=7)
        fig.tight_layout()

        path = os.path.join(out_dir, f"{stem}.png")
        fig.savefig(path)
        plt.close(fig)
        return path
