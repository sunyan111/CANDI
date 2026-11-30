"""基于 FPM 适应集的逐通道 KS 对比（适应集 vs 验证集）。

用途
----
CANDI 的 FPM 会在测试过程中筛出"疑似假阳性"的样本组成适应集（hard / moderate）。
本模块对**每个通道**分别比较两组样本的分布：

* 参考集：完整验证集的窗口（训练阶段的正常数据，`adapter.val_inputs`）；
* 目标集：当前这一轮 FPM 筛选出的适应集样本。

对通道 j 计算标准双侧双样本 KS 统计量与 p 值：

    D_j = sup_x |F_val,j(x) - F_adapt,j(x)|

约束
----
* 通道维度完全独立：逐通道分别做检验，绝不把不同通道的样本合并；
* 两组数据都按通道池化（窗口的 batch 维与时间维展平），通道顺序一一对应；
* 统计量本身复用 ``drift.ks.ChannelKSDetector``（同样的 NaN/Inf 清洗与 ``ks_2samp``
  定义），这里只额外补充逐通道的描述性统计、标记规则与落盘；
* 只读诊断：不参与 SANA 更新、异常评分、阈值或 FPM 选择。

说明：验证集与适应集样本量通常都在 10^3~10^5，p 值极易为 0（5% 临界 D 仅为
0.01 量级），因此"异常通道"的判定以 D 阈值为主、p 值作为显著性确认。
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from drift.ks import ChannelKSDetector

ArrayLike = Union[np.ndarray, torch.Tensor, Sequence]

CSV_COLUMNS = (
    "channel",
    "reference_sample_count",
    "target_sample_count",
    "reference_mean",
    "reference_std",
    "reference_median",
    "reference_min",
    "reference_max",
    "target_mean",
    "target_std",
    "target_median",
    "target_min",
    "target_max",
    "ks_statistic",
    "p_value",
    "valid",
    "flagged",
    "reason",
)


def _as_numpy(data: ArrayLike, name: str) -> np.ndarray:
    """NumPy / Tensor / 由多个窗口块组成的 list → NumPy 数组（沿 batch 维拼接）。"""
    if isinstance(data, torch.Tensor):
        data = data.detach().cpu().numpy()
    elif isinstance(data, np.ndarray):
        pass
    elif isinstance(data, (list, tuple)):
        blocks = [_as_numpy(item, name) for item in data]
        blocks = [block for block in blocks if block.size > 0]
        if not blocks:
            raise ValueError(f"{name} 为空")
        data = np.concatenate(blocks, axis=0)
    else:
        raise TypeError(
            f"{name} 必须是 numpy.ndarray / torch.Tensor / 其列表，实际类型为 {type(data)!r}"
        )
    if not np.issubdtype(data.dtype, np.floating):
        data = data.astype(np.float64)
    return data


def _to_channel_matrix(data: ArrayLike, name: str) -> np.ndarray:
    """``[N, C]`` / ``[L, C]`` / ``[B, L, C]`` → 按通道汇总的 ``[N', C]``。"""
    matrix = _as_numpy(data, name)
    if matrix.ndim == 2:
        return matrix
    if matrix.ndim == 3:
        return matrix.reshape(matrix.shape[0] * matrix.shape[1], matrix.shape[2])
    raise ValueError(
        f"{name} 的维度必须是 2（[N, C]）或 3（[B, L, C]），实际为 {matrix.ndim} 维，"
        f"shape={matrix.shape}"
    )


def _describe(values: np.ndarray) -> Dict[str, float]:
    """逐通道描述性统计（空数组返回 NaN）。"""
    if values.size == 0:
        return {key: float("nan") for key in ("mean", "std", "median", "min", "max")}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _fmt(value) -> str:
    """CSV 输出：浮点统一保留 6 位小数（NaN 输出 ``nan``），布尔输出 0/1。"""
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6f}"
    return str(value)


class AdaptationKSReport:
    """适应集 vs 验证集的逐通道 KS 统计与报告生成。

    典型用法::

        report = AdaptationKSReport(d_threshold=0.1, p_threshold=0.05)
        report.set_reference(val_windows)            # 验证集（只设置一次）
        rows = report.compute(adapt_samples, tag="hard")
        report.save(out_dir, "update_001_hard")

    参数：
        d_threshold: 判定"分布明显不同"的 KS 统计量阈值。
        p_threshold: 显著性阈值（样本量很大时几乎总为 0，只作辅助）。
        min_samples: 任一通道两侧各自所需的最少有效样本数（不足则 ``valid=False``）。
        max_figures: 每次最多为多少个通道生成分布对比图（按 D 从大到小取）。
        ks_method: 传给 ``scipy.stats.ks_2samp`` 的方法，默认 ``"asymp"``。
    """

    def __init__(
        self,
        d_threshold: float = 0.1,
        p_threshold: float = 0.05,
        min_samples: int = 30,
        max_figures: int = 4,
        ks_method: str = "asymp",
    ) -> None:
        if not np.isfinite(d_threshold) or not 0.0 <= float(d_threshold) <= 1.0:
            raise ValueError(f"d_threshold 必须在 [0, 1] 内，实际为 {d_threshold!r}")
        if not np.isfinite(p_threshold) or not 0.0 < float(p_threshold) <= 1.0:
            raise ValueError(f"p_threshold 必须在 (0, 1] 内，实际为 {p_threshold!r}")
        if int(min_samples) < 2:
            raise ValueError(f"min_samples 必须 >= 2，实际为 {min_samples!r}")
        if int(max_figures) < 0:
            raise ValueError(f"max_figures 必须 >= 0，实际为 {max_figures!r}")

        self.d_threshold = float(d_threshold)
        self.p_threshold = float(p_threshold)
        self.min_samples = int(min_samples)
        self.max_figures = int(max_figures)
        self.ks_method = ks_method

        self._detector: Optional[ChannelKSDetector] = None
        self._reference_name = None
        self._reference_matrix: Optional[np.ndarray] = None
        self._reference_clean: Optional[List[np.ndarray]] = None
        self._target_clean: Optional[List[np.ndarray]] = None

        self.rows: List[Dict] = []          # 最近一次 compute 的逐通道结果
        self.history: List[Dict] = []       # 所有 compute 的所有记录（含 update 标记）
        self.figures: List[str] = []        # 最近一次 save 生成的图片路径

    # ------------------------------------------------------------------ 参考集
    def set_reference(self, reference: ArrayLike, name: str = "validation") -> "AdaptationKSReport":
        """设置参考（验证集）样本，只计算一次，供后续每次适应集对比复用。"""
        matrix = _to_channel_matrix(reference, "reference")
        if matrix.shape[0] == 0:
            raise ValueError("参考集为空（验证集没有任何窗口）")

        finite = np.isfinite(matrix)
        self._reference_clean = [matrix[finite[:, j], j] for j in range(matrix.shape[1])]
        self._reference_matrix = matrix
        self._reference_name = name
        self._detector = ChannelKSDetector(min_samples=self.min_samples, method=self.ks_method)
        self._detector.set_reference(matrix)
        return self

    @property
    def n_channels(self) -> int:
        if self._reference_clean is None:
            raise RuntimeError("尚未调用 set_reference()")
        return len(self._reference_clean)

    @property
    def reference_name(self) -> str:
        return self._reference_name or "reference"

    # ------------------------------------------------------------------ 计算
    def compute(self, target: ArrayLike, tag: str = "") -> List[Dict]:
        """计算目标集（FPM 适应集）与参考集的逐通道 KS 统计。

        返回长度为通道数 C 的记录列表，每条记录包含两侧样本量、均值 / 标准差 /
        中位数 / 极值、KS 统计量、p 值、是否有效、是否标记为"异常通道"及原因。
        """
        if self._detector is None or self._reference_clean is None:
            raise RuntimeError("尚未设置参考集：请先调用 set_reference()")

        matrix = _to_channel_matrix(target, "target")
        if matrix.shape[0] == 0:
            raise ValueError("目标集为空（Adaptation set 没有任何样本）")
        if matrix.shape[1] != self.n_channels:
            raise ValueError(
                f"通道数不匹配：参考集 {self.n_channels} 个通道，目标集 {matrix.shape[1]} 个通道；"
                f"验证集与适应集必须按相同的列顺序一一对应"
            )

        ks_result = self._detector.compute(test_data=matrix)
        finite = np.isfinite(matrix)
        # 保存清洗后的逐通道目标样本，供作图复用（与统计量使用同一份数据）
        self._target_clean = [matrix[finite[:, j], j] for j in range(self.n_channels)]

        rows: List[Dict] = []
        for j in range(self.n_channels):
            ref_j = self._reference_clean[j]
            tgt_j = self._target_clean[j]
            ref_stats = _describe(ref_j)
            tgt_stats = _describe(tgt_j)

            d = float(ks_result["ks_statistic"][j])
            p = float(ks_result["p_value"][j])
            valid = bool(ks_result["valid"][j])

            if not valid:
                reason = "insufficient_samples"
                flagged = False
            elif d <= self.d_threshold:
                # 偏移未超过阈值：p 值再小也只记为弱效应
                reason = "ok" if p >= self.p_threshold else "small_effect"
                flagged = False
            elif p < self.p_threshold:
                reason = "flagged"
                flagged = True
            else:
                reason = "not_significant"
                flagged = False

            rows.append({
                "channel": j,
                "reference_name": self.reference_name,
                "target_name": tag,
                "reference_sample_count": int(ref_j.size),
                "target_sample_count": int(tgt_j.size),
                "reference_mean": ref_stats["mean"],
                "reference_std": ref_stats["std"],
                "reference_median": ref_stats["median"],
                "reference_min": ref_stats["min"],
                "reference_max": ref_stats["max"],
                "target_mean": tgt_stats["mean"],
                "target_std": tgt_stats["std"],
                "target_median": tgt_stats["median"],
                "target_min": tgt_stats["min"],
                "target_max": tgt_stats["max"],
                "ks_statistic": d,
                "p_value": p,
                "valid": valid,
                "flagged": flagged,
                "reason": reason,
            })

        self.rows = rows
        self.validate(rows)
        self.history.extend([{**row, "update": tag} for row in rows])
        return rows

    # ------------------------------------------------------------------ 校验
    def validate(self, rows: Optional[List[Dict]] = None) -> List[str]:
        """校验计算结果的完整性与一致性。

        结构性错误（通道数不符、通道序号不连续、有效通道出现缺失值、统计量越界）
        直接抛 ``ValueError``；统计性异常（如参考通道几乎恒定导致 D 饱和）作为
        警告返回。
        """
        rows = self.rows if rows is None else rows
        if len(rows) != self.n_channels:
            raise ValueError(
                f"结果行数为 {len(rows)}，与通道数 {self.n_channels} 不一致"
            )
        channels = [row["channel"] for row in rows]
        if channels != list(range(self.n_channels)):
            raise ValueError(f"通道序号必须从 0 连续到 {self.n_channels - 1}，实际为 {channels}")

        warnings: List[str] = []
        for row in rows:
            j = row["channel"]
            d, p = row["ks_statistic"], row["p_value"]
            if row["valid"]:
                if not np.isfinite(d) or not np.isfinite(p):
                    raise ValueError(f"通道 {j} 标记为有效但 KS 统计量/p 值缺失")
                if not 0.0 <= d <= 1.0:
                    raise ValueError(f"通道 {j} 的 KS 统计量越界：{d}")
                if not 0.0 <= p <= 1.0:
                    raise ValueError(f"通道 {j} 的 p 值越界：{p}")
                if row["reference_sample_count"] < self.min_samples:
                    raise ValueError(f"通道 {j} 标记为有效但参考样本数不足")
                if row["target_sample_count"] < self.min_samples:
                    raise ValueError(f"通道 {j} 标记为有效但目标样本数不足")
                if row["reference_std"] == 0.0:
                    warnings.append(
                        f"通道 {j} 的验证集分布方差为 0（近乎恒定），KS 统计量可能饱和"
                    )
            else:
                if not np.isnan(d) or not np.isnan(p):
                    raise ValueError(f"通道 {j} 标记为无效但 KS 统计量/p 值不是 NaN")
                if row["reason"] != "insufficient_samples":
                    raise ValueError(f"通道 {j} 标记为无效但原因不是 insufficient_samples")
                if row["flagged"]:
                    raise ValueError(f"通道 {j} 标记为无效但仍被标记为异常通道")
        return warnings

    # ------------------------------------------------------------------ 落盘
    def save(
        self,
        out_dir: str,
        stem: str,
        save_figures: bool = True,
        rows: Optional[List[Dict]] = None,
    ) -> Dict[str, str]:
        """写出逐通道汇总表（6 位小数）、异常通道标记说明与分布对比图。"""
        rows = self.rows if rows is None else rows
        os.makedirs(out_dir, exist_ok=True)
        paths: Dict[str, str] = {}

        csv_path = os.path.join(out_dir, f"{stem}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)
            for row in rows:
                writer.writerow([_fmt(row[column]) for column in CSV_COLUMNS])
        paths["csv"] = csv_path

        flags_path = os.path.join(out_dir, f"{stem}_flags.txt")
        with open(flags_path, "w") as f:
            f.write(self._format_flag_report(rows, stem))
        paths["flags"] = flags_path

        self.figures = []
        if save_figures and self.max_figures > 0:
            self.figures = self._save_figures(out_dir, stem, rows)
            for j, path in enumerate(self.figures):
                paths[f"figure_{j}"] = path

        return paths

    def append_history_csv(self, path: str, stem: str, rows: Optional[List[Dict]] = None) -> str:
        """把所有更新轮次的记录追加到一个长表 CSV（每行一个 更新×通道）。"""
        rows = self.rows if rows is None else rows
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new_file = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(("update",) + CSV_COLUMNS)
            for row in rows:
                writer.writerow([stem] + [_fmt(row[column]) for column in CSV_COLUMNS])
        return path

    # ------------------------------------------------------------------ 内部：报告文本
    def _format_flag_report(self, rows: List[Dict], stem: str) -> str:
        flagged = [row for row in rows if row["flagged"]]
        borderline = [row for row in rows if (not row["flagged"]) and row["valid"]
                      and row["ks_statistic"] > self.d_threshold]
        lines = [
            f"# {stem}",
            f"reference = {self.reference_name} (n per channel = {rows[0]['reference_sample_count']})",
            f"target    = {rows[0]['target_name'] or 'adaptation set'} "
            f"(n per channel = {rows[0]['target_sample_count']})",
            f"D_THRESHOLD = {self.d_threshold:.6f}    P_THRESHOLD = {self.p_threshold:.6f}",
            f"flagged channels (D > D_THRESHOLD and p < P_THRESHOLD): {len(flagged)}/{len(rows)}",
        ]
        for row in flagged:
            lines.append(
                f"  channel {row['channel']:02d}: D={row['ks_statistic']:.6f} "
                f"p={row['p_value']:.6f} | ref mean/std={row['reference_mean']:.4f}/"
                f"{row['reference_std']:.4f} -> tgt mean/std={row['target_mean']:.4f}/"
                f"{row['target_std']:.4f}"
            )
        if not flagged:
            lines.append("  (none)")
        if borderline:
            lines.append(
                "channels with D > D_THRESHOLD but p >= P_THRESHOLD (not flagged): "
                + ", ".join(str(row["channel"]) for row in borderline)
            )
        invalid = [row["channel"] for row in rows if not row["valid"]]
        if invalid:
            lines.append(f"channels without enough valid samples: {invalid}")
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------ 内部：作图
    def _save_figures(self, out_dir: str, stem: str, rows: List[Dict]) -> List[str]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        paths: List[str] = []

        # 1) 概览：逐通道 D_j 柱状图（标记通道高亮 + 阈值线）
        channels = [row["channel"] for row in rows]
        values = np.asarray([row["ks_statistic"] for row in rows], dtype=float)
        colors = ["tab:red" if row["flagged"] else "tab:blue" for row in rows]

        fig, ax = plt.subplots(figsize=(max(8.0, 0.28 * len(rows)), 3.2), dpi=150)
        ax.bar(channels, np.nan_to_num(values, nan=0.0), color=colors)
        ax.axhline(self.d_threshold, color="k", ls="--", lw=1,
                   label=f"D threshold = {self.d_threshold:g}")
        ax.set_xticks(channels)
        ax.set_xticklabels([str(c) for c in channels], fontsize=6)
        ax.set_xlabel("channel")
        ax.set_ylabel("KS statistic D_j")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{stem}: per-channel KS (adaptation set vs {self.reference_name})")
        ax.legend(fontsize=7)
        overview_path = os.path.join(out_dir, f"{stem}_overview.png")
        fig.tight_layout()
        fig.savefig(overview_path)
        plt.close(fig)
        paths.append(overview_path)

        # 2) 细节：D 最大的若干通道的直方图 + ECDF 对比
        top = sorted(rows, key=lambda row: (-np.nan_to_num(row["ks_statistic"], nan=-1.0),
                                           row["channel"]))[: self.max_figures]
        for row in top:
            j = row["channel"]
            if not row["valid"]:
                continue
            ref_j = self._reference_clean[j]
            target_j = self._target_clean[j]
            paths.append(self._save_channel_figure(plt, out_dir, stem, row, ref_j, target_j))
        return paths

    def _save_channel_figure(self, plt, out_dir, stem, row, ref_j, target_j) -> str:
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0), dpi=150)

        # 左：归一化直方图
        low = min(np.min(ref_j), np.min(target_j))
        high = max(np.max(ref_j), np.max(target_j))
        if high == low:
            high = low + 1e-6
        bins = np.linspace(low, high, 40)
        axes[0].hist(ref_j, bins=bins, density=True, alpha=0.5,
                     label=f"{self.reference_name} (n={row['reference_sample_count']})")
        axes[0].hist(target_j, bins=bins, density=True, alpha=0.5,
                     label=f"target (n={row['target_sample_count']})")
        axes[0].set_title(f"channel {row['channel']:02d}: histogram")
        axes[0].legend(fontsize=7)

        # 右：经验累积分布函数
        for values, label in ((ref_j, self.reference_name), (target_j, "target")):
            ordered = np.sort(values)
            ecdf = np.arange(1, ordered.size + 1) / ordered.size
            axes[1].step(ordered, ecdf, where="post", lw=1.2, label=label)
        axes[1].set_title(
            f"ECDF: D={row['ks_statistic']:.6f}, p={row['p_value']:.6f}, "
            f"{'FLAGGED' if row['flagged'] else 'ok'}"
        )
        axes[1].set_xlabel("value")
        axes[1].set_ylabel("ECDF")
        axes[1].legend(fontsize=7)

        path = os.path.join(out_dir, f"{stem}_ch{row['channel']:02d}.png")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path
