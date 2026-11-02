"""基于表征空间 MMD 的流式异常检测（测试阶段，无需训练/标签）。

流程
----
1. 参考集：测试流中**最先到达的前 N 个窗口**（默认视为正常），用模型的
   `get_representations` 提取表征 z（MLP 为 128 维且已 L2 归一化；
   TimesNet 为 d_model 维，未归一化），并把参考表征与核参数落盘。
2. 在线打分：对之后到达的每个窗口 z_t，计算它与参考集 R={r_1..r_m} 的 MMD²：

       MMD²({z}, R) = k(z,z) + (1/m²)Σ_iΣ_j k(r_i,r_j) - (2/m)Σ_j k(z,r_j)

   核函数默认高斯核 k(a,b)=exp(-γ‖a-b‖²)，γ 由中位数启发式从参考集自身估计。
3. 一级：MMD² > τ_mmd 的窗口登记进**候选漂移池**；τ_mmd 由参考窗口的留一法 MMD² 分布
   的 q 分位数给出（近似把误报率控制在 1-q）。
4. 二级分类（分数 × MMD 的联合判定），记 s 为重构异常分数、τ_score 为验证集正常分数
   q 分位：

       r     = clip((M - τ_mmd) / (M_max - τ_mmd), 0, 1)      # MMD 归一化
       upper = τ_score · (1 + sigmoid(r))

       s > upper                  → 异常 (ANOMALY=1)
       τ_score < s ≤ upper        → 漂移 + 异常 (DRIFT_ANOMALY=2)
       s ≤ τ_score 且 s > Q3 且 M > τ_mmd → 漂移(未异常) (DRIFT_ONLY=3)
       其余                       → 正常 (NORMAL=0)

   Q3 为验证集正常分数的 75 分位。
5. 三级：对标签 1、2 的窗口计算它与**验证集正常样本**参考集（μ_val, Σ_val）的马氏距离

       d²(z) = (z - μ_val)ᵀ Σ_val⁻¹ (z - μ_val)

   阈值随 MMD 自适应（MMD 越强越信任漂移信号，分位越松）：

       p_t = p_min + (p_max - p_min) · clip((M_t - τ_mmd)/(M_max - τ_mmd), 0, 1)
       τ_maha(t) = quantile(验证集 d², 1 - p_t)

   p_min = 1%（上分位 1%），p_max = 10%。M_max 默认对 RBF 取理论最大值 2
   （MMD²∈[0,2]），其他核用 `τ_mmd + 2·(τ_mmd − median(参考 MMD²))`，可用
   `--mmd-max-anchor` 覆盖。马氏结果只作为复核与标注，不改变上面的分档；
   指标中标签 1、2 都计为正类。

用法
----
python mmd_detector.py --n-ref 500 --quantile 0.99 DATA.NAME SMD_1-7
python mmd_detector.py --n-ref 500 --p-max 0.10 --mmd-max-anchor 1.5 DATA.NAME SMD_1-7

注意
----
- 单样本（n=1）时 MMD² 退化为「核均值嵌入意义下的新颖度分数」，不是严格的双样本
  检验；它单调等价于 1 - mean_j k(z, r_j)，但仍按上式实现以便与块级 MMD 对齐。
- 估计量使用有偏版本（参考项含对角线），因为无偏版本在 n=1 时分母 n(n-1)=0。
- 马氏距离的 μ/Σ 用验证集全部窗口估计（本项目验证集取自训练数据尾部，全为正常），
  与 MMD 用测试流前 N 个窗口的参考集相互独立，二者互补。
"""
import argparse
import os

import numpy as np
import torch
from scipy.stats import chi2
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from datasets.loader import get_test_dataloader, get_val_dataloader
from models.build import build_model
from trainer import prepare_inputs
from utils.misc import mkdir, set_devices, set_seeds
from utils.parser import load_config


# 窗口分类标签
LABEL_NORMAL = 0          # 正常
LABEL_ANOMALY = 1         # 异常
LABEL_DRIFT_ANOMALY = 2   # 漂移 + 异常
LABEL_DRIFT_ONLY = 3      # 漂移（未异常）
LABEL_NAMES = {
    LABEL_NORMAL: "normal",
    LABEL_ANOMALY: "anomaly",
    LABEL_DRIFT_ANOMALY: "drift+anomaly",
    LABEL_DRIFT_ONLY: "drift",
}


# ----------------------------------------------------------------------
# 核函数
# ----------------------------------------------------------------------
def pairwise_sq_dist(A, B):
    """A: [n, D], B: [m, D] -> [n, m]，逐对欧氏距离平方。"""
    return (
        A.pow(2).sum(dim=1, keepdim=True)
        + B.pow(2).sum(dim=1).unsqueeze(0)
        - 2.0 * (A @ B.T)
    ).clamp_min(0.0)


def self_kernel(Z, kernel):
    """k(z, z) 的逐样本取值。"""
    if kernel == "rbf":
        return torch.ones(Z.shape[0], device=Z.device, dtype=Z.dtype)
    return Z.pow(2).sum(dim=1)  # linear


def pairwise_kernel(A, B, gamma=None, kernel="rbf"):
    """rbf: exp(-γ‖a-b‖²)；linear: <a,b>（表征已 L2 归一化时即余弦相似度）。"""
    if kernel == "rbf":
        return torch.exp(-gamma * pairwise_sq_dist(A, B))
    if kernel == "linear":
        return A @ B.T
    raise ValueError(f"Unknown kernel: {kernel}")


def median_heuristic_gamma(Z, max_samples=2000):
    """γ = 1 / (2 * median(‖a-b‖²))，只用上三角（不含对角线），避免 0 主导。"""
    m = Z.shape[0]
    if m < 2:
        return torch.tensor(1.0, device=Z.device, dtype=Z.dtype)
    if m > max_samples:
        idx = torch.randperm(m, device=Z.device)[:max_samples]
        Z = Z[idx]
    d2 = pairwise_sq_dist(Z, Z)
    rows, cols = torch.triu_indices(Z.shape[0], Z.shape[0], offset=1)
    med = d2[rows, cols].median()
    med = torch.clamp(med, min=1e-12)
    return 1.0 / (2.0 * med)


# ----------------------------------------------------------------------
# 验证集参考集上的马氏距离（二级判定）
# ----------------------------------------------------------------------
class MahalanobisReference:
    """由验证集正常窗口的表征估计 μ 与 Σ，用于计算表征空间的马氏距离。"""

    def __init__(self, model, max_samples=20000):
        self.model = model
        self.max_samples = max_samples

        self.mean = None        # [D]
        self.cov_inv = None     # [D, D]
        self.dim = None
        self.n = 0
        self.val_scores = None  # 验证集窗口自身的马氏距离，作为分位数池

    @torch.no_grad()
    def fit(self, dataloader):
        reprs = []
        for inputs in dataloader:
            inputs, _ = prepare_inputs(inputs)
            reprs.append(self.model.get_representations(inputs))
        R = torch.cat(reprs, dim=0)
        if R.shape[0] > self.max_samples:
            idx = torch.randperm(R.shape[0], device=R.device)[: self.max_samples]
            R = R[idx]
        assert R.shape[0] >= 2, "验证窗口不足 2 个，无法估计协方差"

        self.n, self.dim = R.shape
        self.mean = R.mean(dim=0)
        self.cov_inv = torch.linalg.pinv(torch.cov(R.T))

        # 验证集自身的马氏距离分布：这些点参与了 μ/Σ 的估计，分布略偏小
        self.val_scores = self.distance(R).cpu().numpy()
        print(
            f"[info] 马氏参考集: n={self.n}, D={self.dim}, "
            f"验证集 d² 分布 min={self.val_scores.min():.3f}, "
            f"median={np.median(self.val_scores):.3f}, max={self.val_scores.max():.3f}"
        )

    def distance(self, z):
        """z: [B, D] -> [B] 马氏距离平方 d²。"""
        diff = z - self.mean
        return ((diff @ self.cov_inv) * diff).sum(dim=1)


# ----------------------------------------------------------------------
# 候选漂移池 / 自适应分位数
# ----------------------------------------------------------------------
def adaptive_percentile(mmd, m_base, m_max, p_min=0.01, p_max=0.10):
    """p_t = p_min + (p_max - p_min) · min(1, max(0, (M_t - M_base)/(M_max - M_base)))。

    MMD 越大 → p_t 越靠近 p_max → 马氏阈值取更低的分位（top 10% 而非 top 1%），
    即越信任漂移信号、对马氏证据要求越松。
    """
    if m_max <= m_base:
        return float(p_max)
    ratio = min(1.0, max(0.0, (mmd - m_base) / (m_max - m_base)))
    return float(p_min + (p_max - p_min) * ratio)


class CandidateDriftPool:
    """记录 MMD² > τ_mmd 的候选漂移窗口，分类完成后回填结果并出池。"""

    def __init__(self, capacity=10000):
        self.capacity = capacity
        self.records = {}         # idx -> {"mmd": float, "p": float}
        self.n_added = 0
        self.n_evicted = 0
        self.n_outcomes = {
            LABEL_NORMAL: 0, LABEL_ANOMALY: 0,
            LABEL_DRIFT_ANOMALY: 0, LABEL_DRIFT_ONLY: 0,
        }

    def add(self, idx, mmd, p):
        self.records[idx] = {"mmd": float(mmd), "p": float(p)}
        self.n_added += 1
        while len(self.records) > self.capacity:
            oldest = next(iter(self.records))
            self.records.pop(oldest)
            self.n_evicted += 1

    def resolve(self, idx, label):
        """登记该候选窗口的分类结果并出池。"""
        self.records.pop(idx, None)
        self.n_outcomes[label] = self.n_outcomes.get(label, 0) + 1

    def __len__(self):
        return len(self.records)

    def summary(self):
        detail = ", ".join(f"{LABEL_NAMES[k]}={v}" for k, v in self.n_outcomes.items())
        return (f"candidates={self.n_added}, {detail}, "
                f"evicted={self.n_evicted}, pending={len(self.records)}")


# ----------------------------------------------------------------------
# 流式检测器
# ----------------------------------------------------------------------
class MMDStreamDetector:
    def __init__(
        self,
        cfg,
        model,
        n_ref=500,
        kernel="rbf",
        threshold_mode="quantile",
        quantile=0.99,
        std_k=3.0,
        chunk_size=1024,
        save_dir=None,
        maha_threshold_mode="quantile",
        maha_max_samples=20000,
        score_quantile=0.99,
        q3_quantile=0.75,
        p_min=0.01,
        p_max=0.10,
        mmd_max_anchor=None,
        pool_capacity=10000,
    ):
        assert n_ref >= 2, "n_ref 至少为 2，否则无法做留一法标定"
        assert 0.0 < p_min <= p_max < 1.0, "需要 0 < p_min <= p_max < 1"
        self.cfg = cfg
        self.model = model
        self.model.eval()
        self.n_ref = n_ref
        self.kernel = kernel
        self.threshold_mode = threshold_mode
        self.quantile = quantile
        self.std_k = std_k
        self.chunk_size = chunk_size
        self.save_dir = mkdir(save_dir or cfg.RESULT_DIR)
        self.maha_threshold_mode = maha_threshold_mode
        self.maha_max_samples = maha_max_samples
        self.score_quantile = score_quantile
        self.q3_quantile = q3_quantile
        self.p_min = p_min
        self.p_max = p_max
        self.mmd_max_anchor = mmd_max_anchor

        self.gamma = None
        self.ref_repr = None            # [N, D] 参考窗口表征
        self.ref_total_kernel = None    # (1/m²)ΣΣ k(r_i, r_j)
        self.ref_row_sum = None         # 每行对全体参考点的核和，用于留一法
        self.ref_self_kernel = None     # k(r_i, r_i)
        self.n_ref_used = 0
        self.ref_loo_scores = None
        self.threshold = None
        self.maha = None                # MahalanobisReference，三级判定用
        self.score_threshold = None     # 异常分数阈值（验证集正常分数分位数）
        self.q3 = None                  # 验证集正常分数的 Q3（Q3 分位）
        self.val_maha_sorted = None     # 验证集马氏距离的升序数组，供分位数查询
        self.pool = CandidateDriftPool(capacity=pool_capacity)

    # -------------------------- 参考集 --------------------------
    @torch.no_grad()
    def fit_reference(self, dataloader):
        """把测试流最前面的 n_ref 个窗口作为参考集，提取表征并标定阈值。"""
        reprs, n = [], 0
        for inputs in dataloader:
            inputs, _ = prepare_inputs(inputs)
            z = self.model.get_representations(inputs)
            reprs.append(z)
            n += z.shape[0]
            if n >= self.n_ref:
                break
        self.ref_repr = torch.cat(reprs, dim=0)[: self.n_ref]
        self.n_ref_used = self.ref_repr.shape[0]
        if self.n_ref_used < self.n_ref:
            print(f"[warn] 可用窗口仅 {self.n_ref_used} 个 < n_ref={self.n_ref}，按实际数量使用")
        if self.n_ref_used < 2:
            raise ValueError("参考窗口不足 2 个，无法做留一法标定")
        print(f"[info] 参考集表征形状: {tuple(self.ref_repr.shape)}")

        self.gamma = median_heuristic_gamma(self.ref_repr) if self.kernel == "rbf" else None

        # 参考项只算一次：O(m²)，用分块控制显存
        m = self.n_ref_used
        total = self.ref_repr.new_zeros(())
        row_sum = self.ref_repr.new_zeros(m)
        for start in range(0, m, self.chunk_size):
            end = min(start + self.chunk_size, m)
            K = pairwise_kernel(self.ref_repr[start:end], self.ref_repr, self.gamma, self.kernel)
            total = total + K.sum()
            row_sum[start:end] = K.sum(dim=1)
        self.ref_total_kernel = total / (m * m)
        self.ref_row_sum = row_sum
        self.ref_self_kernel = self_kernel(self.ref_repr, self.kernel)

        # 留一法标定：参考窗口在“去掉自己”的参考集上的 MMD²
        self.ref_loo_scores = self._reference_loo_scores()
        scores_np = self.ref_loo_scores.cpu().numpy()
        if self.threshold_mode == "quantile":
            self.threshold = float(np.quantile(scores_np, self.quantile))
        else:
            self.threshold = float(scores_np.mean() + self.std_k * scores_np.std(ddof=1))

        gamma_str = f"{float(self.gamma):.6f}" if self.gamma is not None else "N/A"
        print(f"[info] MMD 参考集统计: m={m}, kernel={self.kernel}, gamma={gamma_str}")
        print(
            f"[info] 参考窗口 MMD² 分布: min={scores_np.min():.4f}, "
            f"median={np.median(scores_np):.4f}, max={scores_np.max():.4f}"
        )
        print(f"[info] 阈值({self.threshold_mode}): {self.threshold:.6f}")

    def _reference_loo_scores(self):
        """对每个参考点 i，用 R\\{i} 作为参考集重新计算 MMD²，O(m) 次回代。"""
        m = self.n_ref_used
        total = self.ref_total_kernel * (m * m)      # 还原成总和
        row_sum, k_self = self.ref_row_sum, self.ref_self_kernel
        out = []
        for i in range(m):
            sum_excl = total - 2.0 * row_sum[i] + k_self[i]
            t_excl = sum_excl / ((m - 1) ** 2)
            cross_excl = (row_sum[i] - k_self[i]) / (m - 1)
            out.append(k_self[i] + t_excl - 2.0 * cross_excl)
        return torch.stack(out)

    @torch.no_grad()
    def fit_mahalanobis(self, val_loader):
        """用验证集正常窗口标定：马氏参考集、异常分数阈值、自适应分位数的上锚点。"""
        self.maha = MahalanobisReference(self.model, max_samples=self.maha_max_samples)
        self.maha.fit(val_loader)
        self.val_maha_sorted = np.sort(self.maha.val_scores)

        # 异常分数阈值：验证集正常窗口重构分数的 q 分位数
        scores = []
        for inputs in val_loader:
            inputs, _ = prepare_inputs(inputs)
            scores.append(self.model.get_anomaly_scores(inputs))
        val_scores = torch.cat(scores).cpu().numpy()
        self.score_threshold = float(np.quantile(val_scores, self.score_quantile))
        self.q3 = float(np.quantile(val_scores, self.q3_quantile))
        print(f"[info] 异常分数阈值(q={self.score_quantile}): {self.score_threshold:.6f}")
        print(f"[info] 验证集正常分数 Q3(q={self.q3_quantile}): {self.q3:.6f}")

        # 自适应分位数的上锚点 M_max：MMD 达到该值时分位数取到 p_max
        if self.mmd_max_anchor is None:
            if self.kernel == "rbf":
                # RBF 下 MMD² = 1 + T - 2·cross ∈ [0, 2]
                self.mmd_max_anchor = 2.0
            else:
                med = float(np.median(self.ref_loo_scores.cpu().numpy()))
                self.mmd_max_anchor = self.threshold + 2.0 * max(self.threshold - med, 1e-6)
        self.mmd_max_anchor = max(float(self.mmd_max_anchor), self.threshold + 1e-6)
        print(
            f"[info] 自适应分位数: p∈[{self.p_min:.2%}, {self.p_max:.2%}], "
            f"M_base={self.threshold:.6f}, M_max={self.mmd_max_anchor:.6f}"
        )

    def maha_threshold_for_p(self, p):
        """给定上分位 p，返回马氏距离阈值：经验 (1-p) 分位 或 χ²(D) 的 (1-p) 分位。"""
        if self.maha_threshold_mode == "chi2":
            return float(chi2.ppf(1.0 - p, df=self.maha.dim))
        n = self.val_maha_sorted.shape[0]
        k = int(np.clip(np.ceil((1.0 - p) * n) - 1, 0, n - 1))   # 最近秩
        return float(self.val_maha_sorted[k])

    # -------------------------- 在线打分 --------------------------
    def score_repr(self, z):
        """z: [B, D] 窗口表征 -> [B] 与参考集的 MMD²。"""
        k_self = self_kernel(z, self.kernel)
        cross = pairwise_kernel(z, self.ref_repr, self.gamma, self.kernel).mean(dim=1)
        return k_self + self.ref_total_kernel - 2.0 * cross

    @torch.no_grad()
    def score(self, x):
        """x: [B, L, C] 窗口批 -> [B] 每个窗口与参考集的 MMD²。"""
        return self.score_repr(self.model.get_representations(x))

    @torch.no_grad()
    def detect(self, dataloader):
        """按时间顺序遍历测试流：MMD → 分数×MMD 联合分类 → 自适应马氏复核。

        返回 dict：
            mmd_scores / anomaly_scores / labels / indices    MMD²、异常分数、真实标签、全局序号
            upper_bounds            每个窗口的动态上界 τ_score·(1+sigmoid(r))
            window_labels           4 分类：0 正常 / 1 异常 / 2 漂移+异常 / 3 漂移(未异常)
            gate_pos                标签 1、2 的窗口在数组中的下标
            gate_indices / gate_representations / gate_maha
            gate_percentiles / gate_thresholds / gate_confirmed   马氏复核信息
            pool_summary            候选漂移池统计
        """
        mmd_scores, anomaly_scores, labels, indices, upper_bounds = [], [], [], [], []
        w_labels = []
        g_pos, g_idx, g_repr, g_maha = [], [], [], []
        g_p, g_thr, g_conf = [], [], []
        start, pos = 0, 0
        for inputs in dataloader:
            inputs, y = prepare_inputs(inputs)
            B = inputs.shape[0]
            skip = max(0, self.n_ref_used - start)   # 本批中属于参考集的窗口数
            if skip < B:
                x = inputs[skip:]
                z = self.model.get_representations(x)
                m = self.score_repr(z)                 # MMD²
                s = self.model.get_anomaly_scores(x)   # 重构异常分数
                gidx = torch.arange(start + skip, start + B, device=z.device)

                # ---------- 一级 + 二级：MMD 归一化 → 动态上界 → 四分类 ----------
                gap = max(self.mmd_max_anchor - self.threshold, 1e-12)
                r = ((m - self.threshold) / gap).clamp(0.0, 1.0)
                upper = self.score_threshold * (1.0 + torch.sigmoid(r))
                wl = torch.full_like(s, LABEL_NORMAL, dtype=torch.long)
                wl[(s <= self.score_threshold) & (s > self.q3) & (m > self.threshold)] = LABEL_DRIFT_ONLY
                wl[(s > self.score_threshold) & (s <= upper)] = LABEL_DRIFT_ANOMALY
                wl[s > upper] = LABEL_ANOMALY

                mmd_scores.append(m)
                anomaly_scores.append(s)
                upper_bounds.append(upper)
                w_labels.append(wl)
                labels.append(y[skip:])
                indices.append(gidx)

                # ---------- 候选漂移池：登记 MMD 超阈窗口并回填分类结果 ----------
                drift_rows = (m > self.threshold).nonzero(as_tuple=True)[0]
                if drift_rows.numel() > 0:
                    for row_i, mmd_v, g_i in zip(
                        drift_rows.cpu().numpy().tolist(),
                        m[drift_rows].cpu().numpy().tolist(),
                        gidx[drift_rows].cpu().numpy().tolist(),
                    ):
                        p_t = adaptive_percentile(
                            mmd_v, self.threshold, self.mmd_max_anchor, self.p_min, self.p_max)
                        self.pool.add(int(g_i), mmd_v, p_t)
                        self.pool.resolve(int(g_i), int(wl[row_i]))

                # ---------- 三级：对标签 1、2 做马氏复核（不改变分档） ----------
                gate_rows = ((wl == LABEL_ANOMALY) | (wl == LABEL_DRIFT_ANOMALY)).nonzero(
                    as_tuple=True)[0]
                if self.maha is not None and gate_rows.numel() > 0:
                    z_hit = z[gate_rows]
                    d2 = self.maha.distance(z_hit)
                    p_arr = np.array([
                        adaptive_percentile(float(v), self.threshold, self.mmd_max_anchor,
                                            self.p_min, self.p_max)
                        for v in m[gate_rows].cpu().numpy()
                    ], dtype=np.float64)
                    thr = np.array([self.maha_threshold_for_p(p) for p in p_arr], dtype=np.float64)
                    conf = d2.cpu().numpy() > thr

                    g_pos.append(gate_rows + pos)
                    g_idx.append(gidx[gate_rows])
                    g_repr.append(z_hit)
                    g_maha.append(d2)
                    g_p.append(torch.from_numpy(p_arr).to(z.device))
                    g_thr.append(torch.from_numpy(thr).to(z.device))
                    g_conf.append(torch.from_numpy(conf).to(z.device))
                pos += m.shape[0]
            start += B
        if len(mmd_scores) == 0:
            raise RuntimeError("参考集已覆盖全部测试窗口，没有可判定的流数据，请减小 n_ref")

        dev = mmd_scores[0].device
        empty_idx = torch.zeros(0, dtype=torch.long, device=dev)
        return {
            "mmd_scores": torch.cat(mmd_scores).cpu().numpy(),
            "anomaly_scores": torch.cat(anomaly_scores).cpu().numpy(),
            "upper_bounds": torch.cat(upper_bounds).cpu().numpy(),
            "window_labels": torch.cat(w_labels).cpu().numpy(),
            "labels": torch.cat(labels).cpu().numpy(),
            "indices": torch.cat(indices).cpu().numpy(),
            "gate_pos": (torch.cat(g_pos) if g_pos else empty_idx).cpu().numpy(),
            "gate_indices": (torch.cat(g_idx) if g_idx else empty_idx).cpu().numpy(),
            "gate_representations": (
                torch.cat(g_repr) if g_repr else torch.zeros(0, self.ref_repr.shape[1], device=dev)
            ).cpu().numpy(),
            "gate_maha": (torch.cat(g_maha) if g_maha else torch.zeros(0, device=dev)).cpu().numpy(),
            "gate_percentiles": (
                torch.cat(g_p) if g_p else torch.zeros(0, device=dev)
            ).cpu().numpy(),
            "gate_thresholds": (
                torch.cat(g_thr) if g_thr else torch.zeros(0, device=dev)
            ).cpu().numpy(),
            "gate_confirmed": (
                torch.cat(g_conf) if g_conf else torch.zeros(0, dtype=torch.bool, device=dev)
            ).cpu().numpy(),
            "pool_summary": self.pool.summary(),
        }

    # -------------------------- 结果 --------------------------
    @staticmethod
    def evaluate(scores, labels, pred):
        tp = np.sum((pred == 1) & (labels == 1))
        fp = np.sum((pred == 1) & (labels == 0))
        fn = np.sum((pred == 0) & (labels == 1))
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        results = {"Precision": precision, "Recall": recall, "F1": f1}
        if len(np.unique(labels)) > 1:
            results["AUROC"] = float(roc_auc_score(labels, scores))
            p, r, _ = precision_recall_curve(labels, scores)
            results["AUPRC"] = float(auc(r, p))
        return results

    def save(self, out):
        mmd_scores, anomaly_scores = out["mmd_scores"], out["anomaly_scores"]
        labels = out["labels"]
        np.save(os.path.join(self.save_dir, "mmd_reference_representations.npy"),
                self.ref_repr.cpu().numpy())
        np.save(os.path.join(self.save_dir, "mmd_reference_scores.npy"),
                self.ref_loo_scores.cpu().numpy())
        np.savez(
            os.path.join(self.save_dir, "mmd_reference_stats.npz"),
            gamma=np.array(float(self.gamma) if self.gamma is not None else np.nan),
            kernel=np.array(self.kernel),
            n_ref=np.array(self.n_ref_used),
            threshold=np.array(self.threshold),
            threshold_mode=np.array(self.threshold_mode),
            quantile=np.array(self.quantile),
            score_threshold=np.array(self.score_threshold),
            score_quantile=np.array(self.score_quantile),
            q3=np.array(self.q3),
            q3_quantile=np.array(self.q3_quantile),
            p_min=np.array(self.p_min),
            p_max=np.array(self.p_max),
            m_base=np.array(self.threshold),
            m_max=np.array(self.mmd_max_anchor),
        )
        np.save(os.path.join(self.save_dir, "mmd_test_scores.npy"), mmd_scores)
        np.save(os.path.join(self.save_dir, "anomaly_test_scores.npy"), anomaly_scores)
        np.save(os.path.join(self.save_dir, "window_upper_bounds.npy"), out["upper_bounds"])
        np.save(os.path.join(self.save_dir, "window_labels_pred.npy"), out["window_labels"])
        np.save(os.path.join(self.save_dir, "mmd_test_labels.npy"), labels)
        np.save(os.path.join(self.save_dir, "mmd_test_indices.npy"), out["indices"])

        # 马氏复核：只对标签 1（异常）与 2（漂移+异常）的窗口落盘
        np.save(os.path.join(self.save_dir, "maha_gate_indices.npy"), out["gate_indices"])
        np.save(os.path.join(self.save_dir, "maha_gate_scores.npy"), out["gate_maha"])
        np.save(os.path.join(self.save_dir, "maha_gate_representations.npy"),
                out["gate_representations"])
        np.save(os.path.join(self.save_dir, "maha_gate_percentiles.npy"),
                out["gate_percentiles"])
        np.save(os.path.join(self.save_dir, "maha_gate_thresholds.npy"),
                out["gate_thresholds"])
        np.save(os.path.join(self.save_dir, "maha_gate_confirmed.npy"),
                out["gate_confirmed"])

        if self.maha is not None:
            np.savez(
                os.path.join(self.save_dir, "maha_reference_stats.npz"),
                mean=self.maha.mean.cpu().numpy(),
                cov_inv=self.maha.cov_inv.cpu().numpy(),
                n=np.array(self.maha.n),
                dim=np.array(self.maha.dim),
                threshold_mode=np.array(self.maha_threshold_mode),
                p_min=np.array(self.p_min),
                p_max=np.array(self.p_max),
            )
            np.save(os.path.join(self.save_dir, "maha_reference_scores.npy"), self.maha.val_scores)

        # ---------------- 指标 ----------------
        wl = out["window_labels"]
        counts = {name: int(np.sum(wl == k)) for k, name in LABEL_NAMES.items()}
        # 标签 1（异常）与 2（漂移+异常）都计为正类
        pred = ((wl == LABEL_ANOMALY) | (wl == LABEL_DRIFT_ANOMALY)).astype(int)
        pred_score = (anomaly_scores > self.score_threshold).astype(int)

        lines = [
            "[labels] " + ", ".join(f"{k}={v}" for k, v in counts.items()),
            f"[binary] n_flag={int(pred.sum())}",
            "[binary] " + ", ".join(
                f"{k}: {v:.4f}" for k, v in self.evaluate(anomaly_scores, labels, pred).items()),
            f"[score only] n_flag={int(pred_score.sum())}",
            "[score only] " + ", ".join(
                f"{k}: {v:.4f}" for k, v in self.evaluate(anomaly_scores, labels, pred_score).items()),
            f"[pool] {out['pool_summary']}",
        ]
        if self.maha is not None:
            n_gate = len(out["gate_confirmed"])
            n_ok = int(np.sum(out["gate_confirmed"]))
            lines.append(f"[maha] gated={n_gate}, confirmed={n_ok}, rejected={n_gate - n_ok}")

        text = "\n".join(lines)
        with open(os.path.join(self.save_dir, "mmd_result.txt"), "w") as f:
            f.write(text + "\n")
        print(text)
        print(f"[info] 结果已保存到 {self.save_dir}")


# ----------------------------------------------------------------------
# 入口
# ----------------------------------------------------------------------
def parse_cli():
    parser = argparse.ArgumentParser(description="Representation-space MMD streaming anomaly detection")
    parser.add_argument("--cfg", dest="cfg_file", default=None, type=str, help="Path to the config file")
    parser.add_argument("--n-ref", type=int, default=500, help="参考窗口数量 N（测试流最前面的 N 个窗口）")
    parser.add_argument("--kernel", default="rbf", choices=["rbf", "linear"], help="核函数")
    parser.add_argument("--threshold-mode", default="quantile", choices=["quantile", "mean_std"],
                        help="阈值标定方式：参考窗口 MMD² 的分位数 / 均值+k 倍标准差")
    parser.add_argument("--quantile", type=float, default=0.99, help="quantile 模式下的分位数 q")
    parser.add_argument("--std-k", type=float, default=3.0, help="mean_std 模式下的 k")
    parser.add_argument("--maha-threshold-mode", default="quantile", choices=["quantile", "chi2"],
                        help="马氏阈值取法：验证集经验分位 / χ²(D) 理论分位")
    parser.add_argument("--maha-max-samples", type=int, default=20000,
                        help="估计 μ/Σ 时最多使用的验证窗口数")
    parser.add_argument("--score-quantile", type=float, default=0.99,
                        help="异常分数阈值：验证集正常窗口分数的分位数")
    parser.add_argument("--q3-quantile", type=float, default=0.75,
                        help="低分分支使用的 Q3 分位（默认 75%）")
    parser.add_argument("--p-min", type=float, default=0.01, help="自适应上分位下界（1%）")
    parser.add_argument("--p-max", type=float, default=0.10, help="自适应上分位上界（10%）")
    parser.add_argument("--mmd-max-anchor", type=float, default=None,
                        help="自适应分位数的 M_max；缺省 RBF 用 2.0，其他核由参考分布推出")
    parser.add_argument("--pool-capacity", type=int, default=10000, help="候选漂移池容量")
    parser.add_argument("--save-dir", default=None, help="结果目录，默认 cfg.RESULT_DIR")
    parser.add_argument("opts", nargs=argparse.REMAINDER, default=None, help="config.py 中的可覆盖项")
    return parser.parse_args()


def main():
    args = parse_cli()
    cfg = load_config(argparse.Namespace(cfg_file=args.cfg_file, opts=args.opts))
    set_devices(cfg.VISIBLE_DEVICES)
    set_seeds(cfg.SEED)

    model = build_model(cfg)
    ckpt = os.path.join(cfg.TRAIN.CHECKPOINT_DIR, "checkpoint_best.pth")
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"未找到预训练权重 {ckpt}，请先运行 main.py 完成训练")
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model_state"], strict=True)
    model.eval()

    # 流式要求时间顺序、步长 1，且不能丢尾批
    cfg.DATA.TEST_STEP = 1
    cfg.TEST.SHUFFLE = False
    cfg.TEST.DROP_LAST = False
    test_loader = get_test_dataloader(cfg)

    # 马氏参考集必须来自“正常”验证集
    if cfg.DATA.TRAIN_RATIO >= 1.0:
        print("[warn] DATA.TRAIN_RATIO >= 1.0 时验证集会退化为测试集（含异常），"
              "马氏参考集不再纯净，请把 TRAIN_RATIO 设为 < 1.0")

    detector = MMDStreamDetector(
        cfg,
        model,
        n_ref=args.n_ref,
        kernel=args.kernel,
        threshold_mode=args.threshold_mode,
        quantile=args.quantile,
        std_k=args.std_k,
        save_dir=args.save_dir,
        maha_threshold_mode=args.maha_threshold_mode,
        maha_max_samples=args.maha_max_samples,
        score_quantile=args.score_quantile,
        q3_quantile=args.q3_quantile,
        p_min=args.p_min,
        p_max=args.p_max,
        mmd_max_anchor=args.mmd_max_anchor,
        pool_capacity=args.pool_capacity,
    )
    detector.fit_reference(test_loader)
    detector.fit_mahalanobis(get_val_dataloader(cfg))
    out = detector.detect(test_loader)
    detector.save(out)


if __name__ == "__main__":
    main()
