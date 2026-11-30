from copy import deepcopy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from tta.adapter import Adapter
from tta.candi.channel_gate import ChannelWiseGate, KSDriftModulation
from drift.adaptation_drift_type import AdaptationDriftTypeTracker
from drift.adaptation_ks import AdaptationKSReport
from drift.features import DriftFeatureProvider
from models.optimizer import construct_optimizer
from scipy.stats import chi2


class TemporalEmbedding(nn.Module):
    def __init__(self, cfg):
        super(TemporalEmbedding, self).__init__()
        self.cfg = cfg
        self.d_model = cfg.SANA.d_model
        num_layers = 1
        kernel_size = 3
        layers = []
        in_channels = 1
        for i in range(num_layers):
            dilation = 2 ** i
            out_channels = self.d_model if i == num_layers - 1 else self.d_model
            layers.append(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=(kernel_size - 1) * dilation // 2,
                dilation=dilation
            )
            )
            layers.append(nn.ReLU())
            in_channels = out_channels
        self.tcn = nn.Sequential(*layers)

    def forward(self, x_enc):
        # x_enc: (B, 1, L) -> (B, D, L)
        enc_out = self.tcn(x_enc)
        enc_out = enc_out.mean(dim=2) # (B, D)
        return enc_out


class SANA(nn.Module):

    def __init__(self, cfg):
        super(SANA, self).__init__()
        self.cfg = cfg
        self.cfg_model = cfg.SANA
        self.n_var = cfg.DATA.N_VAR
        self.gating = nn.Parameter(self.cfg.TEST.TTA.CANDI.GATING_INIT * torch.ones(self.n_var))

        if self.cfg.SANA.TYPE == "TCN_iTrans":
            # Variable-wise Temporal Embedding
            self.temporal_embedding = nn.ModuleList([
                TemporalEmbedding(cfg) for _ in range(self.n_var)
            ])

            # Encoder
            self.encoder = Encoder(
                [
                    EncoderLayer(
                        AttentionLayer(
                            FullAttention(mask_flag=False, factor=None, attention_dropout=self.cfg_model.dropout,
                                        output_attention=self.cfg_model.output_attention), self.cfg_model.d_model, self.cfg_model.n_heads),
                        self.cfg_model.d_model,
                        self.cfg_model.d_ff,
                        dropout=self.cfg_model.dropout,
                        activation=self.cfg_model.activation
                    ) for l in range(self.cfg_model.e_layers)
                ],
                norm_layer=torch.nn.LayerNorm(self.cfg_model.d_model)
            )

            # Projection layer
            self.projection = nn.ModuleList([
                nn.Linear(self.cfg_model.d_model, self.cfg.DATA.WIN_SIZE) for _ in range(self.n_var)
            ])
        elif self.cfg.SANA.TYPE == "Linear":
            self.projection = nn.ModuleList([
                nn.Linear(self.cfg.DATA.WIN_SIZE, self.cfg.DATA.WIN_SIZE) for _ in range(self.n_var)
            ])
        else:
            raise ValueError(f"Unsupported SANA.TYPE: {self.cfg.SANA.TYPE}")

        # 逐通道门控（可选）：仅输入侧 SANA 会挂载，见 tta/candi/channel_gate.py
        # 为 None 时 forward() 行为与改造前完全一致
        self.channel_gate = None
        self._drift_features = None
        # 基于 KS 统计量的分布漂移感知调制（可选，仅输入侧）：(1 + alpha * R) 缩放修正量
        self.ks_modulation = None
        self._ks_statistics = None

    def set_drift_features(self, features):
        """设置门控网络使用的逐通道漂移特征（``[C, F]`` 或 ``[B, C, F]``）。

        只影响输入侧 SANA 的修正量缩放，不改变任何时空建模计算。
        """
        if self.channel_gate is None:
            raise RuntimeError("当前 SANA 未挂载逐通道门控（channel_gate 为 None）")
        self._drift_features = features

    def clear_drift_features(self):
        """清除漂移特征：门控退化为恒等（G = 1），恢复原有残差行为。"""
        self._drift_features = None

    def set_ks_statistics(self, ks_statistics):
        """设置逐通道 KS 统计量（``[C]`` 或 ``[B, C]``），用于计算漂移强度 R。

        R 只用于调制修正量大小（乘性系数 1 + alpha * R），不参与梯度。
        """
        if self.ks_modulation is None:
            raise RuntimeError("当前 SANA 未挂载 KS 漂移调制（ks_modulation 为 None）")
        self._ks_statistics = ks_statistics

    def clear_ks_statistics(self):
        """清除 KS 统计量：调制项退化为 1，恢复原有修正强度。"""
        self._ks_statistics = None

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (B, L, N) -> (B, N, L)

        if self.cfg.SANA.TYPE == "TCN_iTrans":
            enc_out = torch.stack([embed(x[:, i:i+1, :]) for i, embed in enumerate(self.temporal_embedding)], dim=1)  # (B, N, D)
            enc_out, attns = self.encoder(enc_out)

            dec_out = torch.stack([proj(enc_out[:, i, :]) for i, proj in enumerate(self.projection)], dim=1)  # (B, N, L)
        elif self.cfg.SANA.TYPE == "Linear":
            dec_out = torch.concat([embed(x[:, i:i+1, :]) for i, embed in enumerate(self.projection)], dim=1)
        else:
            raise ValueError(f"Unsupported SANA.TYPE: {self.cfg.SANA.TYPE}")
        dec_out = dec_out.permute(0, 2, 1)  # (B, N, L) -> (B, L, N)
        dec_out = dec_out * torch.tanh(self.gating)
        # 逐通道门控：只缩放修正量大小（X' = X + G ⊙ ΔX），方向仍由上面的时空建模决定
        if self.channel_gate is not None and self._drift_features is not None:
            dec_out = self.channel_gate.apply(dec_out, self._drift_features)
        # KS 漂移调制：X' = X + G_base ⊙ (1 + alpha * R) ⊙ ΔX（R 不参与梯度）
        if self.ks_modulation is not None and self._ks_statistics is not None:
            dec_out = self.ks_modulation(dec_out, self._ks_statistics)
        return dec_out
    
    
class CANDIAdapter(Adapter):
    def __init__(self, cfg, model, thresholder, **kwargs):
        super().__init__(cfg, model, thresholder)
        if self.cfg.TEST.TTA.CANDI.USE_SANA:
            for param in self.model.parameters():
                param.requires_grad = False
            #输入侧挂载SANA
            self.model.sana_in = SANA(cfg).cuda()
            for name, param in self.model.sana_in.named_parameters():
                param.requires_grad = True
            #逐通道门控：只挂在输入侧 SANA 上，用于缩放 SANA 的修正量
            gate_cfg = self.cfg.TEST.TTA.CANDI.CHANNEL_GATE
            if gate_cfg.ENABLED:
                self.model.sana_in.channel_gate = ChannelWiseGate(
                    input_dim=gate_cfg.INPUT_DIM,
                    hidden_dim=gate_cfg.HIDDEN_DIM,
                    init_bias=gate_cfg.INIT_BIAS,
                ).cuda()
            #KS 漂移调制：乘性系数 (1 + alpha * R)，只挂在输入侧 SANA 上，无参数、不参与梯度
            ks_cfg = self.cfg.TEST.TTA.CANDI.KS_MODULATION
            if ks_cfg.ENABLED:
                self.model.sana_in.ks_modulation = KSDriftModulation(
                    tau1=ks_cfg.TAU1,
                    tau2=ks_cfg.TAU2,
                    alpha=ks_cfg.ALPHA,
                ).cuda()
            #输出侧挂载SANA
            self.model.sana_out = SANA(cfg).cuda()
            for name, param in self.model.sana_out.named_parameters():
                param.requires_grad = True
            self.optimizer = construct_optimizer(self.model, self.cfg)
        else:  
            #如果没有使用SANA，就对模型的所有参数进行训练
            for param in self.model.parameters():
                param.requires_grad = True

        
        self.val_scores = kwargs['val_scores']
        self.val_inputs = kwargs['val_inputs']
        self.val_representations = self.model.get_representations(self.val_inputs)
        # Save val_representations to a file in numpy format
        val_repr_path = f"{self.cfg.RESULT_DIR}/val_representations.npy"
        np.save(val_repr_path, self.val_representations.detach().cpu().numpy())
        print(f"Validation representations saved to {val_repr_path}")

        self.val_representations_mean = torch.mean(self.val_representations, dim=0)
        self.val_representations_cov = torch.cov(self.val_representations.T)
        self.representations_cov_inv = torch.linalg.pinv(self.val_representations_cov)

        # Top-k (hard) selection
        self.topk = int(len(self.val_scores) * self.cfg.TEST.THRESHOLD.ANOMALY_RATIO / 100)
        topk_indices = np.argpartition(self.val_scores, -self.topk)[-self.topk:]
        self.topk_scores = self.val_scores[topk_indices]
        self.topk_inputs = self.val_inputs[topk_indices]
        self.topk_representations = self.val_representations[topk_indices]

        # Q1 ~ Q3 (moderate) selection
        self.q1 = np.percentile(self.val_scores, 25)
        self.q3 = np.percentile(self.val_scores, 75)
        moderate_mask = (self.val_scores > self.q1) & (self.val_scores < self.q3)
        moderate_indices = np.where(moderate_mask)[0]
        self.moderate_scores = self.val_scores[moderate_indices]
        self.moderate_inputs = self.val_inputs[moderate_indices]
        self.moderate_representations = self.val_representations[moderate_indices]

        self.samples_to_adapt_hard = []
        self.indices_to_adapt_hard = []  # 与 samples 一一对应的全局窗口索引
        self.n_samples_to_adapt_hard = 0
        self.total_samples_to_adapt_hard = 0
        self.total_anomalies_in_hard = 0

        self.samples_to_adapt_moderate = []
        self.indices_to_adapt_moderate = []
        self.n_samples_to_adapt_moderate = 0
        self.total_samples_to_adapt_moderate = 0
        self.total_anomalies_in_moderate = 0

        # 当前 batch 起点对应的全局窗口偏移（由每批 batch size 累加，避免最后一批不足时错位）
        self._window_offset = 0

        self.test_labels = kwargs['test_labels']

        # 逐通道门控所需的漂移特征提供器（仅在使用输入侧 SANA 且启用门控时构造）
        self.drift_feature_provider = None
        if self.cfg.TEST.TTA.CANDI.USE_SANA and self.cfg.TEST.TTA.CANDI.CHANNEL_GATE.ENABLED:
            gate_cfg = self.cfg.TEST.TTA.CANDI.CHANNEL_GATE
            drift_reference = kwargs.get("drift_reference")
            if drift_reference is None:
                # 未传入训练参考数据时，退化为使用验证集窗口（同属训练阶段的正常数据）
                drift_reference = kwargs["val_inputs"].detach().cpu().numpy()
                print("[channel-gate] drift_reference 未提供，改用验证集窗口估计参考统计量")
            self.drift_feature_provider = DriftFeatureProvider.from_reference_data(
                drift_reference,
                ks_statistics=kwargs.get("drift_ks_statistics"),
                config=self.cfg.TEST.DRIFT_TYPE,
                feature_clip=gate_cfg.FEATURE_CLIP,
            )
            print(f"[channel-gate] enabled: input_dim={gate_cfg.INPUT_DIM}, "
                  f"hidden_dim={gate_cfg.HIDDEN_DIM}, init_bias={gate_cfg.INIT_BIAS}, "
                  f"ks_feature={'on' if self.drift_feature_provider.ks_available else 'off (zeros)'}")

        # 适应集 vs 验证集的逐通道 KS 报告（只读诊断，不参与任何更新）
        self.adapt_ks_report = None
        self.adapt_ks_dir = None
        self.n_adapt_ks_reports = 0
        if self.cfg.TEST.TTA.CANDI.ADAPT_KS.ENABLED:
            adapt_ks_cfg = self.cfg.TEST.TTA.CANDI.ADAPT_KS
            self.adapt_ks_report = AdaptationKSReport(
                d_threshold=adapt_ks_cfg.D_THRESHOLD,
                p_threshold=adapt_ks_cfg.P_THRESHOLD,
                min_samples=adapt_ks_cfg.MIN_SAMPLES,
                max_figures=adapt_ks_cfg.MAX_FIGURES,
            )
            # 参考集：默认完整验证集窗口；REFERENCE=="train" 时改用训练集窗口（由 Predictor 传入）
            reference_name = str(adapt_ks_cfg.REFERENCE)
            if reference_name == "train":
                reference = kwargs.get("drift_reference")
                if reference is None:
                    raise ValueError(
                        "ADAPT_KS.REFERENCE=train 需要训练参考数据，"
                        "请由 Predictor 传入 drift_reference"
                    )
                reference = np.asarray(reference)
            elif reference_name == "validation":
                reference = self.val_inputs.detach().cpu().numpy()
            else:
                raise ValueError(f"未知的 ADAPT_KS.REFERENCE: {reference_name}")
            self.adapt_ks_report.set_reference(reference, name=reference_name)
            self.adapt_ks_dir = os.path.join(self.cfg.RESULT_DIR, "adapt_ks")
            os.makedirs(self.adapt_ks_dir, exist_ok=True)
            print(f"[adapt-ks] enabled: reference={reference_name} with shape "
                  f"{tuple(reference.shape)}, out_dir={self.adapt_ks_dir}")

        # 适应集逐通道漂移类型（只读诊断）：hard / moderate 各用一条独立的均值轨迹
        self.adapt_drift_trackers = {}
        self.adapt_drift_dir = None
        self.n_adapt_drift_reports = 0
        if self.cfg.TEST.TTA.CANDI.ADAPT_DRIFT_TYPE.ENABLED:
            adt_cfg = self.cfg.TEST.TTA.CANDI.ADAPT_DRIFT_TYPE
            drift_reference = kwargs.get("drift_reference")
            reference_source = "train windows"
            if drift_reference is None:
                # 未传入训练参考数据时，用验证集窗口（训练阶段尾段的正常数据）估计参考统计量
                drift_reference = self.val_inputs.detach().cpu().numpy()
                reference_source = "validation windows"
            self.adapt_drift_dir = os.path.join(self.cfg.RESULT_DIR, "adapt_drift_type")
            os.makedirs(self.adapt_drift_dir, exist_ok=True)
            for name in ("hard", "moderate"):
                self.adapt_drift_trackers[name] = AdaptationDriftTypeTracker.from_reference_data(
                    drift_reference,
                    config=self.cfg.TEST.DRIFT_TYPE,
                    max_figures=adt_cfg.MAX_FIGURES,
                )
            print(f"[adapt-drift-type] enabled: reference={reference_source}, "
                  f"trackers={list(self.adapt_drift_trackers)}, out_dir={self.adapt_drift_dir}")

        # KS 漂移调制所用的逐通道 KS 统计量来源
        self.ks_modulation_source = None
        ks_cfg = self.cfg.TEST.TTA.CANDI.KS_MODULATION
        if ks_cfg.ENABLED:
            self.ks_modulation_source = str(ks_cfg.SOURCE)
            if self.ks_modulation_source == "test_global":
                ks_statistics = kwargs.get("drift_ks_statistics")
                if ks_statistics is None:
                    raise ValueError(
                        "KS_MODULATION.SOURCE=test_global 需要逐通道 KS 统计量，"
                        "请由 Predictor 传入 drift_ks_statistics"
                    )
                self._apply_ks_statistics(ks_statistics, "test_global")
            elif self.ks_modulation_source == "adaptation_set":
                if not self.cfg.TEST.TTA.CANDI.ADAPT_KS.ENABLED:
                    raise ValueError(
                        "KS_MODULATION.SOURCE=adaptation_set 需要同时开启 "
                        "TEST.TTA.CANDI.ADAPT_KS.ENABLED"
                    )
            else:
                raise ValueError(f"未知的 KS_MODULATION.SOURCE: {self.ks_modulation_source}")
            print(f"[ks-modulation] enabled: tau1={ks_cfg.TAU1}, tau2={ks_cfg.TAU2}, "
                  f"alpha={ks_cfg.ALPHA}, source={self.ks_modulation_source}")

    @torch.no_grad()
    def _apply_ks_statistics(self, ks_statistics, source_name):
        """把逐通道 KS 统计量写入输入侧 SANA 的漂移调制模块（NaN/Inf 视为 0）。"""
        values = np.asarray(ks_statistics, dtype=np.float64).ravel()
        values = np.where(np.isfinite(values), values, 0.0)
        tensor = torch.as_tensor(values, dtype=torch.float32)
        self.model.sana_in.set_ks_statistics(tensor)

        modulation = self.model.sana_in.ks_modulation
        strength = modulation.strength(tensor)
        print(f"[ks-modulation] {source_name}: r mean={float(strength.mean()):.4f}, "
              f"r>0 channels={int((strength > 0).sum())}/{strength.numel()}, "
              f"modulation in [1.00, {1.0 + modulation.alpha * float(strength.max()):.2f}]")
        return strength

    @torch.no_grad()
    def _maybe_report_adaptation_ks(self, samples, tag):
        """对当前这一轮 FPM 适应集做逐通道 KS 对比并落盘（仅在开启时生效）。"""
        if self.adapt_ks_report is None:
            return None
        cfg = self.cfg.TEST.TTA.CANDI.ADAPT_KS
        if self.n_adapt_ks_reports >= cfg.MAX_REPORTS:
            return None

        self.n_adapt_ks_reports += 1
        stem = f"update_{self.n_adapt_ks_reports:03d}_{tag}"
        rows = self.adapt_ks_report.compute(samples, tag=tag)
        self.adapt_ks_report.save(self.adapt_ks_dir, stem, save_figures=cfg.SAVE_FIGURES)
        self.adapt_ks_report.append_history_csv(
            os.path.join(self.adapt_ks_dir, "adapt_ks_all.csv"), stem
        )

        flagged = [row["channel"] for row in rows if row["flagged"]]
        valid = [row for row in rows if row["valid"]]
        max_d = max((row["ks_statistic"] for row in valid), default=float("nan"))
        print(f"[adapt-ks] {stem}: n_ref={rows[0]['reference_sample_count']} "
              f"n_target={rows[0]['target_sample_count']} valid={len(valid)}/{len(rows)} "
              f"max_D={max_d:.4f} flagged={flagged[:10]}"
              + (" ..." if len(flagged) > 10 else ""))

        # 若 KS 漂移调制的统计量来源是"适应集 vs 验证集"，在此刷新（下一 batch 起生效）
        if self.ks_modulation_source == "adaptation_set":
            self._apply_ks_statistics(
                [row["ks_statistic"] for row in rows], "adaptation_set"
            )
        return rows

    @torch.no_grad()
    def _maybe_report_adaptation_drift_type(self, samples, indices, tag):
        """对当前这一轮适应集回放均值轨迹并输出逐通道漂移类型（仅诊断）。"""
        if not self.adapt_drift_trackers:
            return None
        cfg = self.cfg.TEST.TTA.CANDI.ADAPT_DRIFT_TYPE
        if self.n_adapt_drift_reports >= cfg.MAX_REPORTS:
            return None
        tracker = self.adapt_drift_trackers.get(tag)
        if tracker is None:
            return None

        # indices 是"每次挑选的索引列表"的列表，按与 samples 相同的顺序展平
        flat_indices = [int(index) for block in indices for index in block]
        self.n_adapt_drift_reports += 1
        stem = f"update_{self.n_adapt_drift_reports:03d}_{tag}"

        rows = tracker.update(samples, flat_indices, tag=stem)
        tracker.save(self.adapt_drift_dir, stem, save_figures=cfg.SAVE_FIGURES)
        tracker.append_history_csv(
            os.path.join(self.adapt_drift_dir, "adapt_drift_type_all.csv"), stem
        )

        counts = {}
        for row in rows:
            counts[row["drift_type"]] = counts.get(row["drift_type"], 0) + 1
        drifted = [row["channel"] for row in rows
                   if row["drift_type"] in ("Abrupt", "Gradual")]
        print(f"[adapt-drift-type] {stem}: windows_seen={tracker.windows_seen} "
              f"counts={counts} drifted_channels={drifted[:10]}"
              + (" ..." if len(drifted) > 10 else ""))
        return rows

    @torch.no_grad()
    def update_drift_features(self, x):
        """用当前 batch 的测试窗口更新输入侧 SANA 的逐通道漂移特征。

        batch 内的窗口按原始时间顺序喂给漂移检测器，取 batch 中**最新**窗口的特征
        作为该 batch 的门控输入，因此不会使用该 batch 之后的数据。
        门控未启用时直接返回，不产生任何额外开销。
        """
        if self.drift_feature_provider is None:
            return None

        features = self.drift_feature_provider.update_batch(x.detach().cpu().numpy())  # [B, C, 3]
        latest = torch.as_tensor(
            features[-1], dtype=torch.float32,
            device=next(self.model.sana_in.parameters()).device,
        )
        self.model.sana_in.set_drift_features(latest)
        return latest

    @torch.no_grad()
    def get_samples_to_adapt(self, x, scores):
        # 本 batch 对应的全局窗口起点（供漂移类型跟踪器记录"哪些窗口被选中"）
        batch_start = self._window_offset
        self._window_offset = batch_start + len(scores)

        if not self.cfg.TEST.TTA.CANDI.USE_FPM:
            mask_moderate = scores < self.thresholder.threshold
            selected_x_moderate = x[mask_moderate]  # Handle as moderate for implementation convenience
            if len(selected_x_moderate) > 0:
                selected_indices_moderate = mask_moderate.nonzero(as_tuple=True)[0]
                offset = self.iter * len(scores)
                selected_indices_moderate_offset = (selected_indices_moderate + offset).tolist()
                self.indices_to_adapt_moderate.append(
                    (selected_indices_moderate + batch_start).tolist()
                )

                selected_labels_moderate = self.test_labels[selected_indices_moderate_offset]
                self.n_samples_to_adapt_moderate += len(selected_x_moderate)
                self.samples_to_adapt_moderate.append(selected_x_moderate)
                self.total_samples_to_adapt_moderate += len(selected_x_moderate)
                self.total_anomalies_in_moderate += (selected_labels_moderate == 1).sum().item()
            return

        representations = self.model.get_representations(x)  # (B, D)
        latent_dim = representations.shape[1]

        if self.cfg.TEST.TTA.CANDI.USE_HARD:
            mahalanobis_dist_square_hard = torch.sum(
                    (representations.unsqueeze(1) - self.topk_representations.unsqueeze(0))
                    @ self.representations_cov_inv *
                    (representations.unsqueeze(1) - self.topk_representations.unsqueeze(0)),
                    dim=-1
                    )
            chi2_threshold = chi2.ppf(0.05, df=latent_dim)
            mask_hard_sim = mahalanobis_dist_square_hard < chi2_threshold
            mask_hard_sim = mask_hard_sim.any(dim=1)

            # Also consider anomaly score threshold
            mask_hard_score = scores > self.thresholder.threshold

            # Combine both masks
            mask_hard = mask_hard_sim & mask_hard_score

            selected_x_hard = x[mask_hard]
            if len(selected_x_hard) > 0:
                offset = self.iter * len(scores)
                selected_indices_hard = mask_hard.nonzero(as_tuple=True)[0]
                selected_indices_hard_offset = (selected_indices_hard + offset).tolist()
                self.indices_to_adapt_hard.append(
                    (selected_indices_hard + batch_start).tolist()
                )
                selected_labels_hard = self.test_labels[selected_indices_hard_offset]
                self.n_samples_to_adapt_hard += len(selected_x_hard)
                self.samples_to_adapt_hard.append(selected_x_hard)
                self.total_samples_to_adapt_hard += len(selected_x_hard)
                self.total_anomalies_in_hard += (selected_labels_hard == 1).sum().item()
        else:
            selected_x_hard = torch.tensor([]).to(x.device)

        if self.cfg.TEST.TTA.CANDI.USE_MODERATE:
            # Moderate selection based on Q1, Q3 and Mahalanobis distance
            mask_moderate_score = (scores > self.q1) & (scores < self.q3)
            mask_moderate_score = scores < self.thresholder.threshold

            mahalanobis_dist_square_moderate = torch.sum(
                    (representations.unsqueeze(1) - self.moderate_representations.unsqueeze(0))
                    @ self.representations_cov_inv *
                    (representations.unsqueeze(1) - self.moderate_representations.unsqueeze(0)),
                    dim=-1
                    )
            chi2_threshold_moderate = chi2.ppf(0.05, df=latent_dim)
            mask_moderate_sim = mahalanobis_dist_square_moderate < chi2_threshold_moderate
            mask_moderate_sim = mask_moderate_sim.any(dim=1)

            mask_moderate = mask_moderate_score & mask_moderate_sim

            selected_x_moderate = x[mask_moderate]

            if len(selected_x_moderate) > 0:
                selected_indices_moderate = mask_moderate.nonzero(as_tuple=True)[0]
                offset = self.iter * len(scores)
                selected_indices_moderate_offset = (selected_indices_moderate + offset).tolist()
                self.indices_to_adapt_moderate.append(
                    (selected_indices_moderate + batch_start).tolist()
                )

                selected_labels_moderate = self.test_labels[selected_indices_moderate_offset]
                self.n_samples_to_adapt_moderate += len(selected_x_moderate)
                self.samples_to_adapt_moderate.append(selected_x_moderate)
                self.total_samples_to_adapt_moderate += len(selected_x_moderate)
                self.total_anomalies_in_moderate += (selected_labels_moderate == 1).sum().item()
        else:
            selected_x_moderate = torch.tensor([]).to(x.device)

        self.iter += 1

    @torch.enable_grad()
    def adapt(self, x, scores):
        self.get_samples_to_adapt(x, scores)

        # Hard adaptation
        if self.n_samples_to_adapt_hard >= self.cfg.TEST.TTA.CANDI.MIN_SAMPLES:
            self.n_adapt += 1
            self.samples_to_adapt_hard = torch.concat(self.samples_to_adapt_hard, dim=0)
            is_eval = not deepcopy(self.model.training)
            self.model.train()
            
            for _ in range(self.cfg.TEST.TTA.STEPS):
                loss = self.calculate_loss(self.samples_to_adapt_hard)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            if is_eval:
                self.model.eval()
            self._maybe_report_adaptation_ks(self.samples_to_adapt_hard, "hard")
            self._maybe_report_adaptation_drift_type(
                self.samples_to_adapt_hard, self.indices_to_adapt_hard, "hard"
            )
            self.samples_to_adapt_hard = []
            self.indices_to_adapt_hard = []
            self.n_samples_to_adapt_hard = 0

        # Moderate adaptation
        if self.n_samples_to_adapt_moderate >= self.cfg.TEST.TTA.CANDI.MIN_SAMPLES:
            self.n_adapt += 1
            self.samples_to_adapt_moderate = torch.concat(self.samples_to_adapt_moderate, dim=0)
            is_eval = not deepcopy(self.model.training)
            self.model.train()
            
            for _ in range(self.cfg.TEST.TTA.STEPS):
                loss = self.calculate_loss(self.samples_to_adapt_moderate)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            if is_eval:
                self.model.eval()
            self._maybe_report_adaptation_ks(self.samples_to_adapt_moderate, "moderate")
            self._maybe_report_adaptation_drift_type(
                self.samples_to_adapt_moderate, self.indices_to_adapt_moderate, "moderate"
            )
            self.samples_to_adapt_moderate = []
            self.indices_to_adapt_moderate = []
            self.n_samples_to_adapt_moderate = 0
    
    def calculate_loss(self, x):
        """
        This method is a placeholder for the calculate_loss function.
        It should be overridden in subclasses to implement specific loss calculation logic.
        """
        raise NotImplementedError("The calculate_loss method should be implemented in subclasses.")
            

class MLPAdapter(CANDIAdapter):
    def __init__(self, cfg, model, thresholder, **kwargs):
        super().__init__(cfg, model, thresholder, **kwargs)

    @torch.enable_grad()
    def calculate_loss(self, x):
        if hasattr(self.model, "sana_in"):
            x_new = x + self.model.sana_in(x)
            recon = self.model(x_new)
        else:
            recon = self.model(x)
        if hasattr(self.model, "sana_out"):
            recon = recon - self.model.sana_out(recon)
        loss = F.mse_loss(recon, x)
        return loss


class TimesNetAdapter(CANDIAdapter):
    def __init__(self, cfg, model, thresholder, **kwargs):
        super().__init__(cfg, model, thresholder, **kwargs)

    def calculate_loss(self, x):
        if hasattr(self.model, "sana_in"):
            x_new = x + self.model.sana_in(x)
            recon = self.model(x_new)
        else:
            recon = self.model(x)
        if hasattr(self.model, "sana_out"):
            recon = recon - self.model.sana_out(recon)
        loss = F.mse_loss(recon, x)
        return loss
