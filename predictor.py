import os
from copy import deepcopy

import numpy as np
import torch
import wandb
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

from threshold import Thresholder
from datasets.loader import get_train_dataloader, get_val_dataloader, get_test_dataloader
from drift.ks import ChannelKSDetector
from drift.drift_type import ChannelDriftTypeDetector, RESULT_KEYS as DRIFT_TYPE_RESULT_KEYS
from trainer import prepare_inputs
from utils.misc import mkdir
from tta.adapter import construct_adapter


class Predictor:
    def __init__(self, cfg, model, tta=False):
        self.cfg = cfg.clone()

        self.model = deepcopy(model)
        self.tta = tta

        self.cfg.DATA.TRAIN_STEP = 1
        self.cfg.TRAIN.SHUFFLE = False
        self.cfg.TRAIN.DROP_LAST = False
        
        self.train_loader = get_train_dataloader(self.cfg)
        self.val_loader = get_val_dataloader(self.cfg)
        self.test_loader = get_test_dataloader(self.cfg)

    @torch.no_grad()
    def predict(self):
        self.model.eval()
        log_dict = {}
        
        self.train_scores = self._get_train_scores()
        if self.tta and self.cfg.TEST.TTA.METHOD == 'CANDI':
            #如果走tta，就返回验证集、及验证集异常分数
            self.val_scores, self.val_inputs = self._get_val_scores(return_inputs=True)
        else:
            #如果没有走tta，就返回验证集异常分数
            self.val_scores = self._get_val_scores()

        #! results without TTA
        self.test_scores = self._get_test_scores()
        self.test_labels = self._get_test_labels()

        assert len(self.test_scores) == len(self.test_labels)

        #! optional per-channel KS drift diagnostic (compute-only, does not affect TTA)
        # 只计算并保存统计量，不参与阈值选择、异常评分与 FPM/SANA 的参数更新
        if self.cfg.TEST.KS.ENABLE:
            self.run_channel_ks()
        #! optional per-channel mean drift type identification (record-only)
        if self.cfg.TEST.DRIFT_TYPE.ENABLE:
            self.run_drift_type_detection()

        self.thresholder = Thresholder(self.cfg, self.test_scores, self.test_labels, self.train_scores, self.val_scores)

        pred = self.test_scores > self.thresholder.threshold

        results = self.get_results(self.test_scores, self.test_labels, pred)  # {AUROC: , AUPRC: , Precision: , Recall: , F1: }

        #如果是tta，就执行测试时适应
        if self.tta:
            #阈值选择标准及阈值的选择
            self.cfg.TEST.THRESHOLD.TYPE = 'ratio'
            self.thresholder = Thresholder(self.cfg, None, None, self.train_scores, self.val_scores)
            
            #适配器的实例化
            #逐通道门控 / KS 漂移调制需要把训练阶段的参考数据（以及 KS 统计量）传给适配器
            adapter_kwargs = {}
            ks_modulation_cfg = self.cfg.TEST.TTA.CANDI.KS_MODULATION
            adapt_ks_cfg = self.cfg.TEST.TTA.CANDI.ADAPT_KS
            if (self.cfg.TEST.TTA.METHOD == 'CANDI'
                    and (self.cfg.TEST.TTA.CANDI.CHANNEL_GATE.ENABLED
                         or ks_modulation_cfg.ENABLED
                         or adapt_ks_cfg.ENABLED)):
                if (self.cfg.TEST.TTA.CANDI.CHANNEL_GATE.ENABLED
                        or (adapt_ks_cfg.ENABLED and str(adapt_ks_cfg.REFERENCE) == "train")):
                    adapter_kwargs["drift_reference"] = self._get_reference_samples()
                if (self.cfg.TEST.TTA.CANDI.CHANNEL_GATE.USE_KS
                        or (ks_modulation_cfg.ENABLED
                            and str(ks_modulation_cfg.SOURCE) == "test_global")):
                    adapter_kwargs["drift_ks_statistics"] = self._get_ks_statistics()

            self.adapter = construct_adapter(
                self.cfg, 
                self.model, 
                self.thresholder, 
                test_labels=self.test_labels,  # for CANDIAdapter
                val_scores=self.val_scores,  # for CANDIAdapter
                val_inputs=self.val_inputs if self.cfg.TEST.TTA.METHOD == 'CANDI' else None,  # for CANDIAdapter
                **adapter_kwargs
                )

            self.test_scores_w_tta = []
            pred_w_tta = []
            # 只有 CANDI 适配器提供 update_drift_features（内部在门控未启用时直接返回）
            update_drift_features = getattr(self.adapter, "update_drift_features", None)
            for inputs in tqdm(self.test_loader, desc='test scores'):
                # 将当前 batch 的(窗口数据, 标签)搬到 GPU;此处 labels 未被使用,
                # 评估统一使用 _get_test_labels() 遍历得到的 self.test_labels
                inputs, labels = prepare_inputs(inputs)
                # 逐通道门控:用当前 batch 的最新窗口更新漂移特征(未启用门控时立即返回)
                if update_drift_features is not None:
                    update_drift_features(inputs)
                # 用"当前" SANA 参数计算异常分数:本 batch 尚未调用 adapt(),
                # 因此分数反映的是上一轮更新后的模型状态(首个 batch 为初始 gating)
                scores = self.model.get_anomaly_scores(inputs)
                # 累积 w_tta 分数,循环结束后 concat 成 (N_test,) 供指标计算与落盘
                self.test_scores_w_tta.append(scores)
                # 用验证集分位数确定且全程固定的阈值做判定;得到的是 bool 张量,
                # 后续与 self.test_labels 对齐统计 Precision/Recall/F1
                pred_w_tta.append(scores > self.adapter.thresholder.threshold)
                
                # 在线适应:挑样本并更新 SANA 参数(效果作用于后续 batch)
                self.adapter.adapt(inputs, scores)
                
            self.test_scores_w_tta = torch.concat(self.test_scores_w_tta, dim=0).cpu().numpy()
            pred_w_tta = torch.concat(pred_w_tta, dim=0).cpu().numpy()

            results_w_tta = self.get_results(self.test_scores_w_tta, self.test_labels, pred_w_tta)  # {AUROC: , AUPRC: , Precision: , Recall: , F1: }
            results_w_tta = {f"{k}_w_tta": v for k, v in results_w_tta.items()}
            results = {f"{k}_wo_tta": v for k, v in results.items()}
            results.update(results_w_tta)

        self.save_results(results)
        self.save_to_npy(**{
            "train_scores": self.train_scores, 
            "val_scores": self.val_scores,
            "test_scores": self.test_scores, 
            "test_labels": self.test_labels, 
            "threshold": self.thresholder.threshold
        })
        if self.tta:
            self.save_to_npy(test_scores_w_tta=self.test_scores_w_tta)

        # log to W&B
        log_dict.update({f"Test/{metric}": value for metric, value in results.items()})
        if self.cfg.WANDB.ENABLE:
            wandb.log(log_dict)

    @torch.no_grad()
    def _get_scores_all(self, dataloader, desc, return_inputs=False) -> np.ndarray:
        scores_all = []
        inputs_all = []
        self.model.eval()
        # for inputs in tqdm(dataloader, desc=desc):
        for inputs in dataloader:
            inputs, _ = prepare_inputs(inputs)
            scores = self.model.get_anomaly_scores(inputs)
            scores_all.append(scores)
            if return_inputs:
                inputs_all.append(inputs)
        scores_all = torch.flatten(torch.concat(scores_all, dim=0))
        scores_np = scores_all.cpu().numpy()
        if return_inputs:
            inputs_all = torch.cat(inputs_all, dim=0)
            return scores_np, inputs_all
        else:
            return scores_np

    def _get_train_scores(self, **kwargs):
        return self._get_scores_all(self.train_loader, 'train scores', **kwargs)
    
    def _get_val_scores(self, **kwargs):
        return self._get_scores_all(self.val_loader, 'val scores', **kwargs)

    def _get_test_scores(self, **kwargs):
        return self._get_scores_all(self.test_loader, 'test scores', **kwargs)

    @torch.no_grad()
    def _get_test_labels(self) -> np.ndarray:
        labels_all = []
        for idx, inputs in enumerate(self.test_loader):
            _, labels = prepare_inputs(inputs)
            labels_all.append(labels)
        labels_all = torch.flatten(torch.concat(labels_all, dim=0))

        return labels_all.cpu().numpy()

    @staticmethod
    def _collect_channel_samples(dataloader) -> np.ndarray:
        """把一个 split 的所有窗口按通道池化成 [num_windows * win_size, C] 的数组。

        DataLoader 的每个 batch 形状为 [B, L, C]（见 datasets/build.py 中
        TSDataset.__getitem__ 返回的 [L, C] 经 collate 之后的结果），这里只在
        batch 维与时间维上展平，通道维保持独立，不会混用不同通道的数据。
        """
        pooled = []
        for inputs in dataloader:
            data = inputs[0] if isinstance(inputs, (tuple, list)) else inputs
            data = data.detach().cpu().numpy()  # [B, L, C]
            pooled.append(data.reshape(-1, data.shape[-1]))
        if not pooled:
            raise RuntimeError("dataloader 为空，无法收集 KS 检测所需的数据")
        return np.concatenate(pooled, axis=0)

    def _get_reference_samples(self) -> np.ndarray:
        """训练阶段参考数据（按通道池化），只收集一次，供 KS / 漂移类型模块复用。"""
        if getattr(self, "_reference_samples", None) is None:
            self._reference_samples = self._collect_channel_samples(self.train_loader)
        return self._reference_samples

    def run_channel_ks(self):
        """计算训练数据与测试数据之间的逐通道 KS 统计量并落盘（仅诊断用途）。

        参考数据来自 train split 的所有窗口（预测器中 TRAIN_STEP=1、
        SHUFFLE=False、DROP_LAST=False），即训练阶段用于拟合标准化参数的正常数据；
        参考分布只在测试前计算一次，对整段测试集复用。
        """
        detector = ChannelKSDetector(min_samples=self.cfg.TEST.KS.MIN_SAMPLES)

        detector.set_reference(self._get_reference_samples())

        test = self._collect_channel_samples(self.test_loader)
        ks_results = detector.compute(test_data=test)

        np.savez(
            os.path.join(self.cfg.RESULT_DIR, "ks_results.npz"),
            **{key: np.asarray(value) for key, value in ks_results.items()},
        )
        self._write_ks_report(ks_results)

        # 缓存结果，供逐通道门控（CHANNEL_GATE.USE_KS）复用，避免重复计算
        self.ks_results = ks_results

        return ks_results

    def _get_ks_statistics(self) -> np.ndarray:
        """返回逐通道 KS 统计量（复用 ``run_channel_ks`` 的结果，必要时补算一次）。

        注意：该统计量是在"整段测试集 vs 训练参考"上计算的，不是逐窗口因果量，
        仅作为静态通道特征使用。
        """
        if getattr(self, "ks_results", None) is None:
            detector = ChannelKSDetector(min_samples=self.cfg.TEST.KS.MIN_SAMPLES)
            detector.set_reference(self._get_reference_samples())
            self.ks_results = detector.compute(
                test_data=self._collect_channel_samples(self.test_loader)
            )
        return np.asarray(self.ks_results["ks_statistic"], dtype=np.float64)

    def _write_ks_report(self, ks_results):
        header = "channel\treference_samples\ttest_samples\tks_statistic\tp_value\tvalid"
        lines = [header]
        for j, (stat, p_value, valid, n_ref, n_test) in enumerate(zip(
                ks_results["ks_statistic"],
                ks_results["p_value"],
                ks_results["valid"],
                ks_results["reference_sample_count"],
                ks_results["test_sample_count"])):
            lines.append(f"{j}\t{n_ref}\t{n_test}\t{stat:.6f}\t{p_value:.6g}\t{valid}")

        with open(os.path.join(self.cfg.RESULT_DIR, "ks_results.txt"), "w") as f:
            f.write("\n".join(lines))

        stats = np.asarray(ks_results["ks_statistic"], dtype=float)
        n_valid = int(np.sum(ks_results["valid"]))
        if n_valid > 0:
            worst = int(np.nanargmax(stats))
            print(f"[channel-KS] valid channels: {n_valid}/{len(stats)}, "
                  f"mean KS = {np.nanmean(stats):.4f}, "
                  f"max KS = {stats[worst]:.4f} (channel {worst})")
        else:
            print(f"[channel-KS] no valid channel "
                  f"(TEST.KS.MIN_SAMPLES = {self.cfg.TEST.KS.MIN_SAMPLES})")

    def run_drift_type_detection(self):
        """按测试窗口到达顺序，逐窗口、逐通道识别均值漂移类型并落盘（仅记录用途）。

        参考均值 / 标准差来自与 KS 模块相同的训练参考数据；每个窗口只使用当前与
        历史窗口的通道均值，不使用未来窗口，也不使用测试标签。
        """
        detector = ChannelDriftTypeDetector.from_reference_data(
            self._get_reference_samples(), config=self.cfg.TEST.DRIFT_TYPE
        )

        collected = {key: [] for key in DRIFT_TYPE_RESULT_KEYS}
        for inputs in self.test_loader:
            data = inputs[0] if isinstance(inputs, (tuple, list)) else inputs
            # [B, L, C]：内部按 batch 内的原始时间顺序逐窗口处理，不会合并成一个窗口
            results = detector.update_batch(data.detach().cpu().numpy())
            for key in collected:
                collected[key].append([
                    ["" if value is None else value for value in result[key]]
                    for result in results
                ])

        if not collected["drift_type"]:
            raise RuntimeError("test_loader 为空，无法进行漂移类型识别")

        arrays = {key: np.concatenate(value, axis=0) for key, value in collected.items()}
        arrays["valid"] = arrays["valid"].astype(bool)
        np.savez(os.path.join(self.cfg.RESULT_DIR, "drift_type_results.npz"), **arrays)
        self._write_drift_type_report(arrays)

        return arrays

    def _write_drift_type_report(self, arrays):
        drift_type = arrays["drift_type"]
        labels = ("None", "Abrupt", "Gradual", "Uncertain")

        header = "channel\tfinal_type\t" + "\t".join(f"{label}_windows" for label in labels) \
            + "\tinvalid_windows"
        lines = [header]
        for j in range(drift_type.shape[1]):
            column = drift_type[:, j]
            counts = [int(np.sum(column == label)) for label in labels]
            invalid = int(np.sum(~arrays["valid"][:, j]))
            lines.append(f"{j}\t{column[-1]}\t" + "\t".join(str(c) for c in counts) + f"\t{invalid}")

        with open(os.path.join(self.cfg.RESULT_DIR, "drift_type_summary.txt"), "w") as f:
            f.write("\n".join(lines))

        final = drift_type[-1]
        n_windows, n_channels = drift_type.shape
        summary = ", ".join(f"{label}={int(np.sum(final == label))}" for label in labels)
        print(f"[drift-type] windows={n_windows}, channels={n_channels}, final types: {summary}")
        drifted = [j for j in range(n_channels) if final[j] in ("Abrupt", "Gradual")]
        if drifted:
            print(f"[drift-type] channels with confirmed drift: {drifted[:20]}"
                  + (" ..." if len(drifted) > 20 else ""))

    @staticmethod
    def get_results(scores, labels, pred):
        results = {}
        
        #! AUROC
        auroc = float(roc_auc_score(labels, scores))
        results.update({"AUROC": auroc})
        
        #! AUPRC
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        auprc = float(auc(recall, precision))
        results.update({"AUPRC": auprc})
        
        #! Precision, Recall, F1
        tp = np.sum((pred == 1) & (labels == 1))
        fp = np.sum((pred == 1) & (labels == 0))
        fn = np.sum((pred == 0) & (labels == 1))
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-12)
        results.update({"Precision": precision, "Recall": recall, "F1": f1})
        
        return results

    def save_results(self, results, score_type=None):
        results_string = ", ".join([f"{metric}: {value:.04f}" for metric, value in results.items()])
        print(results_string)

        file_name = 'test' if score_type is None else f'test_{score_type}'
        with open(os.path.join(mkdir(self.cfg.RESULT_DIR) / f"{file_name}.txt"), "w") as f:
            f.write(results_string)

    def save_to_npy(self, **kwargs):
        for key, value in kwargs.items():
            np.save(os.path.join(self.cfg.RESULT_DIR, f"{key}.npy"), value)
