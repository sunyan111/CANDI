"""drift.adaptation_ks.AdaptationKSReport 的单元测试。

运行方式（项目根目录下）::

    python -m unittest tests.test_adaptation_ks -v

所有随机数使用固定种子，可复现；图片写到临时目录。
"""

import csv
import os
import re
import shutil
import tempfile
import unittest

import numpy as np
import torch
from scipy.stats import ks_2samp

from drift.adaptation_ks import AdaptationKSReport


class TestAdaptationKSReport(unittest.TestCase):
    def setUp(self):
        self.seed = 2024
        self.rng = np.random.default_rng(self.seed)
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # ------------------------------------------------------------------ 测试 1
    def test_1_identical_distributions(self):
        """验证集与适应集同分布：全部通道有效、无标记通道、D 较小。"""
        ref = self.rng.normal(size=(2000, 3))
        tgt = self.rng.normal(size=(500, 3))

        report = AdaptationKSReport(d_threshold=0.1).set_reference(ref)
        rows = report.compute(tgt, tag="hard")

        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["valid"] for row in rows))
        self.assertTrue(all(not row["flagged"] for row in rows))
        self.assertTrue(all(row["reason"] in ("ok", "small_effect") for row in rows))
        self.assertLess(max(row["ks_statistic"] for row in rows), 0.1)
        self.assertEqual(report.validate(rows), [])

    # ------------------------------------------------------------------ 测试 2
    def test_2_single_channel_shift(self):
        """只有通道 1 发生均值漂移：只有该通道被标记。"""
        ref = self.rng.normal(size=(2000, 3))
        tgt = self.rng.normal(size=(500, 3))
        tgt[:, 1] += 5.0

        report = AdaptationKSReport(d_threshold=0.1, p_threshold=0.05).set_reference(ref)
        rows = report.compute(tgt, tag="moderate")

        self.assertTrue(rows[1]["flagged"])
        self.assertEqual(rows[1]["reason"], "flagged")
        self.assertGreater(rows[1]["ks_statistic"], 0.9)
        self.assertFalse(rows[0]["flagged"])
        self.assertFalse(rows[2]["flagged"])
        self.assertEqual([row["channel"] for row in rows if row["flagged"]], [1])
        # 描述性统计能反映均值变化（目标均值 ≈ 参考均值 + 5）
        shift = rows[1]["target_mean"] - rows[1]["reference_mean"]
        self.assertAlmostEqual(shift, 5.0, delta=0.6)

    # ------------------------------------------------------------------ 测试 3
    def test_3_channel_independence(self):
        """逐通道独立计算：D_j 等于该通道直接调用 ks_2samp 的结果，且不等于跨通道合并结果。"""
        ref = self.rng.normal(size=(1500, 3))
        tgt = self.rng.normal(size=(400, 3))
        tgt[:, 0] += 2.0
        tgt[:, 1] -= 1.0
        tgt[:, 2] += 0.5

        report = AdaptationKSReport(min_samples=30).set_reference(ref)
        rows = report.compute(tgt)

        for j in range(3):
            expected = ks_2samp(ref[:, j], tgt[:, j], alternative="two-sided",
                                method="asymp").statistic
            self.assertAlmostEqual(rows[j]["ks_statistic"], float(expected), places=10)

        # 若把 3 个通道混在一起算，会得到另一个（错误的）统计量
        merged = ks_2samp(ref.reshape(-1), tgt.reshape(-1), method="asymp").statistic
        self.assertNotAlmostEqual(rows[0]["ks_statistic"], float(merged), places=6)

        # 通道之间的结果互不相同（说明没有互相污染）
        stats = [row["ks_statistic"] for row in rows]
        self.assertEqual(len(set(np.round(stats, 12))), 3)

    # ------------------------------------------------------------------ 测试 4
    def test_4_metadata_and_counts(self):
        """样本量 / 均值 / 标准差 / 中位数等元数据与 numpy 结果一致。"""
        ref = self.rng.normal(size=(20, 10, 4))  # [B, L, C]
        tgt = self.rng.normal(size=(6, 10, 4))
        tgt[:, :, 2] += 3.0

        report = AdaptationKSReport(min_samples=30).set_reference(ref)
        rows = report.compute(tgt)

        for j in range(4):
            ref_j = ref[:, :, j].reshape(-1)
            tgt_j = tgt[:, :, j].reshape(-1)
            self.assertEqual(rows[j]["reference_sample_count"], ref_j.size)
            self.assertEqual(rows[j]["target_sample_count"], tgt_j.size)
            self.assertAlmostEqual(rows[j]["reference_mean"], float(np.mean(ref_j)), places=10)
            self.assertAlmostEqual(rows[j]["reference_std"], float(np.std(ref_j)), places=10)
            self.assertAlmostEqual(rows[j]["target_median"], float(np.median(tgt_j)), places=10)
            self.assertAlmostEqual(rows[j]["target_min"], float(np.min(tgt_j)), places=10)
            self.assertAlmostEqual(rows[j]["target_max"], float(np.max(tgt_j)), places=10)

    # ------------------------------------------------------------------ 测试 5
    def test_5_csv_precision_and_files(self):
        """落盘：CSV 六位小数、flags 说明、概览图与通道图、历史长表。"""
        ref = self.rng.normal(size=(1000, 4))
        tgt = self.rng.normal(size=(300, 4))
        tgt[:, 2] += 4.0

        report = AdaptationKSReport(d_threshold=0.1, max_figures=2).set_reference(ref)
        rows = report.compute(tgt, tag="hard")
        paths = report.save(self.tmp_dir, "update_001_hard")
        history_path = report.append_history_csv(
            os.path.join(self.tmp_dir, "adapt_ks_all.csv"), "update_001_hard"
        )

        self.assertTrue(os.path.exists(paths["csv"]))
        self.assertTrue(os.path.exists(paths["flags"]))

        with open(paths["csv"]) as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), 4)
        self.assertEqual([int(row["channel"]) for row in table], [0, 1, 2, 3])
        # 六位小数格式
        pattern = re.compile(r"^-?\d+\.\d{6}$")
        for row in table:
            self.assertRegex(row["ks_statistic"], pattern)
            self.assertRegex(row["p_value"], pattern)
            self.assertIn(row["valid"], ("0", "1"))
            self.assertIn(row["flagged"], ("0", "1"))
        self.assertEqual(sum(int(row["flagged"]) for row in table), 1)
        self.assertEqual(int(table[2]["flagged"]), 1)

        with open(paths["flags"]) as f:
            flag_text = f.read()
        self.assertIn("flagged channels", flag_text)
        self.assertIn("channel 02", flag_text)

        figures = [path for path in paths if path.startswith("figure")]
        self.assertEqual(len(figures), 3)  # 1 张概览 + max_figures(2) 张细节图
        for path in figures:
            self.assertTrue(os.path.exists(paths[path]))

        with open(history_path) as f:
            history_rows = list(csv.DictReader(f))
        self.assertEqual(len(history_rows), 4)
        self.assertEqual(history_rows[0]["update"], "update_001_hard")

    # ------------------------------------------------------------------ 测试 6
    def test_6_invalid_inputs(self):
        """空输入、通道数不匹配、未设置参考集、非数组输入、无效配置。"""
        report = AdaptationKSReport().set_reference(self.rng.normal(size=(100, 3)))

        with self.assertRaises(ValueError):
            report.compute(np.empty((0, 3)))
        with self.assertRaises(ValueError):
            report.compute(self.rng.normal(size=(100, 4)))  # 通道数不匹配
        with self.assertRaises(TypeError):
            report.compute([[1.0, 2.0, 3.0]])
        with self.assertRaises(RuntimeError):
            AdaptationKSReport().compute(np.zeros((10, 3)))
        with self.assertRaises(ValueError):
            AdaptationKSReport().set_reference(np.empty((0, 3)))

        for kwargs in ({"d_threshold": 1.5}, {"p_threshold": 0.0},
                       {"min_samples": 1}, {"max_figures": -1}):
            with self.assertRaises(ValueError):
                AdaptationKSReport(**kwargs)

    # ------------------------------------------------------------------ 测试 7
    def test_7_nan_and_insufficient_samples(self):
        """NaN/Inf 被剔除并计入样本量；样本不足的通道标记为 invalid；恒定参考给出告警。"""
        ref = self.rng.normal(size=(500, 3))
        ref[:50, 0] = np.nan
        ref[:, 2] = 1.0  # 恒定通道
        tgt = self.rng.normal(size=(200, 3))
        tgt[10:20, 0] = np.inf

        report = AdaptationKSReport(min_samples=30).set_reference(ref)
        rows = report.compute(tgt)

        self.assertEqual(rows[0]["reference_sample_count"], 450)
        self.assertEqual(rows[0]["target_sample_count"], 190)
        warnings = report.validate(rows)
        self.assertTrue(any("方差为 0" in text for text in warnings))

        # 样本不足（min_samples 高于可用样本）
        strict = AdaptationKSReport(min_samples=400).set_reference(ref)
        strict_rows = strict.compute(tgt)
        self.assertFalse(strict_rows[0]["valid"])
        self.assertEqual(strict_rows[0]["reason"], "insufficient_samples")
        self.assertTrue(np.isnan(strict_rows[0]["ks_statistic"]))
        self.assertTrue(np.isnan(strict_rows[0]["p_value"]))

    # ------------------------------------------------------------------ 测试 8
    def test_8_adapter_hook(self):
        """适配器钩子：最大报告数限制、未开启时不做任何事。"""
        from tta.candi.adapter_candi import CANDIAdapter

        adapter = object.__new__(CANDIAdapter)
        adapter.cfg = _tiny_cfg(max_reports=2)
        adapter.adapt_ks_dir = os.path.join(self.tmp_dir, "adapt_ks")
        os.makedirs(adapter.adapt_ks_dir, exist_ok=True)
        adapter.n_adapt_ks_reports = 0
        adapter.ks_modulation_source = None  # 未开启 KS 漂移调制
        adapter.adapt_ks_report = AdaptationKSReport(d_threshold=0.1, max_figures=1)
        adapter.adapt_ks_report.set_reference(self.rng.normal(size=(300, 5)))
        adapter.model = None  # 报告逻辑不需要模型

        samples = torch.from_numpy(self.rng.normal(size=(8, 10, 5)).astype(np.float32))
        rows = adapter._maybe_report_adaptation_ks(samples, "hard")
        self.assertEqual(len(rows), 5)
        self.assertTrue(os.path.exists(os.path.join(adapter.adapt_ks_dir, "update_001_hard.csv")))

        # 第二次仍可报告，第三次被上限拦住
        adapter._maybe_report_adaptation_ks(samples, "moderate")
        self.assertIsNone(adapter._maybe_report_adaptation_ks(samples, "hard"))
        self.assertEqual(adapter.n_adapt_ks_reports, 2)

        # 未开启（report 为 None）时直接返回
        adapter.adapt_ks_report = None
        self.assertIsNone(adapter._maybe_report_adaptation_ks(samples, "hard"))


def _tiny_cfg(max_reports):
    from config import get_cfg_defaults

    cfg = get_cfg_defaults()
    cfg.TEST.TTA.CANDI.ADAPT_KS.MAX_REPORTS = max_reports
    cfg.TEST.TTA.CANDI.ADAPT_KS.SAVE_FIGURES = True
    return cfg


if __name__ == "__main__":
    unittest.main(verbosity=2)
