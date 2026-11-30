"""drift.adaptation_drift_type.AdaptationDriftTypeTracker 的单元测试。

运行方式（项目根目录下）::

    python -m unittest tests.test_adaptation_drift_type -v
"""

import csv
import os
import re
import shutil
import tempfile
import unittest

import numpy as np
import torch

from drift.adaptation_drift_type import AdaptationDriftTypeTracker


def _windows(means, window_len=5):
    """把逐窗口均值序列构造成 [n, L, C] 的窗口（窗口内恒定，均值精确等于给定值）。"""
    means = np.asarray(means, dtype=np.float64)
    return np.repeat(means[:, None, :], window_len, axis=1)


class TestAdaptationDriftTypeTracker(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # ------------------------------------------------------------------ 测试 1
    def test_1_abrupt_on_one_channel(self):
        """通道 0 跳到新水平并保持 → Abrupt；通道 1 不动 → None（互不影响）。"""
        means = np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [5.0, 0.0],
            [5.0, 0.0],
            [5.0, 0.0],
            [5.0, 0.0],
        ])
        tracker = AdaptationDriftTypeTracker([0.0, 0.0], [1.0, 1.0])
        types = [[record["drift_type"] for record in tracker.update(_windows([mean_row]), [index])]
                 for index, mean_row in enumerate(means)]

        # 第 4 个窗口只是候选（不能当场判 Abrupt），第 6 个窗口完成确认
        self.assertEqual(types[3], ["Uncertain", "None"])
        self.assertEqual(types[5], ["Abrupt", "None"])
        self.assertEqual(types[6], ["Abrupt", "None"])
        self.assertEqual(tracker.n_channels, 2)
        self.assertEqual(tracker.windows_seen, 7)

    # ------------------------------------------------------------------ 测试 2
    def test_2_gradual_on_one_channel(self):
        """通道 0 逐窗口 +2（=0.4σ）→ Gradual；通道 1 恒定 → None。"""
        means = np.array([
            [50.0, 50.0],
            [52.0, 50.0],
            [54.0, 50.0],
            [56.0, 50.0],
            [58.0, 50.0],
            [60.0, 50.0],
            [62.0, 50.0],
        ])
        tracker = AdaptationDriftTypeTracker([50.0, 50.0], [5.0, 5.0])
        rows = None
        types = []
        for index, row in enumerate(means):
            rows = tracker.update(_windows([row]), [index])
            types.append(rows[0]["drift_type"])

        self.assertEqual(types[3], "Uncertain")  # 历史不足 K=5
        self.assertEqual(types[5], "Gradual")
        self.assertEqual(types[6], "Gradual")
        self.assertEqual(rows[1]["drift_type"], "None")
        self.assertAlmostEqual(rows[0]["normalized_slope"], 0.4, places=6)

    # ------------------------------------------------------------------ 测试 3
    def test_3_irregular_index_gaps(self):
        """索引可以不连续，但必须递增；记录间隔中位数与最新索引。"""
        means = np.zeros((4, 2))
        windows = _windows(means)
        tracker = AdaptationDriftTypeTracker([0.0, 0.0], [1.0, 1.0])

        tracker.update(windows[:2], [0, 5])
        rows = tracker.update(windows[2:], [100, 101])

        self.assertEqual(tracker.windows_seen, 4)
        self.assertEqual(tracker.indices, [0, 5, 100, 101])
        self.assertEqual(rows[0]["last_window_index"], 101)
        self.assertAlmostEqual(rows[0]["median_index_gap"], 5.0, places=6)  # median(5, 95, 1)

        paths = tracker.save(self.tmp_dir, "update_001_hard")
        with open(paths["summary"]) as f:
            summary = f.read()
        self.assertIn("median index gap", summary)
        self.assertIn("not between consecutive time steps", summary)

    # ------------------------------------------------------------------ 测试 4
    def test_4_index_validation(self):
        """重复索引、乱序（落后于已回放的最大索引）、数量不匹配、通道不匹配都要报错。"""
        tracker = AdaptationDriftTypeTracker([0.0, 0.0], [1.0, 1.0])
        windows = _windows(np.zeros((3, 2)))

        tracker.update(windows[:1], [10])
        with self.assertRaises(ValueError):
            tracker.update(windows[1:2], [10])  # 重复
        with self.assertRaises(ValueError):
            tracker.update(windows[1:2], [5])   # 倒退
        with self.assertRaises(ValueError):
            tracker.update(windows, [11])       # 数量不匹配
        with self.assertRaises(ValueError):
            tracker.update(np.zeros((1, 5, 3)), [12])  # 通道数不匹配

        # 输入的索引无序时，内部按索引升序排序后回放，结果与有序输入一致
        unsorted = AdaptationDriftTypeTracker([0.0, 0.0], [1.0, 1.0])
        rows_unsorted = unsorted.update(_windows(np.zeros((3, 2))), [2, 0, 1])
        ordered = AdaptationDriftTypeTracker([0.0, 0.0], [1.0, 1.0])
        rows_ordered = ordered.update(_windows(np.zeros((3, 2))), [0, 1, 2])
        self.assertEqual(unsorted.indices, [0, 1, 2])
        self.assertEqual([r["drift_type"] for r in rows_unsorted],
                         [r["drift_type"] for r in rows_ordered])

    # ------------------------------------------------------------------ 测试 5
    def test_5_nan_window(self):
        """某个窗口某通道均值非有限：该窗口该通道 invalid，不写入轨迹，状态不被打断。"""
        tracker = AdaptationDriftTypeTracker([0.0, 0.0], [1.0, 1.0])
        tracker.update(_windows([[5.0, 0.0]]), [0])

        bad = np.zeros((1, 5, 2))
        bad[0, :, 0] = np.nan  # 只有通道 0 无效
        rows = tracker.update(bad, [1])
        self.assertFalse(rows[0]["valid"])
        self.assertTrue(rows[1]["valid"])
        # 通道 0 的轨迹只记录了一次（NaN 窗口被跳过），通道 1 不受影响
        self.assertEqual(len(tracker.mean_history[0]), 1)
        self.assertEqual(len(tracker.mean_history[1]), 2)

    # ------------------------------------------------------------------ 测试 6
    def test_6_save_outputs(self):
        """落盘：CSV 六位小数、类型汇总、跨轮次类型矩阵、轨迹图。"""
        means = np.array([[0.0, 0.0]] * 3 + [[5.0, 0.0]] * 3)
        tracker = AdaptationDriftTypeTracker([0.0, 0.0], [1.0, 1.0], max_figures=2)
        tracker.update(_windows(means), list(range(len(means))), tag="update_001_hard")
        paths = tracker.save(self.tmp_dir, "update_001_hard")
        history_path = tracker.append_history_csv(
            os.path.join(self.tmp_dir, "adapt_drift_type_all.csv"), "update_001_hard"
        )

        self.assertTrue(os.path.exists(paths["csv"]))
        self.assertTrue(os.path.exists(paths["summary"]))
        self.assertTrue(os.path.exists(paths["matrix"]))
        self.assertTrue(os.path.exists(paths["figure"]))

        with open(paths["csv"]) as f:
            table = list(csv.DictReader(f))
        self.assertEqual([int(row["channel"]) for row in table], [0, 1])
        self.assertEqual(table[0]["drift_type"], "Abrupt")
        self.assertEqual(table[1]["drift_type"], "None")
        pattern = re.compile(r"^-?\d+\.\d{6}$")
        for row in table:
            self.assertRegex(row["normalized_shift"], pattern)
            self.assertRegex(row["median_index_gap"], pattern)

        with np.load(paths["matrix"], allow_pickle=False) as data:
            self.assertEqual(data["type_code"].shape, (1, 2))
            self.assertEqual([int(code) for code in data["type_code"][0]], [1, 0])
            self.assertEqual([str(label) for label in data["labels"]],
                             ["None", "Abrupt", "Gradual", "Uncertain"])

        with open(history_path) as f:
            history_rows = list(csv.DictReader(f))
        self.assertEqual(len(history_rows), 2)
        self.assertEqual(history_rows[0]["update"], "update_001_hard")

    # ------------------------------------------------------------------ 测试 7
    def test_7_adapter_hook(self):
        """适配器钩子：索引展平、报告数量上限、未开启时不做任何事。"""
        from config import get_cfg_defaults
        from tta.candi.adapter_candi import CANDIAdapter

        cfg = get_cfg_defaults()
        cfg.TEST.TTA.CANDI.ADAPT_DRIFT_TYPE.MAX_REPORTS = 1

        adapter = object.__new__(CANDIAdapter)
        adapter.cfg = cfg
        adapter.adapt_drift_dir = os.path.join(self.tmp_dir, "adapt_drift_type")
        os.makedirs(adapter.adapt_drift_dir, exist_ok=True)
        adapter.n_adapt_drift_reports = 0
        tracker = AdaptationDriftTypeTracker([0.0] * 3, [1.0] * 3, max_figures=1)
        adapter.adapt_drift_trackers = {"hard": tracker}

        samples = torch.from_numpy(_windows(np.zeros((5, 3))).astype(np.float32))
        rows = adapter._maybe_report_adaptation_drift_type(samples, [[0, 2], [5, 7, 9]], "hard")
        self.assertEqual(len(rows), 3)
        self.assertEqual(adapter.n_adapt_drift_reports, 1)
        self.assertEqual(tracker.indices, [0, 2, 5, 7, 9])  # 索引被正确展平
        self.assertTrue(os.path.exists(
            os.path.join(adapter.adapt_drift_dir, "update_001_hard.csv")))

        # 达到上限后不再报告
        self.assertIsNone(adapter._maybe_report_adaptation_drift_type(samples, [[10]], "hard"))
        # 未开启（没有 tracker）时直接返回
        adapter.adapt_drift_trackers = {}
        self.assertIsNone(adapter._maybe_report_adaptation_drift_type(samples, [[11]], "hard"))

    # ------------------------------------------------------------------ 测试 8
    def test_8_from_reference_data(self):
        """参考统计量直接从训练数据估计，且与正态分布假设一致。"""
        rng = np.random.default_rng(2024)
        reference = rng.normal(size=(800, 3)) * np.array([1.0, 2.0, 0.5])
        tracker = AdaptationDriftTypeTracker.from_reference_data(reference)
        np.testing.assert_allclose(tracker.detector.reference_std, [1.0, 2.0, 0.5], rtol=0.12)

        rows = tracker.update(_windows(np.zeros((3, 3))), [0, 1, 2])
        self.assertEqual([row["drift_type"] for row in rows], ["None"] * 3)
        self.assertEqual(tracker.type_history.shape, (1, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
