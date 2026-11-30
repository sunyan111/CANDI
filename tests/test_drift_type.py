"""drift.drift_type.ChannelDriftTypeDetector 的单元测试。

运行方式（项目根目录下）::

    python -m unittest tests.test_drift_type -v

所有随机数使用固定种子，结果可复现。

说明：测试 2~6 直接给出“窗口均值序列”，参考均值设为 50；
参考标准差 sigma_ref 的取值决定了“同样大小的均值变化相当于多少个 sigma”，
因此不同测试中 slope / jump 的判定会随 sigma_ref 变化（见各用例注释）。
"""

import unittest

import numpy as np
import torch

from drift.drift_type import (
    DEFAULT_CONFIG,
    DRIFT_ABRUPT,
    DRIFT_GRADUAL,
    DRIFT_NONE,
    DRIFT_UNCERTAIN,
    ChannelDriftTypeDetector,
)


def _detector(ref_mean, ref_std, **overrides):
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(overrides)
    return ChannelDriftTypeDetector(ref_mean, ref_std, config=cfg)


class TestChannelDriftTypeDetector(unittest.TestCase):
    def setUp(self):
        self.seed = 2024

    # ------------------------------------------------------------------ 测试 1
    def test_1_no_drift(self):
        """均值始终在 50 附近随机波动：绝大多数窗口应识别为 None。"""
        rng = np.random.default_rng(self.seed)
        means = rng.normal(loc=50.0, scale=0.3, size=200)  # 波动 0.3 sigma

        det = _detector([50.0], [1.0])
        types = [det.update(np.array([m]))["drift_type"][0] for m in means]

        none_ratio = sum(t == DRIFT_NONE for t in types) / len(types)
        self.assertGreater(none_ratio, 0.9)
        self.assertNotIn(DRIFT_ABRUPT, types)
        self.assertNotIn(DRIFT_GRADUAL, types)
        self.assertEqual(det.drift_types, [DRIFT_NONE])

    # ------------------------------------------------------------------ 测试 2
    def test_2_abrupt_drift(self):
        """[50,50,50,60,60,60,60]：第 4 个窗口只形成候选，后续确认后才判为 Abrupt。"""
        means = [50.0, 50.0, 50.0, 60.0, 60.0, 60.0, 60.0]
        det = _detector([50.0], [1.0])

        results = [det.update(np.array([m])) for m in means]
        types = [r["drift_type"][0] for r in results]

        # 第 4 个窗口（索引 3）触发突变候选，但不能立刻确认
        self.assertEqual(results[3]["candidate_status"][0], DRIFT_ABRUPT)
        self.assertEqual(types[3], DRIFT_UNCERTAIN)
        self.assertNotEqual(types[3], DRIFT_ABRUPT)
        # 第 5 个窗口仍在确认中
        self.assertEqual(types[4], DRIFT_UNCERTAIN)
        # 第 6 个窗口（索引 5）完成持续性确认
        self.assertEqual(types[5], DRIFT_ABRUPT)
        self.assertEqual(types[6], DRIFT_ABRUPT)
        # 归一化指标：偏移 10 sigma，跳变 10 sigma
        self.assertAlmostEqual(results[3]["normalized_shift"][0], 10.0)
        self.assertAlmostEqual(results[3]["adjacent_change"][0], 10.0)

    # ------------------------------------------------------------------ 测试 3
    def test_3_gradual_drift(self):
        """[50,52,54,56,58,60,62]：每窗口 +2（= 0.4 sigma），趋势持续后判为 Gradual。"""
        means = [50.0, 52.0, 54.0, 56.0, 58.0, 60.0, 62.0]
        det = _detector([50.0], [5.0])

        results = [det.update(np.array([m])) for m in means]
        types = [r["drift_type"][0] for r in results]

        # 历史窗口不足 K=5 时不做渐进判定（第 4 个窗口只有 4 个历史均值）
        self.assertEqual(types[3], DRIFT_UNCERTAIN)
        # 第 5、6 个窗口形成候选并在持续满足后确认
        self.assertEqual(results[4]["candidate_status"][0], DRIFT_GRADUAL)
        self.assertEqual(types[4], DRIFT_UNCERTAIN)
        self.assertEqual(types[5], DRIFT_GRADUAL)
        self.assertEqual(types[6], DRIFT_GRADUAL)
        self.assertNotIn(DRIFT_ABRUPT, types)
        # 斜率 ≈ 2 / 5 = 0.4 sigma / 窗口
        self.assertAlmostEqual(results[4]["normalized_slope"][0], 0.4, places=6)

    # ------------------------------------------------------------------ 测试 4
    def test_4_single_outlier_window(self):
        """[50,50,50,60,50,50,50]：孤立异常窗口不能被确认成持续突变。"""
        means = [50.0, 50.0, 50.0, 60.0, 50.0, 50.0, 50.0]
        det = _detector([50.0], [1.0])

        results = [det.update(np.array([m])) for m in means]
        types = [r["drift_type"][0] for r in results]

        self.assertEqual(types[3], DRIFT_UNCERTAIN)  # 候选待确认
        self.assertEqual(types[4], DRIFT_NONE)       # 均值回到参考水平，候选被取消
        self.assertNotIn(DRIFT_ABRUPT, types)
        self.assertEqual(det.drift_types, [DRIFT_NONE])

    # ------------------------------------------------------------------ 测试 5
    def test_5_multiple_channels_are_independent(self):
        """三个通道分别表现为 None / Abrupt / Gradual，互不影响。"""
        window_means = np.array([
            [50.0, 50.0, 50.0],
            [50.0, 50.0, 52.0],
            [50.0, 60.0, 54.0],
            [50.0, 60.0, 56.0],
            [50.0, 60.0, 58.0],
            [50.0, 60.0, 60.0],
            [50.0, 60.0, 62.0],
        ])
        det = _detector([50.0, 50.0, 50.0], [1.0, 1.0, 5.0])
        for mean in window_means:
            det.update(mean)

        self.assertEqual(det.drift_types, [DRIFT_NONE, DRIFT_ABRUPT, DRIFT_GRADUAL])

        # 单独跑每个通道，结果应与联合运行完全一致（通道之间无耦合）
        for j, (ref_std, expected) in enumerate([(1.0, DRIFT_NONE), (1.0, DRIFT_ABRUPT), (5.0, DRIFT_GRADUAL)]):
            single = _detector([50.0], [ref_std])
            for mean in window_means:
                single.update(np.array([mean[j]]))
            self.assertEqual(single.drift_types, [expected])

    # ------------------------------------------------------------------ 测试 6
    def test_6_drift_then_recover(self):
        """[50,50,60,60,60,50,50,50]：先确认漂移，均值回到参考范围后解除。"""
        means = [50.0, 50.0, 60.0, 60.0, 60.0, 50.0, 50.0, 50.0]
        det = _detector([50.0], [1.0])

        types = [det.update(np.array([m]))["drift_type"][0] for m in means]

        self.assertEqual(types[2], DRIFT_UNCERTAIN)  # 候选
        self.assertEqual(types[4], DRIFT_ABRUPT)     # 确认
        self.assertEqual(types[5], DRIFT_ABRUPT)     # 迟滞：刚回到参考范围还不解除
        self.assertEqual(types[6], DRIFT_NONE)       # 连续 RELEASE_WINDOW=2 个窗口后解除
        self.assertEqual(types[7], DRIFT_NONE)
        self.assertEqual(det.drift_types, [DRIFT_NONE])

    # ------------------------------------------------------------------ 测试 7
    def test_7_invalid_inputs(self):
        """NaN / Inf / 空输入 / 维度错误 / 参考标准差为零等异常情况。"""
        det = _detector([50.0, 50.0], [1.0, 0.0])

        # NaN / Inf：该窗口该通道无效，不写入历史、不改变状态
        r_nan = det.update(np.array([np.nan, 60.0]))
        self.assertEqual(r_nan["valid"], [False, False])  # 通道 1 的 sigma_ref 为 0，也不参与判定
        self.assertTrue(np.isnan(r_nan["normalized_shift"][0]))
        self.assertEqual(det.mean_history[0], [])

        det_ok = _detector([50.0], [1.0])
        det_ok.update(np.array([50.0]))
        r_inf = det_ok.update(np.array([np.inf]))
        self.assertEqual(r_inf["valid"], [False])
        self.assertEqual(det_ok.mean_history[0], [50.0])  # 历史未被污染

        # 空输入
        with self.assertRaises(ValueError):
            det_ok.update(np.empty((0, 1)))
        with self.assertRaises(ValueError):
            det_ok.update(np.array([]))
        with self.assertRaises(ValueError):
            det_ok.update_batch(np.empty((0, 10, 1)))

        # 维度错误
        with self.assertRaises(ValueError):
            det_ok.update(np.zeros((4, 10, 1)))  # 3 维请用 update_batch
        with self.assertRaises(ValueError):
            det_ok.update(np.zeros((10, 3)))     # 通道数不匹配
        with self.assertRaises(ValueError):
            det_ok.update_batch(np.zeros((10, 1)))  # 2 维不是 [B, L, C]
        with self.assertRaises(ValueError):
            det_ok.update(np.zeros(3))           # 通道数不匹配
        with self.assertRaises(TypeError):
            det_ok.update([[50.0]])              # 非数组 / 张量

        # 参考统计量非法
        with self.assertRaises(ValueError):
            _detector([50.0, 50.0], [1.0])
        with self.assertRaises(ValueError):
            _detector([np.nan], [1.0])
        with self.assertRaises(ValueError):
            _detector([50.0], [-1.0])
        with self.assertRaises(ValueError):
            _detector([], [])
        with self.assertRaises(ValueError):
            _detector([50.0], [np.inf])

        # 参考标准差为 0 的通道：只输出 Uncertain，valid=False，其他通道正常
        r_zero = det.update(np.array([60.0, 60.0]))
        self.assertEqual(r_zero["drift_type"][1], DRIFT_UNCERTAIN)
        self.assertEqual(r_zero["valid"][1], False)
        self.assertEqual(r_zero["valid"][0], True)
        self.assertEqual(det.mean_history[1], [])

        # 非法配置
        with self.assertRaises(ValueError):
            _detector([50.0], [1.0], HISTORY_WINDOW=1)
        with self.assertRaises(ValueError):
            _detector([50.0], [1.0], PERSISTENCE_WINDOW=0)
        with self.assertRaises(ValueError):
            _detector([50.0], [1.0], RELEASE_WINDOW=0)
        with self.assertRaises(ValueError):
            _detector([50.0], [1.0], MAX_DIRECTION_FLIPS=4)
        with self.assertRaises(ValueError):
            _detector([50.0], [1.0], DRIFT_THRESHOLD=-0.1)
        with self.assertRaises(ValueError):
            _detector([50.0], [1.0], HISTORY_WINDOW=5.5)

    # ------------------------------------------------------------------ 测试 8
    def test_8_window_shapes_and_batch_order(self):
        """[C] / [L, C] / Tensor 输入等价；update_batch 按时间顺序逐个窗口处理。"""
        rng = np.random.default_rng(self.seed)
        n_channels, window_len = 2, 10

        # 用固定的窗口均值序列构造窗口数据（窗口内为均值 + 小噪声）
        means = np.array([
            [50.0, 50.0],
            [50.0, 50.0],
            [60.0, 50.5],
            [60.0, 51.0],
            [60.0, 51.5],
        ])
        windows = means[:, None, :] + rng.normal(scale=0.01, size=(len(means), window_len, n_channels))

        det_seq = _detector([50.0, 50.0], [1.0, 1.0])
        seq_types = [det_seq.update(windows[t])["drift_type"] for t in range(len(means))]

        det_batch = _detector([50.0, 50.0], [1.0, 1.0])
        batch_results = det_batch.update_batch(windows)
        self.assertEqual(len(batch_results), len(means))
        self.assertEqual([r["drift_type"] for r in batch_results], seq_types)
        self.assertEqual(det_batch.window_index, len(means) - 1)
        # batch 按时间顺序处理：第 3 个窗口（索引 2）出现跳变候选
        self.assertEqual(batch_results[2]["candidate_status"][0], DRIFT_ABRUPT)
        self.assertEqual(batch_results[2]["drift_type"][0], DRIFT_UNCERTAIN)

        # 传入预先算好的 [C] 均值与传入 [L, C] 原始窗口结果一致
        det_mean = _detector([50.0, 50.0], [1.0, 1.0])
        for t in range(len(means)):
            det_mean.update(means[t])
        det_window = _detector([50.0, 50.0], [1.0, 1.0])
        for t in range(len(means)):
            det_window.update(np.repeat(means[t][None, :], window_len, axis=0))
        self.assertEqual(det_mean.drift_types, det_window.drift_types)
        self.assertEqual(det_mean.mean_history, det_window.mean_history)

        # Tensor 输入
        det_tensor = _detector([50.0, 50.0], [1.0, 1.0])
        for t in range(len(means)):
            det_tensor.update(torch.from_numpy(np.repeat(means[t][None, :], window_len, axis=0).astype(np.float32)))
        self.assertEqual(det_tensor.drift_types, det_mean.drift_types)

    def test_9_reference_data_and_reset(self):
        """from_reference_data 的统计量与 np.mean/std 一致；reset 清空状态。"""
        rng = np.random.default_rng(self.seed)
        reference = rng.normal(size=(400, 2)) * np.array([1.0, 3.0]) + np.array([0.0, 5.0])
        reference[:5, 1] = np.nan  # 含 NaN 的参考数据应被忽略

        det = ChannelDriftTypeDetector.from_reference_data(reference)
        np.testing.assert_allclose(det.reference_mean, np.array([0.0, 5.0]), atol=0.3)
        np.testing.assert_allclose(det.reference_std, np.array([1.0, 3.0]), rtol=0.15)
        self.assertEqual(det.n_channels, 2)

        det.update(np.array([0.0, 5.0]))
        det.update(np.array([30.0, 50.0]))
        self.assertGreater(det.window_index, 0)
        self.assertEqual(len(det.mean_history[0]), 2)

        det.reset()
        self.assertEqual(det.window_index, -1)
        self.assertEqual(det.drift_types, [DRIFT_NONE, DRIFT_NONE])
        self.assertEqual(det.mean_history, [[], []])


if __name__ == "__main__":
    unittest.main(verbosity=2)
