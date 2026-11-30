"""drift.ks.ChannelKSDetector 的单元测试。

运行方式（项目根目录下）::

    python -m unittest tests.test_ks_detector -v

所有随机数都使用固定种子，结果可复现。
"""

import unittest

import numpy as np
import torch

from drift.ks import ChannelKSDetector


def _gaussian(rng, n, c, mean=0.0, std=1.0):
    """生成 [N, C] 的正态样本，各通道相同参数（便于单独改动某通道）。"""
    return rng.normal(loc=mean, scale=std, size=(n, c))


class TestChannelKSDetector(unittest.TestCase):
    def setUp(self):
        self.seed = 2024

    # ------------------------------------------------------------------ 测试 1
    def test_1_identical_distributions(self):
        """参考与测试来自同一分布：所有通道的 KS 统计量都应较小。"""
        rng = np.random.default_rng(self.seed)
        n, c = 4000, 3
        ref = _gaussian(rng, n, c)
        test = _gaussian(rng, n, c)

        results = ChannelKSDetector(min_samples=30).compute(
            reference_data=ref, test_data=test
        )

        stats = np.asarray(results["ks_statistic"])
        self.assertEqual(len(stats), c)
        self.assertTrue(all(results["valid"]))
        # 双侧 KS 在 n=4000 下的 5% 临界值约 0.03，这里留足余量
        self.assertLess(float(stats.max()), 0.1)
        self.assertTrue(all(np.isfinite(results["p_value"])))

    # ------------------------------------------------------------------ 测试 2
    def test_2_mean_shift_in_single_channel(self):
        """只有第 2 个（索引 1）通道整体 +5：应只在第 1 通道出现大 KS。"""
        rng = np.random.default_rng(self.seed)
        n, c = 4000, 3
        ref = _gaussian(rng, n, c)
        test = _gaussian(rng, n, c)
        test[:, 1] += 5.0  # 均值漂移

        results = ChannelKSDetector(min_samples=30).compute(
            reference_data=ref, test_data=test
        )

        stats = np.asarray(results["ks_statistic"])
        self.assertTrue(all(results["valid"]))
        self.assertGreater(float(stats[1]), 0.9)  # 均值偏移 5σ，ECDF 基本不重叠
        self.assertLess(float(stats[0]), 0.1)
        self.assertLess(float(stats[2]), 0.1)
        self.assertEqual(int(np.argmax(stats)), 1)
        # p-value 只作辅助信息，这里验证它随统计量变小
        self.assertLess(results["p_value"][1], 1e-10)

    # ------------------------------------------------------------------ 测试 3
    def test_3_variance_shift_in_single_channel(self):
        """均值不变、只放大第 2 个（索引 1）通道的方差，KS 应能反映分布变化。"""
        rng = np.random.default_rng(self.seed)
        n, c = 4000, 3
        ref = _gaussian(rng, n, c)
        test = _gaussian(rng, n, c)
        test[:, 1] *= 3.0  # 均值仍为 0，标准差 1 -> 3

        results = ChannelKSDetector(min_samples=30).compute(
            reference_data=ref, test_data=test
        )

        stats = np.asarray(results["ks_statistic"])
        self.assertTrue(all(results["valid"]))
        self.assertGreater(float(stats[1]), 0.15)
        self.assertGreater(float(stats[1]), 3.0 * float(max(stats[0], stats[2])))
        self.assertEqual(int(np.argmax(stats)), 1)
        # 方差变化属于分布变化，而不是均值变化，这里同时确认均值近似不变
        self.assertLess(abs(float(test[:, 1].mean())), 0.2)

    # ------------------------------------------------------------------ 测试 4
    def test_4_all_channels_shifted(self):
        """所有通道都发生漂移：输出维度为 C，且每个通道都能被识别。"""
        rng = np.random.default_rng(self.seed)
        n, c = 3000, 5
        ref = _gaussian(rng, n, c)
        test = _gaussian(rng, n, c, mean=3.0)

        results = ChannelKSDetector(min_samples=30).compute(
            reference_data=ref, test_data=test
        )

        for key in ("ks_statistic", "p_value", "valid",
                    "reference_sample_count", "test_sample_count"):
            self.assertIn(key, results)
            self.assertEqual(len(results[key]), c)

        stats = np.asarray(results["ks_statistic"])
        self.assertTrue(all(results["valid"]))
        self.assertTrue(all(stats > 0.5))
        self.assertEqual(results["reference_sample_count"], [n] * c)
        self.assertEqual(results["test_sample_count"], [n] * c)

    # ------------------------------------------------------------------ 测试 5
    def test_5_invalid_inputs(self):
        """异常输入：空数组、维度错误、通道不匹配、缺少参考数据等。"""
        rng = np.random.default_rng(self.seed)
        ref = _gaussian(rng, 100, 3)

        # 空数组
        with self.assertRaises(ValueError):
            ChannelKSDetector().compute(
                reference_data=np.empty((0, 3)), test_data=ref
            )
        with self.assertRaises(ValueError):
            ChannelKSDetector().compute(
                reference_data=ref, test_data=np.empty((0, 3))
            )

        # 维度错误（1 维 / 4 维）
        with self.assertRaises(ValueError):
            ChannelKSDetector().compute(reference_data=ref[:, 0], test_data=ref)
        with self.assertRaises(ValueError):
            ChannelKSDetector().compute(
                reference_data=ref.reshape(10, 10, 1, 3), test_data=ref
            )

        # 通道数不匹配
        with self.assertRaises(ValueError):
            ChannelKSDetector().compute(
                reference_data=ref, test_data=_gaussian(rng, 100, 4)
            )

        # 未设置参考数据 / 未提供测试数据
        with self.assertRaises(RuntimeError):
            ChannelKSDetector().compute(test_data=ref)
        with self.assertRaises(ValueError):
            ChannelKSDetector().compute(reference_data=ref, test_data=None)

        # 非数组 / 张量输入
        with self.assertRaises(TypeError):
            ChannelKSDetector().compute(reference_data=[[0.0, 1.0]], test_data=ref)

        # min_samples 参数非法
        with self.assertRaises(ValueError):
            ChannelKSDetector(min_samples=1)

    def test_5b_nan_inf_handling(self):
        """NaN / Inf 被剔除，并记录每通道的有效样本数与 valid 标记。"""
        rng = np.random.default_rng(self.seed)
        n, c = 500, 3
        ref = _gaussian(rng, n, c)
        test = _gaussian(rng, n, c)

        ref[:10, 0] = np.nan
        ref[10:20, 1] = np.inf
        test[20:25, 0] = np.nan
        test[25:30, 2] = -np.inf

        results = ChannelKSDetector(min_samples=30).compute(
            reference_data=ref, test_data=test
        )

        self.assertEqual(results["reference_sample_count"], [n - 10, n - 10, n])
        self.assertEqual(results["test_sample_count"], [n - 5, n, n - 5])
        self.assertTrue(all(results["valid"]))
        self.assertTrue(all(np.isfinite(results["ks_statistic"])))

        # 有效样本不足：min_samples 高于可用样本数时应标记为无效且返回 NaN
        results_low = ChannelKSDetector(min_samples=n + 1).compute(
            reference_data=ref, test_data=test
        )
        self.assertFalse(any(results_low["valid"]))
        self.assertTrue(all(np.isnan(results_low["ks_statistic"])))
        self.assertTrue(all(np.isnan(results_low["p_value"])))

    def test_5c_partially_empty_channel(self):
        """某个通道全部是 NaN 时，该通道无效，但不影响其他通道。"""
        rng = np.random.default_rng(self.seed)
        n, c = 400, 3
        ref = _gaussian(rng, n, c)
        test = _gaussian(rng, n, c)
        ref[:, 2] = np.nan
        test[:, 2] = np.nan
        test[:, 1] += 5.0

        results = ChannelKSDetector(min_samples=30).compute(
            reference_data=ref, test_data=test
        )

        self.assertEqual(results["valid"], [True, True, False])
        self.assertEqual(results["reference_sample_count"][2], 0)
        self.assertEqual(results["test_sample_count"][2], 0)
        self.assertTrue(np.isnan(results["ks_statistic"][2]))
        self.assertGreater(float(results["ks_statistic"][1]), 0.9)

    # ------------------------------------------------------------------ 测试 6
    def test_6_batch_window_shape_and_tensor_input(self):
        """[B, L, C] 与 [B*L, C] 结果一致；Tensor 与 NumPy 结果一致。"""
        rng = np.random.default_rng(self.seed)
        b, length, c = 64, 10, 4
        ref = rng.normal(size=(b * length, c))
        test = rng.normal(size=(b, length, c))
        test[:, :, 2] += 5.0  # 只在通道 2 上做均值漂移

        detector = ChannelKSDetector(min_samples=30)
        res_3d = detector.compute(reference_data=ref, test_data=test)
        res_2d = detector.compute(
            reference_data=ref, test_data=test.reshape(b * length, c)
        )
        # Tensor 路径用同一份 float32 数据做对比，避免 float32 舍入带来的微小差异
        test32 = test.astype(np.float32)
        res_tensor = ChannelKSDetector(min_samples=30).compute(
            reference_data=torch.from_numpy(ref),
            test_data=torch.from_numpy(test32),
        )
        res_numpy32 = ChannelKSDetector(min_samples=30).compute(
            reference_data=ref, test_data=test32
        )

        # 参考/测试样本数都按 [B*L, C] 池化，未混合通道
        self.assertEqual(res_3d["test_sample_count"], [b * length] * c)
        self.assertEqual(res_3d["reference_sample_count"], [b * length] * c)

        np.testing.assert_allclose(
            np.asarray(res_3d["ks_statistic"]),
            np.asarray(res_2d["ks_statistic"]),
        )
        np.testing.assert_allclose(
            np.asarray(res_tensor["ks_statistic"]),
            np.asarray(res_numpy32["ks_statistic"]),
        )
        np.testing.assert_allclose(
            np.asarray(res_3d["ks_statistic"]),
            np.asarray(res_numpy32["ks_statistic"]),
            atol=1e-3,
        )

        stats = np.asarray(res_3d["ks_statistic"])
        self.assertEqual(int(np.argmax(stats)), 2)
        self.assertGreater(float(stats[2]), 0.9)

    def test_7_reference_is_reused(self):
        """参考数据固定后重复计算：结果与逐次传入相同参考完全一致。"""
        rng = np.random.default_rng(self.seed)
        n, c, length = 2000, 3, 200
        ref = rng.normal(size=(n, c))

        detector = ChannelKSDetector(min_samples=30).set_reference(ref)
        self.assertEqual(detector.n_channels, c)
        self.assertEqual(detector.reference_sample_count, [n] * c)

        window = rng.normal(size=(length, c))
        window[:, 0] += 5.0

        res_reuse = detector.compute(test_data=window)
        res_fresh = ChannelKSDetector(min_samples=30).compute(
            reference_data=ref, test_data=window
        )

        self.assertEqual(res_reuse["valid"], res_fresh["valid"])
        np.testing.assert_allclose(
            np.asarray(res_reuse["ks_statistic"]),
            np.asarray(res_fresh["ks_statistic"]),
        )
        self.assertGreater(float(res_reuse["ks_statistic"][0]), 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
