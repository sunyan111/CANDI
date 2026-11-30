"""KS 漂移调制（KSDriftModulation）与 SANA 集成、适配器接线的单元测试。

运行方式（项目根目录下）::

    python -m unittest tests.test_ks_modulation -v
"""

import unittest

import numpy as np
import torch

from config import get_cfg_defaults
from tta.candi.adapter_candi import CANDIAdapter, SANA
from tta.candi.channel_gate import KSDriftModulation


def _cfg(n_var=3, win=8, gating_init=0.5):
    cfg = get_cfg_defaults()
    cfg.DATA.N_VAR = n_var
    cfg.DATA.WIN_SIZE = win
    cfg.SANA.TYPE = "Linear"
    cfg.TEST.TTA.ENABLE = True
    cfg.TEST.TTA.METHOD = "CANDI"
    cfg.TEST.TTA.CANDI.GATING_INIT = gating_init
    return cfg


class TestKSDriftModulation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2024)
        np.random.seed(2024)

    # ------------------------------------------------------------------ 边界条件
    def test_1_boundary_conditions(self):
        """D<=tau1 → r=0（调制=1）；D>=tau2 → r=1（调制=1+alpha）；中间线性插值。"""
        modulation = KSDriftModulation(tau1=0.1, tau2=0.5, alpha=0.5)
        ks = torch.tensor([0.0, 0.05, 0.1, 0.3, 0.5, 0.9])

        strength = modulation.strength(ks)
        torch.testing.assert_close(
            strength, torch.tensor([0.0, 0.0, 0.0, 0.5, 1.0, 1.0])
        )
        torch.testing.assert_close(
            modulation.modulation(ks).flatten(),
            torch.tensor([1.0, 1.0, 1.0, 1.25, 1.5, 1.5]),
        )
        # 边界再确认一次
        self.assertEqual(float(modulation.strength(torch.tensor([0.1]))), 0.0)
        self.assertEqual(float(modulation.strength(torch.tensor([0.5]))), 1.0)

    # ------------------------------------------------------------------ 逐通道调制
    def test_2_per_channel_modulation(self):
        """每个通道按自己的漂移强度缩放修正量，Batch / 时间维不受影响。"""
        modulation = KSDriftModulation(tau1=0.1, tau2=0.5, alpha=0.5)
        delta = torch.ones(2, 4, 3)
        ks = torch.tensor([0.0, 0.3, 0.9])  # r = [0, 0.5, 1]

        out = modulation(delta, ks)
        self.assertEqual(tuple(out.shape), (2, 4, 3))
        torch.testing.assert_close(out[:, :, 0], torch.full((2, 4), 1.0))
        torch.testing.assert_close(out[:, :, 1], torch.full((2, 4), 1.25))
        torch.testing.assert_close(out[:, :, 2], torch.full((2, 4), 1.5))
        self.assertTrue(torch.equal(out[0], out[1]))
        self.assertTrue(torch.equal(out[:, 0, :], out[:, -1, :]))

    def test_3_alpha_zero_is_identity(self):
        """alpha=0 时调制项恒为 1，输出与输入完全一致。"""
        modulation = KSDriftModulation(tau1=0.1, tau2=0.5, alpha=0.0)
        delta = torch.randn(3, 5, 4)
        torch.testing.assert_close(modulation(delta, torch.tensor([0.0, 0.3, 0.9, 1.0])), delta)

    def test_4_dimension_alignment(self):
        """支持 [C] 与 [B, C] 两种统计量形状；通道数不一致时报错。"""
        modulation = KSDriftModulation()
        delta = torch.ones(2, 3, 3)

        mod_vector = modulation.modulation(torch.tensor([0.2, 0.4, 0.6]))
        self.assertEqual(tuple(mod_vector.shape), (1, 1, 3))

        per_batch = modulation.modulation(torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]))
        self.assertEqual(tuple(per_batch.shape), (2, 1, 3))
        torch.testing.assert_close(per_batch[0].flatten(), torch.ones(3))
        torch.testing.assert_close(per_batch[1].flatten(), torch.full((3,), 1.5))

        with self.assertRaises(ValueError):
            modulation(delta, torch.tensor([0.1, 0.2]))  # 通道数不匹配
        with self.assertRaises(ValueError):
            modulation(torch.ones(3, 4), torch.tensor([0.1, 0.2, 0.3]))  # 非 3 维 ΔX
        # [B, C] 是合法的统计量形状（逐窗口统计量），强度形状应保持一致
        self.assertEqual(tuple(modulation.strength(torch.zeros(2, 3)).shape), (2, 3))
        with self.assertRaises(ValueError):
            modulation.strength(torch.zeros(2, 3, 4))  # 只接受 [C] 或 [B, C]

    def test_5_no_gradient_through_ks(self):
        """KS 统计量不参与梯度；ΔX 路径的梯度保持正常。"""
        modulation = KSDriftModulation(tau1=0.1, tau2=0.5, alpha=0.5)
        delta = torch.ones(1, 2, 3, requires_grad=True)
        ks = torch.tensor([0.1, 0.3, 0.5], requires_grad=True)

        strength = modulation.strength(ks)
        self.assertFalse(strength.requires_grad)

        out = modulation(delta, ks)
        self.assertTrue(out.requires_grad)
        out.sum().backward()
        self.assertIsNotNone(delta.grad)
        torch.testing.assert_close(delta.grad[0, 0], torch.tensor([1.0, 1.25, 1.5]))
        self.assertIsNone(ks.grad)  # KS 统计量不会拿到梯度
        self.assertEqual(len(list(modulation.parameters())), 0)  # 调制模块本身无参数

    # ------------------------------------------------------------------ SANA 集成
    def test_6_sana_integration(self):
        """X' = X + G_base ⊙ (1+alpha*R) ⊙ ΔX；清除统计量后恢复原修正量。"""
        cfg = _cfg(n_var=3, win=8, gating_init=0.5)
        sana = SANA(cfg)
        x = torch.randn(2, 8, 3)
        baseline = sana(x)  # 未挂调制

        sana.ks_modulation = KSDriftModulation(tau1=0.1, tau2=0.5, alpha=0.5)
        ks = torch.tensor([0.0, 0.3, 0.9])  # 调制系数 [1.0, 1.25, 1.5]
        sana.set_ks_statistics(ks)

        modulated = sana(x)
        expected = baseline * torch.tensor([1.0, 1.25, 1.5]).view(1, 1, 3)
        torch.testing.assert_close(modulated, expected)

        # 残差公式核对：X' = X + modulated
        x_new = x + modulated
        torch.testing.assert_close(x_new, x + expected)

        # 清除统计量 → 与原始 SANA 完全一致
        sana.clear_ks_statistics()
        torch.testing.assert_close(sana(x), baseline)

        # 未挂调制时调用 set 会报错
        plain = SANA(cfg)
        with self.assertRaises(RuntimeError):
            plain.set_ks_statistics(ks)

    def test_7_invalid_config(self):
        for kwargs in ({"tau1": 0.5, "tau2": 0.5}, {"tau1": 0.5, "tau2": 0.1},
                       {"alpha": -0.1}, {"tau1": float("nan")}):
            with self.assertRaises(ValueError):
                KSDriftModulation(**kwargs)

    # ------------------------------------------------------------------ 适配器接线
    def test_8_adapter_plumbing(self):
        """适配器把 KS 统计量写入输入侧 SANA，并对 NaN 做安全替换。"""
        cfg = _cfg()
        adapter = object.__new__(CANDIAdapter)
        adapter.cfg = cfg
        adapter.model = type("M", (), {})()
        adapter.model.sana_in = SANA(cfg)
        adapter.model.sana_in.ks_modulation = KSDriftModulation(0.1, 0.5, 0.5)

        strength = adapter._apply_ks_statistics([0.0, 0.3, np.nan], "test_global")
        torch.testing.assert_close(strength, torch.tensor([0.0, 0.5, 0.0]))
        stored = adapter.model.sana_in._ks_statistics
        self.assertEqual(tuple(stored.shape), (3,))
        torch.testing.assert_close(stored, torch.tensor([0.0, 0.3, 0.0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
