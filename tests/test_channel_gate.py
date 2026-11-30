"""逐通道门控（ChannelWiseGate）与 SANA 集成、适配器特征传递的单元测试。

运行方式（项目根目录下）::

    python -m unittest tests.test_channel_gate -v

全部在 CPU 上运行，使用固定随机种子。
"""

import copy
import io
import unittest

import numpy as np
import torch
import torch.nn as nn

from config import get_cfg_defaults
from drift.features import DriftFeatureProvider
from models.mlp.modeling_mlp import MLP
from tta.candi.adapter_candi import CANDIAdapter, SANA
from tta.candi.channel_gate import ChannelWiseGate


def _cfg(n_var=5, win=20, gating_init=0.5):
    cfg = get_cfg_defaults()
    cfg.DATA.N_VAR = n_var
    cfg.DATA.WIN_SIZE = win
    cfg.SANA.TYPE = "Linear"  # 最省参数的时空建模分支，行为与 TCN_iTrans 一致
    cfg.MLP.Z_SIZE = 8
    cfg.TEST.TTA.ENABLE = True
    cfg.TEST.TTA.METHOD = "CANDI"
    cfg.TEST.TTA.CANDI.GATING_INIT = gating_init
    return cfg


class _FixedGate(ChannelWiseGate):
    """测试用门控：直接返回固定的门控值，便于验证逐通道缩放。"""

    def __init__(self, values):
        super().__init__(input_dim=3, hidden_dim=4)
        self.register_buffer("_fixed_values", torch.tensor(values, dtype=torch.float32))

    def forward(self, features):
        return self._fixed_values.view(1, 1, -1)


class TestChannelWiseGate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2024)
        np.random.seed(2024)

    # ------------------------------------------------------------------ 测试 1
    def test_1_tensor_shapes(self):
        """X/ΔX = [8, 100, 5]，G = [1, 1, 5] → X' 形状仍为 [8, 100, 5]。"""
        gate = ChannelWiseGate(input_dim=3, hidden_dim=8)
        X = torch.randn(8, 100, 5)
        delta_x = torch.randn(8, 100, 5)
        features = torch.randn(5, 3)

        G = gate(features)
        self.assertEqual(tuple(G.shape), (1, 1, 5))
        self.assertTrue(torch.all(G > 0) and torch.all(G < 1))

        X_new = X + gate.apply(delta_x, features)
        self.assertEqual(tuple(X_new.shape), (8, 100, 5))
        torch.testing.assert_close(X_new, X + G * delta_x)

        # 逐窗口特征 [B, C, F] → G = [B, 1, C]，同样可广播
        G_batch = gate(torch.randn(8, 5, 3))
        self.assertEqual(tuple(G_batch.shape), (8, 1, 5))
        self.assertEqual(tuple((X + delta_x * G_batch).shape), (8, 100, 5))

    # ------------------------------------------------------------------ 测试 2
    def test_2_per_channel_gating(self):
        """G = [0.9, 0.2, 0.5]：只按通道缩放，Batch / 时间维不受影响。"""
        gate = _FixedGate([0.9, 0.2, 0.5])
        X = torch.zeros(4, 7, 3)
        delta_x = torch.ones(4, 7, 3)
        features = torch.zeros(3, 3)

        X_new = X + gate.apply(delta_x, features)
        torch.testing.assert_close(X_new[:, :, 0], torch.full((4, 7), 0.9))
        torch.testing.assert_close(X_new[:, :, 1], torch.full((4, 7), 0.2))
        torch.testing.assert_close(X_new[:, :, 2], torch.full((4, 7), 0.5))
        # 同一通道的所有时间步共享同一个门控值
        self.assertTrue(torch.equal(X_new[:, 0, :], X_new[:, -1, :]))
        # batch 维未被门控影响
        self.assertTrue(torch.equal(X_new[0], X_new[-1]))

        # 修正方向不变：X' - X 与 ΔX 成逐通道比例
        ratio = (X_new - X) / delta_x
        for j, value in enumerate([0.9, 0.2, 0.5]):
            self.assertTrue(torch.allclose(ratio[:, :, j], torch.full((4, 7), value), atol=1e-6))

    # ------------------------------------------------------------------ 测试 3
    def test_3_different_drift_features(self):
        """不同漂移特征 → 不同门控；相同特征 → 相同门控（共享 MLP）。"""
        gate = ChannelWiseGate(input_dim=3, hidden_dim=8)
        features = torch.tensor([
            [0.05, 0.10, 0.00],   # 几乎无漂移
            [0.90, 4.00, 0.60],   # 强漂移
            [0.40, 1.00, -0.20],  # 中等漂移、方向相反
        ])

        G = gate(features)
        self.assertEqual(G.numel(), 3)
        values = G.flatten().detach().numpy()
        self.assertGreater(len(set(np.round(values, 8))), 1)  # 不是所有通道共用一个标量
        self.assertTrue(np.all((values > 0) & (values < 1)))

        # 同一个通道重复输入 → 完全相同的门控（共享 MLP，逐通道独立前向）
        G_same = gate(torch.stack([features[1], features[1]]))
        self.assertEqual(float(G_same[0, 0, 0]), float(G_same[0, 0, 1]))
        self.assertAlmostEqual(float(G_same[0, 0, 0]), float(G[0, 0, 1]), places=6)

    # ------------------------------------------------------------------ 测试 4
    def test_4_gradients(self):
        """门控参数与 ΔX 路径都能正常反向传播，且门控参数可被优化器更新。"""
        cfg = _cfg()
        sana = SANA(cfg)
        sana.channel_gate = ChannelWiseGate(input_dim=3, hidden_dim=8)
        sana.set_drift_features(torch.tensor([
            [0.90, 2.00, 0.30],
            [0.20, 0.10, -0.05],
            [0.50, 1.00, 0.20],
            [0.80, 4.00, 0.60],
            [0.30, 0.50, 0.00],
        ]))

        x = torch.randn(4, 20, 5)
        delta = sana(x)
        x_new = x + delta
        self.assertGreater(float(delta.abs().sum()), 0.0)

        loss = x_new.pow(2).mean()
        loss.backward()

        gate_params = list(sana.channel_gate.parameters())
        self.assertTrue(all(p.grad is not None for p in gate_params))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in gate_params))
        self.assertTrue(any(float(p.grad.abs().sum()) > 0 for p in gate_params))

        # ΔX 所在路径（SANA 自身的参数）仍然可以反传
        sana_params = [p for name, p in sana.named_parameters()
                       if not name.startswith("channel_gate.")]
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum()) > 0
                            for p in sana_params))

        # 优化器可以更新门控参数
        optimizer = torch.optim.SGD(sana.channel_gate.parameters(), lr=0.1)
        before = [p.detach().clone() for p in gate_params]
        optimizer.step()
        self.assertTrue(any(not torch.equal(b, p.detach())
                            for b, p in zip(before, gate_params)))

    # ------------------------------------------------------------------ 测试 5
    def test_5_sana_integration_and_checkpoint(self):
        """SANA 集成：门控只缩放修正量；开关关闭时行为与原 SANA 完全一致；可保存/加载。"""
        cfg = _cfg()

        # (a) 未挂门控 / 无特征时，SANA 输出与原实现一致
        sana_base = SANA(cfg)
        sana_gated = copy.deepcopy(sana_base)
        sana_gated.channel_gate = ChannelWiseGate(input_dim=3, hidden_dim=8)

        x = torch.randn(4, 20, 5)
        delta_base = sana_base(x)
        delta_no_feat = sana_gated(x)          # 有门控但未提供特征 → G = 1
        torch.testing.assert_close(delta_no_feat, delta_base)

        # (b) 提供特征后：X' = X + G ⊙ ΔX，修正方向不变（逐通道比例）
        features = torch.tensor([[0.9, 2.0, 0.3]] * 5)
        sana_gated.set_drift_features(features)
        G = sana_gated.channel_gate(features)
        delta_gated = sana_gated(x)
        torch.testing.assert_close(delta_gated, G * delta_base)
        self.assertEqual(tuple((x + delta_gated).shape), (4, 20, 5))

        # (c) 模型侧：带门控的 SANA 残差接入后，模型前向与评分正常
        model = MLP(cfg)
        model.sana_in = sana_gated
        model.sana_out = SANA(cfg)
        x_new = x + model.sana_in(x)
        self.assertEqual(tuple(model(x_new).shape), (4, 20, 5))
        scores = model.get_anomaly_scores(x)
        self.assertEqual(tuple(scores.shape), (4,))
        self.assertTrue(torch.isfinite(scores).all())
        # 输出侧 SANA 不挂门控
        self.assertIsNone(model.sana_out.channel_gate)
        with self.assertRaises(RuntimeError):
            model.sana_out.set_drift_features(features)

        # (d) checkpoint 保存 / 加载（state_dict 中包含门控参数）
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        state_dict = torch.load(buffer, map_location="cpu")
        self.assertIn("sana_in.channel_gate.mlp.0.weight", state_dict)

        model2 = MLP(cfg)
        model2.sana_in = SANA(cfg)
        model2.sana_in.channel_gate = ChannelWiseGate(input_dim=3, hidden_dim=8)
        model2.sana_out = SANA(cfg)
        model2.load_state_dict(state_dict, strict=True)
        model2.sana_in.set_drift_features(features)
        torch.testing.assert_close(model2.get_anomaly_scores(x), model.get_anomaly_scores(x))

    def test_6_timesnet_forward(self):
        """TimesNet 侧同样只通过 sana_in 使用门控，前向形状正确。"""
        from models.timesnet.modeling_timesnet import TimesNet

        cfg = _cfg(n_var=5, win=20)
        cfg.TIMESNET.e_layers = 1
        cfg.TIMESNET.d_model = 8
        cfg.TIMESNET.d_ff = 8
        cfg.TIMESNET.top_k = 1
        cfg.TIMESNET.num_kernels = 1

        model = TimesNet(cfg)
        model.sana_in = SANA(cfg)
        model.sana_in.channel_gate = ChannelWiseGate(input_dim=3, hidden_dim=8)
        model.sana_in.set_drift_features(torch.randn(5, 3))
        model.sana_out = SANA(cfg)

        x = torch.randn(2, 20, 5)
        self.assertEqual(tuple(model(x + model.sana_in(x)).shape), (2, 20, 5))
        self.assertEqual(tuple(model.get_anomaly_scores(x).shape), (2,))

    def test_7_adapter_feature_plumbing(self):
        """CANDIAdapter.update_drift_features：把最新窗口的特征写入输入侧 SANA。"""
        cfg = _cfg()
        cfg.TEST.DRIFT_TYPE.HISTORY_WINDOW = 5

        class _DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.sana_in = SANA(cfg)
                self.sana_in.channel_gate = ChannelWiseGate(input_dim=3, hidden_dim=8)

        adapter = object.__new__(CANDIAdapter)
        adapter.cfg = cfg
        adapter.model = _DummyModel()

        reference = np.random.default_rng(0).normal(size=(600, 5))
        adapter.drift_feature_provider = DriftFeatureProvider.from_reference_data(
            reference, config=cfg.TEST.DRIFT_TYPE
        )

        windows = np.random.default_rng(1).normal(size=(3, 20, 5)) + 2.0  # 带均值偏移
        features = adapter.update_drift_features(torch.from_numpy(windows))

        self.assertEqual(tuple(features.shape), (5, 3))  # [C, F]
        stored = adapter.model.sana_in._drift_features
        self.assertIsNotNone(stored)
        self.assertEqual(tuple(stored.shape), (5, 3))
        torch.testing.assert_close(stored, features)
        self.assertTrue(torch.isfinite(stored).all())
        # KS 特征未提供时该列为 0（不伪造数据）
        self.assertTrue(torch.all(stored[:, 0] == 0))
        # 第 2 列是标准化均值偏移，应明显大于 0
        self.assertGreater(float(stored[:, 1].mean()), 1.0)

        # 门控未启用（provider 为 None）时：直接返回，不写入特征
        adapter.model.sana_in.clear_drift_features()
        adapter.drift_feature_provider = None
        self.assertIsNone(adapter.update_drift_features(torch.from_numpy(windows)))
        self.assertIsNone(adapter.model.sana_in._drift_features)


if __name__ == "__main__":
    unittest.main(verbosity=2)
