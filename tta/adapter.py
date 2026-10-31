import torch
from models.optimizer import construct_optimizer


class Adapter:
    def __init__(self, cfg, model, thresholder):
        self.cfg = cfg.clone()
        self.model = model
        self.thresholder = thresholder
        self.cfg.SOLVER = self.cfg.TEST.TTA.SOLVER  # Use TTA solver settings
        self.optimizer = construct_optimizer(self.model, self.cfg)
        self.iter = 0
        self.n_adapt = 0

    @torch.enable_grad()
    def adapt(self, inputs, scores):
        """
        该方法是 adapt 函数的占位实现。
        子类需要重写该方法以实现具体的适应逻辑。
        """
        raise NotImplementedError("The adapt method should be implemented in subclasses.")


def construct_adapter(cfg, model, thresholder, **kwargs):
    """
    根据配置为给定模型构建适配器。

    参数：
        cfg：包含适配器配置项的配置对象。
        model：待适应的模型。

    返回：
        使用给定模型和配置构造的 Adapter 实例。
    """
    model_name = cfg.MODEL.NAME
    
    if cfg.TEST.TTA.METHOD == 'M2N2':
        from tta.m2n2.adapter_m2n2 import MLPAdapter, TimesNetAdapter
        cfg.TEST.TTA.STEPS = 1
    elif cfg.TEST.TTA.METHOD == 'CANDI':
        from tta.candi.adapter_candi import MLPAdapter, TimesNetAdapter
    else:
        raise ValueError(f"Unknown TTA method: {cfg.TEST.TTA.METHOD}")
    
    if model_name == "TIMESNET":
        return TimesNetAdapter(cfg, model, thresholder, **kwargs)
    elif model_name == "MLP":
        return MLPAdapter(cfg, model, thresholder, **kwargs)
    else:
        raise ValueError(f"Unknown model name: {model_name}")