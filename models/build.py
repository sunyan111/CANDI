import torch

from models.timesnet.modeling_timesnet import TimesNet
from models.mlp.modeling_mlp import MLP


def build_model(cfg):
    model_name = cfg.MODEL.NAME

    model_mapping = {
        "TIMESNET": TimesNet,
        "MLP": MLP,
    }

    if model_name in model_mapping:
        #选择模型类
        cls=model_mapping[model_name]
        #创建模型实例
        model = cls(cfg)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    if torch.cuda.is_available():
        model = model.cuda()

    return model
