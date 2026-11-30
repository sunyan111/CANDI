"""CANDI 分阶段调试脚本（配合 .vscode/launch.json 使用）。

用法:
    python scratch.py --stage 1          # 只看配置
    python scratch.py --stage 2          # 数据加载 / 窗口 / 标签
    python scratch.py --stage 3          # 模型 + checkpoint + 分数/表征
    python scratch.py --stage 4          # 全量打分 + 阈值 + 无 TTA 指标
    python scratch.py --stage 5          # 构造 adapter + 参考池 + 可训练参数
    python scratch.py --stage 6 --batches 5   # 前 N 个 batch 的在线适应

追加/覆盖任意配置（放在最后）:
    python scratch.py --stage 4 --set TEST.THRESHOLD.ANOMALY_RATIO 1.0
"""

import argparse
import time

import numpy as np
import torch

# 默认实验（可被 --set 覆盖）
DEFAULT_OPTS = [
    "DATA.NAME", "SMD_1-8",
    "DATA_LOADER.NUM_WORKERS", "0",          # 调试必须为 0，否则断点打不到子进程
    "TEST.THRESHOLD.ANOMALY_RATIO", "5.0",
    "TEST.TTA.SOLVER.BASE_LR", "0.03",
    "TEST.TTA.STEPS", "1",
    "TEST.TTA.CANDI.GATING_INIT", "0.5",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, default=1,
                   help="1=cfg 2=data 3=model 4=threshold 5=adapter 6=online")
    p.add_argument("--batches", type=int, default=20, help="stage 6 遍历的 batch 数")
    p.add_argument("--set", nargs=argparse.REMAINDER, default=[],
                   help="追加配置，形如 TEST.TTA.STEPS 5")
    return p.parse_args()


def build_cfg(extra):
    """复用 utils.parser.load_config，保证和 main.py 完全一致。"""
    from utils.parser import load_config
    opts = DEFAULT_OPTS + list(extra)
    if len(opts) % 2 != 0:
        raise SystemExit(f"配置必须是 KEY VALUE 成对出现，当前: {opts}")
    return load_config(argparse.Namespace(cfg_file=None, opts=opts))


def load_model(cfg):
    """构建模型并加载 checkpoint_best.pth。"""
    from models.build import build_model
    from trainer import build_trainer
    model = build_model(cfg)
    trainer = build_trainer(cfg, model)
    model = trainer.load_best_model()
    model.eval()
    return model


def fmt(t):
    """张量/数组的简短描述。"""
    if isinstance(t, torch.Tensor):
        return f"{tuple(t.shape)} {str(t.dtype).replace('torch.', '')} {t.device}"
    a = np.asarray(t)
    return f"{a.shape} {a.dtype} {a.device if hasattr(a, 'device') else 'cpu'}"


# --------------------------------------------------------------------------- #
# stage 1: 配置
# --------------------------------------------------------------------------- #
def stage_cfg(cfg):
    print("=" * 78)
    print("STAGE 1: config")
    print("=" * 78)
    print(f"DATA.NAME              : {cfg.DATA.NAME}")
    print(f"DATA.N_VAR / WIN_SIZE  : {cfg.DATA.N_VAR} / {cfg.DATA.WIN_SIZE}")
    print(f"DATA.TRAIN_RATIO       : {cfg.DATA.TRAIN_RATIO}")
    print(f"MODEL.NAME             : {cfg.MODEL.NAME}")
    print(f"TRAIN.ENABLE           : {cfg.TRAIN.ENABLE}   (目录不存在时会自动变 True)")
    print(f"TEST.ENABLE            : {cfg.TEST.ENABLE}")
    print(f"TTA                    : enable={cfg.TEST.TTA.ENABLE} method={cfg.TEST.TTA.METHOD}")
    print(f"  USE_FPM/USE_SANA     : {cfg.TEST.TTA.CANDI.USE_FPM} / {cfg.TEST.TTA.CANDI.USE_SANA}")
    print(f"  USE_HARD/USE_MODERATE: {cfg.TEST.TTA.CANDI.USE_HARD} / {cfg.TEST.TTA.CANDI.USE_MODERATE}")
    print(f"  MIN_SAMPLES / STEPS  : {cfg.TEST.TTA.CANDI.MIN_SAMPLES} / {cfg.TEST.TTA.STEPS}")
    print(f"  LR / GATING_INIT     : {cfg.TEST.TTA.SOLVER.BASE_LR} / {cfg.TEST.TTA.CANDI.GATING_INIT}")
    print(f"THRESHOLD              : type={cfg.TEST.THRESHOLD.TYPE} "
          f"alpha={cfg.TEST.THRESHOLD.ANOMALY_RATIO}")
    print(f"CHECKPOINT_DIR         : {cfg.TRAIN.CHECKPOINT_DIR}")
    print(f"RESULT_DIR             : {cfg.RESULT_DIR}")


# --------------------------------------------------------------------------- #
# stage 2: 数据
# --------------------------------------------------------------------------- #
def stage_data(cfg):
    from datasets.build import build_dataset
    from datasets.loader import get_test_dataloader

    print("=" * 78)
    print("STAGE 2: data")
    print("=" * 78)
    ds = {s: build_dataset(cfg, s) for s in ("train", "val", "test")}
    win = cfg.DATA.WIN_SIZE

    for s, d in ds.items():
        arr = getattr(d, s)
        lab = getattr(d, f"{s}_labels").ravel()
        print(f"[{s:<5}] raw={arr.shape} windows={len(d)} "
              f"label_ratio={lab.mean():.4%} (points={lab.sum()})")

    te = ds["test"]
    lab = te.test_labels.ravel()
    csum = np.concatenate([[0], np.cumsum(lab)])
    win_lab = (csum[win:] - csum[:-win]) > 0
    print(f"\n[test ] 窗口级异常率（任一时刻异常→1）= {win_lab.mean():.4%} "
          f"({win_lab.sum()}/{len(win_lab)})")

    x, y = te[0]
    print(f"ds_test[0]             : x={fmt(x)} label={y} (int)")
    print(f"ds_test.test[0:3, :4]  :\n{te.test[:3, :4]}")

    dl = get_test_dataloader(cfg)
    inputs, labels = next(iter(dl))
    print(f"\n一个 batch             : inputs={fmt(inputs)} labels={fmt(labels)}")
    print(f"batch 数               : {len(dl)}")


# --------------------------------------------------------------------------- #
# stage 3: 模型前向 / 打分 / 表征
# --------------------------------------------------------------------------- #
def stage_model(cfg):
    from datasets.loader import get_test_dataloader
    from trainer import prepare_inputs

    print("=" * 78)
    print("STAGE 3: model forward / score / representation")
    print("=" * 78)
    model = load_model(cfg)
    print(f"model class            : {model.__class__.__name__}")
    print(f"参数总量               : {sum(p.numel() for p in model.parameters()):,}")

    inputs, labels = prepare_inputs(next(iter(get_test_dataloader(cfg))))
    print(f"\ninputs                 : {fmt(inputs)}")

    with torch.no_grad():
        recon = model(inputs)
        scores = model.get_anomaly_scores(inputs)
        z = model.get_representations(inputs)

    print(f"recon                  : {fmt(recon)}  (重构 x_hat)")
    print(f"scores                 : {fmt(scores)}  min={scores.min():.4f} "
          f"mean={scores.mean():.4f} max={scores.max():.4f}")
    print(f"representations        : {fmt(z)}  L2 norm 前3={z.norm(dim=1)[:3].tolist()}")
    print(f"label 分布             : {labels.unique(return_counts=True)}")


# --------------------------------------------------------------------------- #
# stage 4: 全量打分 + 阈值 + 无 TTA 指标
# --------------------------------------------------------------------------- #
def stage_threshold(cfg):
    from predictor import Predictor
    from threshold import Thresholder

    print("=" * 78)
    print("STAGE 4: scores / threshold / metrics (without TTA)")
    print("=" * 78)
    model = load_model(cfg)
    pred = Predictor(cfg, model, tta=True)

    t0 = time.time()
    train_scores = pred._get_train_scores()
    val_scores = pred._get_val_scores()
    test_scores = pred._get_test_scores()
    test_labels = pred._get_test_labels()
    print(f"打分耗时               : {time.time() - t0:.1f}s")
    print(f"train_scores           : {fmt(train_scores)}")
    print(f"val_scores             : {fmt(val_scores)}")
    print(f"test_scores            : {fmt(test_scores)}")
    print(f"test_labels            : {fmt(test_labels)}")

    cfg.TEST.THRESHOLD.TYPE = "ratio"
    thr = Thresholder(cfg, None, None, train_scores, val_scores)
    print(f"\nthreshold(ratio, a={cfg.TEST.THRESHOLD.ANOMALY_RATIO}) = {thr.threshold:.6f}")
    print(f"应为 percentile(val_scores, {100 - cfg.TEST.THRESHOLD.ANOMALY_RATIO}) "
          f"= {np.percentile(val_scores, 100 - cfg.TEST.THRESHOLD.ANOMALY_RATIO):.6f}")

    p = test_scores > thr.threshold
    print(f"判为异常的测试窗口比例  : {p.mean():.4%}")
    print(f"指标                   : {Predictor.get_results(test_scores, test_labels, p)}")


# --------------------------------------------------------------------------- #
# 准备 TTA 需要的全部对象（stage 5/6 共用）
# --------------------------------------------------------------------------- #
def prepare_tta(cfg):
    from predictor import Predictor
    from threshold import Thresholder
    from tta.adapter import construct_adapter

    model = load_model(cfg)
    pred = Predictor(cfg, model, tta=True)

    train_scores = pred._get_train_scores()
    val_scores, val_inputs = pred._get_val_scores(return_inputs=True)
    test_scores = pred._get_test_scores()
    test_labels = pred._get_test_labels()

    cfg.TEST.THRESHOLD.TYPE = "ratio"
    thr = Thresholder(cfg, None, None, train_scores, val_scores)
    adapter = construct_adapter(
        cfg, pred.model, thr,
        test_labels=test_labels,
        val_scores=val_scores,
        val_inputs=val_inputs,
    )
    return dict(pred=pred, thr=thr, adapter=adapter,
                train_scores=train_scores, val_scores=val_scores,
                test_scores=test_scores, test_labels=test_labels)


# --------------------------------------------------------------------------- #
# stage 5: adapter 构造
# --------------------------------------------------------------------------- #
def stage_adapter(cfg):
    print("=" * 78)
    print("STAGE 5: construct adapter")
    print("=" * 78)
    ctx = prepare_tta(cfg)
    adapter = ctx["adapter"]

    print(f"val_scores             : {fmt(adapter.val_scores)}")
    print(f"val_representations    : {fmt(adapter.val_representations)}")
    print(f"cov_inv                : {fmt(adapter.representations_cov_inv)}")
    print(f"topk (alpha={cfg.TEST.THRESHOLD.ANOMALY_RATIO})".ljust(23)
          + f": {adapter.topk}  参考池 {fmt(adapter.topk_representations)}")
    print(f"moderate 参考池        : {fmt(adapter.moderate_representations)}")
    print(f"q1 / q3                : {adapter.q1:.6f} / {adapter.q3:.6f}")
    print(f"test_labels            : {fmt(adapter.test_labels)}")

    n_all = sum(p.numel() for p in ctx["pred"].model.parameters())
    trainable = [(n, tuple(p.shape)) for n, p in ctx["pred"].model.named_parameters() if p.requires_grad]
    print(f"\n可训练参数块数         : {len(trainable)} / 总参数量 {n_all:,}")
    for n, s in trainable[:6]:
        print(f"   {n:<30} {s}")
    if len(trainable) > 6:
        print(f"   ... 共 {len(trainable)} 块")
    if hasattr(ctx["pred"].model, "sana_in"):
        print(f"sana_in.gating         : {ctx['pred'].model.sana_in.gating[:5].tolist()}")
        print(f"tanh(gating)           : {torch.tanh(ctx['pred'].model.sana_in.gating[:5]).tolist()}")


# --------------------------------------------------------------------------- #
# stage 6: 前 N 个 batch 的在线适应
# --------------------------------------------------------------------------- #
def trainable_snapshot(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def stage_online(cfg, n_batches):
    from trainer import prepare_inputs

    print("=" * 78)
    print("STAGE 6: online adaptation")
    print("=" * 78)
    ctx = prepare_tta(cfg)
    pred, adapter = ctx["pred"], ctx["adapter"]
    thr_value = ctx["thr"].threshold
    print(f"threshold              : {thr_value:.6f}")
    print("提示: hard_buf/mod_buf 是 adapt 执行后的剩余缓冲（触发更新后归零），"
          "n_adapt 增加即表示发生了一次参数更新")
    print(f"{'batch':>5} {'score min/mean/max':>26} {'hard_buf':>8} {'mod_buf':>7} "
          f"{'n_adapt':>14} {'updated':>8}")
    print("-" * 78)

    for i, batch in enumerate(pred.test_loader):
        inputs, labels = prepare_inputs(batch)
        scores = pred.model.get_anomaly_scores(inputs)

        before = trainable_snapshot(pred.model)
        n_adapt_before = adapter.n_adapt
        adapter.adapt(inputs, scores)
        after = trainable_snapshot(pred.model)

        changed = any(not torch.equal(before[k], after[k]) for k in before)
        print(f"{i:>5} "
              f"{scores.min().item():>8.4f}/{scores.mean().item():>7.4f}/{scores.max().item():>8.4f} "
              f"{adapter.n_samples_to_adapt_hard:>5} "
              f"{adapter.n_samples_to_adapt_moderate:>5} "
              f"{n_adapt_before:>6}->{adapter.n_adapt:<6} "
              f"{str(changed):>8}")

        if changed:
            g = pred.model.sana_in.gating.detach()
            g0 = before.get("sana_in.gating")
            delta = (g - g0).abs().max().item() if g0 is not None else float("nan")
            print(f"        更新生效: |delta gating| max = {delta:.6f}")
            print(f"        当前 gating[:5] = {g[:5].tolist()}")

        if i + 1 >= n_batches:
            print(f"\n已跑 {n_batches} 个 batch，停止。")
            break


def main():
    args = parse_args()
    cfg = build_cfg(args.set)

    from utils.misc import set_devices, set_seeds
    set_devices(cfg.VISIBLE_DEVICES)
    set_seeds(cfg.SEED)

    stages = {
        1: lambda: stage_cfg(cfg),
        2: lambda: stage_data(cfg),
        3: lambda: stage_model(cfg),
        4: lambda: stage_threshold(cfg),
        5: lambda: stage_adapter(cfg),
        6: lambda: stage_online(cfg, args.batches),
    }
    if args.stage not in stages:
        raise SystemExit(f"--stage 必须是 {sorted(stages)} 之一")
    stages[args.stage]()


if __name__ == "__main__":
    main()
