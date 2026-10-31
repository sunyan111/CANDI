#都是在项目文件中存在的模块
from models.build import build_model
from utils.parser import parse_args, load_config
from trainer import build_trainer
from utils.misc import mkdir, set_seeds, set_devices, set_wandb
from predictor import Predictor

def main():
    args = parse_args()
    cfg = load_config(args)

    # 选择 CUDA 设备
    set_devices(cfg.VISIBLE_DEVICES)

    # 初始化 wandb
    if cfg.WANDB.ENABLE:
        set_wandb(cfg)
    
    with open(mkdir(cfg.RESULT_DIR) / 'config.txt', 'w') as f:
        f.write(cfg.dump())

    # 设置随机种子
    set_seeds(cfg.SEED)

    # 构建模型
    model = build_model(cfg)

    # 构建训练器
    trainer = build_trainer(cfg, model)

    if cfg.TRAIN.ENABLE:
        trainer.train()
    if cfg.TEST.ENABLE:
        model = trainer.load_best_model()
        predictor = Predictor(cfg, model, tta=cfg.TEST.TTA.ENABLE)
        predictor.predict()
            
if __name__ == '__main__':
    main()


'''
1-5    请工具进来
8-10   读配置
12-17  选 GPU、可选开日志
19-23  存配置、设随机种子
25-29  建模型、建训练器
31-32  需要训练就训练
33-36  需要测试就加载权重并测试
38-39  程序入口 
'''