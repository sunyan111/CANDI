from yacs.config import CfgNode as CN


_C = CN()
# random seed number
_C.SEED = 0
# number of gpus per node
_C.NUM_GPUS = 4
_C.VISIBLE_DEVICES = 0
# directory to save result txt file
_C.RESULT_DIR = "results"



_C.DATA_LOADER = CN()
# the number of data loading workers per gpu
_C.DATA_LOADER.NUM_WORKERS = 2
_C.DATA_LOADER.PIN_MEMORY = True
_C.DATA_LOADER.DROP_LAST = True



_C.DATA = CN()
_C.DATA.BASE_DIR = "data"
_C.DATA.NAME = "SWaT"
_C.DATA.SCALE = "standard"
_C.DATA.WIN_SIZE = 10
_C.DATA.TRAIN_STEP = 1
_C.DATA.TEST_STEP = 1
_C.DATA.N_VAR = 51
_C.DATA.SAMPLING_RATES = 1.0
_C.DATA.TRAIN_RATIO = 0.8
_C.DATA.DOWNSAMPLE_RATE = 1



_C.TRAIN = CN()
_C.TRAIN.ENABLE = False
_C.TRAIN.BATCH_SIZE = 256
_C.TRAIN.SHUFFLE = True
_C.TRAIN.DROP_LAST = True
_C.TRAIN.SPLIT = 'train'
# directory to save checkpoints
_C.TRAIN.CHECKPOINT_DIR = 'results'
# path to checkpoint to resume training
_C.TRAIN.RESUME = ''
# epoch period to save checkpoint
_C.TRAIN.CHECKPOINT_PERIOD = 200
# epoch period to evaluate on a validation set
_C.TRAIN.EVAL_PERIOD = 5
# iteration frequency to print progress meter
_C.TRAIN.PRINT_FREQ = 100
_C.TRAIN.METRIC_BEST = float("inf")
_C.TRAIN.IS_METRIC_LOWER_BETTER = True
_C.TRAIN.SAVE_EVERY_EVAL = False



_C.VAL = CN()
_C.VAL.SPLIT = 'val'
_C.VAL.BATCH_SIZE = 256
_C.VAL.SHUFFLE = False
_C.VAL.DROP_LAST = False



_C.TEST = CN()
_C.TEST.ENABLE = True
_C.TEST.SPLIT = 'test'
_C.TEST.BATCH_SIZE = 256
_C.TEST.SHUFFLE = False
_C.TEST.DROP_LAST = False
_C.TEST.THRESHOLD = CN()
_C.TEST.THRESHOLD.TYPE = 'ratio'  # ratio, best_f1
_C.TEST.THRESHOLD.ANOMALY_RATIO = 0.5  # percent
_C.TEST.ANOMALY_SCORES_DIR = ""
_C.TEST.TTA = CN()
_C.TEST.TTA.ENABLE = True
_C.TEST.TTA.METHOD = 'CANDI'  # M2N2, CANDI
_C.TEST.TTA.M2N2 = CN()
_C.TEST.TTA.M2N2.GAMMA = 0.99999
_C.TEST.TTA.CANDI = CN()
_C.TEST.TTA.CANDI.USE_FPM = True  # Whether to use FPM in CANDI adapter
_C.TEST.TTA.CANDI.USE_SANA = True  # Whether to use SANA in CANDI adapter
_C.TEST.TTA.CANDI.GATING_INIT = 0.0  # Initial value for the gating parameter in CANDI adapter
_C.TEST.TTA.CANDI.MIN_SAMPLES = 16
_C.TEST.TTA.CANDI.USE_HARD = True  # Whether to use hard samples in CANDI adapter
_C.TEST.TTA.CANDI.USE_MODERATE = True  # Whether to use moderate samples in CANDI adapter
# channel-wise gating of the input-side SANA correction (X' = X + G ⊙ ΔX)
_C.TEST.TTA.CANDI.CHANNEL_GATE = CN()
_C.TEST.TTA.CANDI.CHANNEL_GATE.ENABLED = False  # whether to gate the SANA correction per channel
_C.TEST.TTA.CANDI.CHANNEL_GATE.HIDDEN_DIM = 16  # hidden width of the shared gate MLP
_C.TEST.TTA.CANDI.CHANNEL_GATE.INPUT_DIM = 3  # drift features per channel: [D_KS, shift, slope]
_C.TEST.TTA.CANDI.CHANNEL_GATE.INIT_BIAS = 2.0  # initial gate ≈ sigmoid(INIT_BIAS) ≈ 0.88
_C.TEST.TTA.CANDI.CHANNEL_GATE.USE_KS = False  # use the whole-test-set KS statistic as a feature
_C.TEST.TTA.CANDI.CHANNEL_GATE.FEATURE_CLIP = 10.0  # clip drift features fed to the gate MLP
# per-channel KS between the FPM adaptation set and the validation set (report-only)
_C.TEST.TTA.CANDI.ADAPT_KS = CN()
_C.TEST.TTA.CANDI.ADAPT_KS.ENABLED = False  # whether to compute/save per-channel KS for each adaptation set
_C.TEST.TTA.CANDI.ADAPT_KS.D_THRESHOLD = 0.1  # KS statistic above which a channel may be flagged
_C.TEST.TTA.CANDI.ADAPT_KS.P_THRESHOLD = 0.05  # significance level used together with D_THRESHOLD
_C.TEST.TTA.CANDI.ADAPT_KS.MIN_SAMPLES = 30  # minimum valid samples per channel on both sides
_C.TEST.TTA.CANDI.ADAPT_KS.MAX_FIGURES = 4  # how many per-channel distribution figures to draw
_C.TEST.TTA.CANDI.ADAPT_KS.MAX_REPORTS = 20  # cap on the number of reported adaptation updates
_C.TEST.TTA.CANDI.ADAPT_KS.SAVE_FIGURES = True  # whether to render the comparison figures
_C.TEST.TTA.CANDI.ADAPT_KS.REFERENCE = "validation"  # reference set for the KS test: validation | train
# per-channel drift-type tracking of the FPM adaptation set (report-only)
_C.TEST.TTA.CANDI.ADAPT_DRIFT_TYPE = CN()
_C.TEST.TTA.CANDI.ADAPT_DRIFT_TYPE.ENABLED = False  # replay selected adaptation windows per channel
_C.TEST.TTA.CANDI.ADAPT_DRIFT_TYPE.MAX_REPORTS = 20  # cap on the number of reported adaptation updates
_C.TEST.TTA.CANDI.ADAPT_DRIFT_TYPE.MAX_FIGURES = 4  # how many channel trajectories to draw
_C.TEST.TTA.CANDI.ADAPT_DRIFT_TYPE.SAVE_FIGURES = True  # whether to render the trajectory figure
# KS-statistic driven distribution-aware gating modulation:  X' = X + G_base ⊙ (1 + alpha * R) ⊙ ΔX
_C.TEST.TTA.CANDI.KS_MODULATION = CN()
_C.TEST.TTA.CANDI.KS_MODULATION.ENABLED = False  # whether to modulate the SANA correction with KS drift strength
_C.TEST.TTA.CANDI.KS_MODULATION.TAU1 = 0.1  # lower KS threshold: below it the modulation is exactly 1
_C.TEST.TTA.CANDI.KS_MODULATION.TAU2 = 0.5  # upper KS threshold: above it r=1 and the modulation is 1+alpha
_C.TEST.TTA.CANDI.KS_MODULATION.ALPHA = 0.5  # strength of the drift-aware amplification
_C.TEST.TTA.CANDI.KS_MODULATION.SOURCE = "test_global"  # test_global | adaptation_set
_C.TEST.TTA.STEPS = 1  # Number of steps for TTA
_C.TEST.TTA.SOLVER = CN()
_C.TEST.TTA.SOLVER.OPTIMIZING_METHOD = 'sgd'  # sgd, Radam, sam_adam, sam_Radam, adamw
_C.TEST.TTA.SOLVER.BASE_LR = 0.0001
_C.TEST.TTA.SOLVER.WEIGHT_DECAY = 0.0001
_C.TEST.TTA.SOLVER.MOMENTUM = 0.9
_C.TEST.TTA.SOLVER.NESTEROV = True
_C.TEST.TTA.SOLVER.DAMPENING = 0.0
_C.TEST.TTA.SOLVER.GRADIENT_CLIP = True
_C.TEST.TTA.SOLVER.GRADIENT_CLIP_NORM = 0.5
# per-channel KS drift diagnostic (compute-only, never affects TTA / anomaly scores)
_C.TEST.KS = CN()
_C.TEST.KS.ENABLE = False  # whether to compute per-channel KS statistics in the test phase
_C.TEST.KS.MIN_SAMPLES = 30  # minimum valid (finite) samples per channel & side
# per-channel mean drift type identification (record-only, never affects TTA / anomaly scores)
_C.TEST.DRIFT_TYPE = CN()
_C.TEST.DRIFT_TYPE.ENABLE = False  # whether to record per-window / per-channel drift types
_C.TEST.DRIFT_TYPE.HISTORY_WINDOW = 5  # K: number of recent windows used for the trend/slope
_C.TEST.DRIFT_TYPE.DRIFT_THRESHOLD = 1.0  # tau_d: normalized deviation from reference mean
_C.TEST.DRIFT_TYPE.JUMP_THRESHOLD = 0.8  # tau_v: normalized adjacent change treated as a jump
_C.TEST.DRIFT_TYPE.SLOPE_THRESHOLD = 0.05  # tau_b: normalized slope required for gradual drift
_C.TEST.DRIFT_TYPE.PERSISTENCE_WINDOW = 2  # windows needed to confirm Abrupt / Gradual
_C.TEST.DRIFT_TYPE.STABILITY_THRESHOLD = 0.3  # tau_s: tolerance to stay at the candidate level
_C.TEST.DRIFT_TYPE.MAX_DIRECTION_FLIPS = 1  # allowed sign flips among the last K-1 increments
_C.TEST.DRIFT_TYPE.RELEASE_WINDOW = 2  # windows back inside the reference band to release a state




_C.SOLVER = CN()
_C.SOLVER.START_EPOCH = 0
_C.SOLVER.MAX_EPOCH = 30
_C.SOLVER.OPTIMIZING_METHOD = 'adam'  # sgd, Radam, sam_adam, sam_Radam, adamw
_C.SOLVER.BASE_LR = 0.0001
_C.SOLVER.WEIGHT_DECAY = 0.0001
_C.SOLVER.MOMENTUM = 0.9
_C.SOLVER.NESTEROV = True
_C.SOLVER.DAMPENING = 0.0
_C.SOLVER.LR_POLICY = 'cosine'
_C.SOLVER.COSINE_END_LR = 0.0
_C.SOLVER.COSINE_AFTER_WARMUP = True
_C.SOLVER.WARMUP_EPOCHS = 5
_C.SOLVER.WARMUP_START_LR = 0.0001
_C.SOLVER.GRADIENT_CLIP = True
_C.SOLVER.GRADIENT_CLIP_NORM = 0.5


_C.MODEL = CN()
_C.MODEL.NAME = 'MLP'  # 'TIMESNET', 'MLP'



_C.MLP = CN()
_C.MLP.Z_SIZE = 128
_C.MLP.METRIC_NAMES = ("Recon",)
_C.MLP.LOSS_NAMES = ("Recon",)



_C.SANA = CN()
_C.SANA.TYPE = "TCN_iTrans"  # TCN_iTrans, Linear
_C.SANA.d_model = 512
_C.SANA.n_heads = 8
_C.SANA.e_layers = 1
_C.SANA.d_ff = 512
_C.SANA.dropout = 0.0
_C.SANA.activation = 'gelu'
_C.SANA.output_attention = True



_C.TIMESNET = CN()
_C.TIMESNET.e_layers = 2
_C.TIMESNET.d_model = 512
_C.TIMESNET.d_ff = 512
_C.TIMESNET.enc_in = 51
_C.TIMESNET.c_out = 51
_C.TIMESNET.top_k = 3
_C.TIMESNET.anomaly_ratio = 1
_C.TIMESNET.freq = 'h'
_C.TIMESNET.dropout = 0.1
_C.TIMESNET.num_kernels = 6
_C.TIMESNET.pred_len = 0
_C.TIMESNET.embed = 'timeF'
_C.TIMESNET.METRIC_NAMES = ("Recon",)
_C.TIMESNET.LOSS_NAMES = ("Recon",)

_C.WANDB = CN()
_C.WANDB.ENABLE = False
_C.WANDB.PROJECT = 'CANDI'
_C.WANDB.NAME = ''
_C.WANDB.JOB_TYPE = ''
_C.WANDB.NOTES = ''
_C.WANDB.DIR = ''


def get_cfg_defaults():

    return _C.clone()
