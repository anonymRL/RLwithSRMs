from dataclasses import dataclass
import torch


@dataclass
class Global_Learning_Config:
    With_Visualizer = False
    USE_EPOCH_STEPS_DEGENERATION = False
    MAX_EPOCH_STEPS = 10000
    MIN_EPOCH_STEPS = 200
    PERFORMANCE_METRIC_MAX_STEPS = 500
    PERFORMANCE_METRIC_NUMBER_OF_RUNS = 20
    PERFORMANCE_METRIC_EPSILON = 0.0


@dataclass
class Tabular_Methods_Learning_Config(Global_Learning_Config):
    EPSILON = 0.9
    EPSILON_DECAY = 0.99
    GAMMA = 0.95
    LEARNING_RATE = 0.9
    LEARNING_RATE_DECAY = 0.99
    Q_INIT = 1.0
    LOG_FREQUENCY = 5000
    FREQUENCY_SAVE_MODEL_PARAMS = 20000

@dataclass
class Deep_Methods_Learning_Config(Global_Learning_Config):
    BATCH_SIZE = 64
    EPSILON = 0.8
    EPSILON_DECAY = 0.995
    FREQUENCY_UPDATE_TARGET_NETWORK = 1000
    GAMMA = 0.9
    LEARNING_RATE = 1e-3
    REPLAY_MEMORY_SIZE = 20000
    SAMPLES_PER_UPDATE = 1
    LOG_FREQUENCY = 10000
    FREQUENCY_SAVE_MODEL_PARAMS = 500000
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

@dataclass
class Q_Learning_Config(Tabular_Methods_Learning_Config):
    NUMBER_OF_EPOCHS = 1000


@dataclass
class QRM_Learning_Config(Tabular_Methods_Learning_Config):
    NUMBER_OF_EPOCHS = 1000

@dataclass
class QSRM_Learning_Config(Tabular_Methods_Learning_Config):
    NUMBER_OF_EPOCHS = 1000


@dataclass
class DQSRM_Learning_Config(Deep_Methods_Learning_Config):
    NUMBER_OF_EPOCHS = 2000

@dataclass
class DQRM_Learning_Config(Deep_Methods_Learning_Config):
    NUMBER_OF_EPOCHS = 2000

@dataclass
class DQN_Learning_Config(Deep_Methods_Learning_Config):
    NUMBER_OF_EPOCHS = 2000

@dataclass
class LSRM_FT_Deep_Learning_Config():
    NUMBER_OF_EPOCHS = 5000
    NUMBER_OF_ADDITIONAL_EPOCHS = 2000
    EPISODE_TRUNCATION_LIMIT = 500

@dataclass
class LSRM_GF_Deep_Learning_Config():
    NUMBER_OF_EPOCHS = 5000
    NUMBER_OF_ADDITIONAL_EPOCHS = 2000
    EPISODE_TRUNCATION_LIMIT = 500

@dataclass
class LSRM_FT_Tabular_Learning_Config():
    NUMBER_OF_EPOCHS = 1500
    NUMBER_OF_ADDITIONAL_EPOCHS = 500
    EPISODE_TRUNCATION_LIMIT = 500

@dataclass
class LSRM_GF_Tabular_Learning_Config():
    NUMBER_OF_EPOCHS = 1500
    NUMBER_OF_ADDITIONAL_EPOCHS = 500
    EPISODE_TRUNCATION_LIMIT = 500