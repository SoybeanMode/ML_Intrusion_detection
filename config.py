# config.py
from pathlib import Path

DATA_DIR = Path("data/sample")
SPLIT_SEED = 195

RF_CONFIG = {
    "n_estimators": 100,
    "max_depth": None,
    "min_samples_leaf": 1,
    "seed": 42,
}

XGB_CONFIG = {
    "n_estimators": 1000,
    "max_depth": 6,
    "learning_rate": 0.05,
    "early_stopping_rounds": 50,
    "seed": 420,
}

CNN_CONFIG = {
    "epochs": 100,
    "batch_size": 32768,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "patience": 10,
    "seed": 69,
    "conv_channels": (32, 64),
    "kernel_size": 3,
    "hidden_size": 64,
    "dropout": 0.2,
}