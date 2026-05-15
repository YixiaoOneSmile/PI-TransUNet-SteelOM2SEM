"""
超参以 `config.json` 为准；导入时 `load_config()` 展开为模块级变量。运行目录由 `init_new_run` / `attach_run` 设置。
"""
from __future__ import annotations

import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT: Path = Path(__file__).resolve().parent
CONFIG_PATH: Path = PROJECT_ROOT / "config.json"

_RAW: dict[str, Any] = {}

SEED: int
DATA_ROOT: Path
OM_DIR: Path
SEM_DIR: Path
SPLIT_JSON: Path
TRAIN_RATIO: float
VAL_RATIO: float
TEST_RATIO: float
IMAGE_HEIGHT: int
IMAGE_WIDTH: int
OM_CHANNELS: int
SEM_CHANNELS: int
BATCH_SIZE: int
NUM_WORKERS: int
TRAIN_AUG_REPEATS: int

BACKBONE_NAME: str
USE_TRANSFORMER: bool
ENCODER_CHANNELS: list[int]
DECODER_CHANNELS: list[int]
TRANSFORMER_EMBED_DIM: int
TRANSFORMER_DEPTH: int
TRANSFORMER_NUM_HEADS: int
TRANSFORMER_MLP_RATIO: int
TRANSFORMER_DROPOUT: float
TRANSFORMER_DIM_FEEDFORWARD: int
PLUS_BILINEAR: bool
MODEL_BASE_CHANNELS: int

USE_PHYSICS_LOSS: bool
PHYSICS_LOSS_WEIGHT: float
LOSS_LAMBDA_L1: float
LOSS_LAMBDA_SSIM: float
LOSS_LAMBDA_PERCEPTUAL: float
LOSS_LAMBDA_GRADIENT: float
LOSS_LAMBDA_FFT: float
LOSS_DATA_RANGE: float

NUM_EPOCHS: int
LEARNING_RATE: float
WEIGHT_DECAY: float
WARMUP_EPOCHS: int
LR_MIN: float
LOG_EVERY_STEPS: int
VIS_EVERY_STEPS: int
VIS_TEST_EVERY_EPOCHS: int
SAVE_CHECKPOINT_EVERY_EPOCHS: int
TRAIN_OPTIMIZER: str

WEIGHTS_ROOT: Path
LOGS_ROOT: Path
CHECKPOINT_FILENAME: str
COPY_CONFIG_TO_RUN: bool

RUN_ID: str | None = None
RUN_LOG_DIR: Path | None = None
RUN_WEIGHTS_DIR: Path | None = None
TRAIN_LOG_FILE: Path | None = None
VIS_DIR: Path | None = None
CHECKPOINT_PATH: Path | None = None


def _state_from_raw(raw: dict[str, Any]) -> dict[str, Any]:
    pr = raw["project"]
    d = raw["data"]
    m = raw["model"]
    tr = m["transformer"]
    lf = raw["loss"]
    tn = raw["train"]
    rn = raw["run"]

    root_rel = str(d["root"]).replace("\\", "/").strip("/")
    data_root = PROJECT_ROOT / root_rel
    enc = [int(x) for x in m["encoder_channels"]]
    tr_embed = int(tr["embed_dim"])
    tr_mlp = int(tr["mlp_ratio"])
    dff_raw = tr.get("dim_feedforward")
    dim_ff = int(dff_raw) if dff_raw is not None else tr_embed * tr_mlp

    opt_raw = str(tn.get("optimizer", "adamw")).lower().strip().replace("-", "_")
    if opt_raw in ("adamw", "adam_w"):
        optimizer_name = "adamw"
    elif opt_raw == "adam":
        optimizer_name = "adam"
    else:
        raise ValueError(
            f'train.optimizer 须为 "adam" 或 "adamw"，当前: {tn.get("optimizer", "")!r}'
        )

    return {
        "SEED": int(pr["seed"]),
        "DATA_ROOT": data_root,
        "OM_DIR": data_root / "om",
        "SEM_DIR": data_root / "sem",
        "SPLIT_JSON": data_root / "split.json",
        "TRAIN_RATIO": float(d["train_ratio"]),
        "VAL_RATIO": float(d["val_ratio"]),
        "TEST_RATIO": float(d["test_ratio"]),
        "IMAGE_HEIGHT": int(d["image_height"]),
        "IMAGE_WIDTH": int(d["image_width"]),
        "OM_CHANNELS": int(d["om_channels"]),
        "SEM_CHANNELS": int(d["sem_channels"]),
        "BATCH_SIZE": int(d["batch_size"]),
        "NUM_WORKERS": int(d["num_workers"]),
        "TRAIN_AUG_REPEATS": max(1, int(d.get("train_augment_repeats", 1))),
        "BACKBONE_NAME": str(m["backbone"]),
        "USE_TRANSFORMER": bool(m["use_transformer"]),
        "ENCODER_CHANNELS": enc,
        "DECODER_CHANNELS": [int(x) for x in m["decoder_channels"]],
        "TRANSFORMER_EMBED_DIM": tr_embed,
        "TRANSFORMER_DEPTH": int(tr["depth"]),
        "TRANSFORMER_NUM_HEADS": int(tr["num_heads"]),
        "TRANSFORMER_MLP_RATIO": tr_mlp,
        "TRANSFORMER_DROPOUT": float(tr.get("dropout", 0.1)),
        "TRANSFORMER_DIM_FEEDFORWARD": dim_ff,
        "PLUS_BILINEAR": bool(m.get("bilinear", True)),
        "MODEL_BASE_CHANNELS": enc[0],
        "USE_PHYSICS_LOSS": bool(lf["physics_enabled"]),
        "PHYSICS_LOSS_WEIGHT": float(lf["physics_weight"]),
        "LOSS_LAMBDA_L1": float(lf.get("lambda_l1", 0.0)),
        "LOSS_LAMBDA_SSIM": float(lf.get("lambda_ssim", 0.0)),
        "LOSS_LAMBDA_PERCEPTUAL": float(lf.get("lambda_perceptual", 0.0)),
        "LOSS_LAMBDA_GRADIENT": float(lf.get("lambda_gradient", 0.0)),
        "LOSS_LAMBDA_FFT": float(lf.get("lambda_fft", 0.0)),
        "LOSS_DATA_RANGE": float(lf["data_range"]),
        "NUM_EPOCHS": int(tn["num_epochs"]),
        "LEARNING_RATE": float(tn["learning_rate"]),
        "WEIGHT_DECAY": float(tn["weight_decay"]),
        "WARMUP_EPOCHS": max(0, int(tn.get("warmup_epochs", 0))),
        "LR_MIN": float(tn.get("lr_min", 1e-6)),
        "LOG_EVERY_STEPS": int(tn["log_every_steps"]),
        "VIS_EVERY_STEPS": int(tn["vis_every_steps"]),
        "VIS_TEST_EVERY_EPOCHS": int(tn["vis_test_every_epochs"]),
        "SAVE_CHECKPOINT_EVERY_EPOCHS": int(tn["checkpoint_every_epochs"]),
        "TRAIN_OPTIMIZER": optimizer_name,
        "WEIGHTS_ROOT": PROJECT_ROOT / str(rn["weights_root"]).replace("\\", "/").strip("/"),
        "LOGS_ROOT": PROJECT_ROOT / str(rn["logs_root"]).replace("\\", "/").strip("/"),
        "CHECKPOINT_FILENAME": str(rn["checkpoint_filename"]),
        "COPY_CONFIG_TO_RUN": bool(rn["copy_config_to_run"]),
    }


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else CONFIG_PATH
    if not p.is_file():
        raise FileNotFoundError(f"未找到配置文件: {p}（可复制同目录下 config.json 模板）")
    with open(p, "r", encoding="utf-8") as f:
        raw = json.load(f)

    global _RAW
    _RAW = raw
    g = globals()
    for key, val in _state_from_raw(raw).items():
        g[key] = val
    return raw


def _backbone_tag() -> str:
    name = BACKBONE_NAME.replace(" ", "_")
    if "plus" in name.lower():
        return name
    if not USE_TRANSFORMER:
        return "UNet"
    return name


def make_run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{_backbone_tag()}_{ts}"


def init_new_run(config_src: Path | None = None) -> str:
    global RUN_ID, RUN_LOG_DIR, RUN_WEIGHTS_DIR, TRAIN_LOG_FILE, VIS_DIR, CHECKPOINT_PATH
    rid = make_run_id()
    RUN_ID = rid
    RUN_LOG_DIR = LOGS_ROOT / rid
    RUN_WEIGHTS_DIR = WEIGHTS_ROOT / rid
    TRAIN_LOG_FILE = RUN_LOG_DIR / "train.log"
    VIS_DIR = RUN_LOG_DIR / "visuals"
    CHECKPOINT_PATH = RUN_WEIGHTS_DIR / CHECKPOINT_FILENAME
    RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    RUN_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    if COPY_CONFIG_TO_RUN:
        src = Path(config_src).expanduser() if config_src else CONFIG_PATH
        src = src.resolve()
        if src.is_file():
            import shutil

            shutil.copy2(src, RUN_LOG_DIR / "config_snapshot.json")
            shutil.copy2(src, RUN_LOG_DIR / src.name)
            (RUN_LOG_DIR / "config_source_path.txt").write_text(str(src) + "\n", encoding="utf-8")
    return rid


def attach_run(run_id: str) -> None:
    global RUN_ID, RUN_LOG_DIR, RUN_WEIGHTS_DIR, TRAIN_LOG_FILE, VIS_DIR, CHECKPOINT_PATH
    RUN_ID = run_id
    RUN_LOG_DIR = LOGS_ROOT / run_id
    RUN_WEIGHTS_DIR = WEIGHTS_ROOT / run_id
    TRAIN_LOG_FILE = RUN_LOG_DIR / "train.log"
    VIS_DIR = RUN_LOG_DIR / "visuals"
    CHECKPOINT_PATH = RUN_WEIGHTS_DIR / CHECKPOINT_FILENAME


def set_seed(seed: int | None = None) -> None:
    s = SEED if seed is None else int(seed)
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


load_config()


if __name__ == "__main__":
    print("CONFIG_PATH:", CONFIG_PATH)
    print("RUN_ID (unset until train):", RUN_ID)
    print("BACKBONE:", BACKBONE_NAME, "| transformer:", USE_TRANSFORMER)
    print(
        "LOSS λ: l1", LOSS_LAMBDA_L1,
        "| ssim", LOSS_LAMBDA_SSIM,
        "| perc", LOSS_LAMBDA_PERCEPTUAL,
        "| grad", LOSS_LAMBDA_GRADIENT,
        "| fft", LOSS_LAMBDA_FFT,
        "| range", LOSS_DATA_RANGE,
    )
    print(
        "train: epochs", NUM_EPOCHS,
        "| opt", TRAIN_OPTIMIZER,
        "| lr", LEARNING_RATE, "| wd", WEIGHT_DECAY,
        "| warmup", WARMUP_EPOCHS, "| lr_min", LR_MIN,
        "| aug_repeats", TRAIN_AUG_REPEATS,
    )
    print("ENCODER_CHANNELS:", ENCODER_CHANNELS)
    print("DECODER_CHANNELS:", DECODER_CHANNELS)
