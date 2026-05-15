"""
训练：读取 `config.json`；优化器由 `train.optimizer` 选择 `adam` / `adamw`；每 epoch 按 warmup + 余弦显式设置学习率。
每次**新运行**生成独立目录
`logs/runs/<主干名>_YYYYMMDD_HHMMSS/` 与 `weights/runs/<同上>/`，避免覆盖历史实验。
续训：`--resume-run <RUN_ID>`。
损失见 `losses.py`（重构项 + 可选 `physics_enabled` 相场正则）。

开训前日志输出模型参数量；结束后输出测试集最终 PSNR / SSIM / MSE。
日志每 epoch 输出 train / val / **test** loss；`visuals/test_epoch_XXXX/sample_NNNNN.png` 为**测试集全部**样本（单行 OM|Pred|GT），
间隔见 `train.vis_test_every_epochs`；末 epoch 必存。新实验会将所用 JSON **按原文件名**拷入 `logs/runs/<RUN_ID>/`。
训练过程 step 图仍为训练集 batch（`step_*.png`，每图最多 4 行）。
权重按 `train.checkpoint_every_epochs` 写入 `latest.pt`，末 epoch 必存（不必整除）。
"""
from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

import config
import dataset as ds_mod
from losses import TrainingLoss, metric_mse_batch, metric_psnr_batch, metric_ssim_batch
from model import TransUNet
from model_plus import TransUNetPlus, UNetPlus, is_transunet_plus_backbone, is_unet_plus_cnn_backbone


def _compute_lr(epoch: int, *, total_epochs: int) -> float:
    """Warmup：lr 从 0.01×lr_max 线性到 lr_max；之后余弦退火至 lr_min。"""
    lr_max = float(config.LEARNING_RATE)
    lr_min = float(config.LR_MIN)
    w = int(config.WARMUP_EPOCHS)
    if w > 0 and epoch < w:
        denom = max(w - 1, 1)
        return lr_max * (0.01 + 0.99 * (epoch / denom))
    t = epoch - w
    T = max(total_epochs - w, 1)
    prog = min(t / T, 1.0)
    return lr_min + (lr_max - lr_min) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _setup_logging(log_path: Path, *, append: bool) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    mode = "a" if append else "w"
    fh = logging.FileHandler(log_path, mode=mode, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)


def _make_loaders() -> tuple[DataLoader, DataLoader, DataLoader]:
    train_set = ds_mod.OMSEMDataset("train")
    val_set = ds_mod.OMSEMDataset("val")
    test_set = ds_mod.OMSEMDataset("test")
    gen = torch.Generator().manual_seed(config.SEED)
    train_loader = DataLoader(
        train_set,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        generator=gen,
        drop_last=len(train_set) >= config.BATCH_SIZE,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
    )
    return train_loader, val_loader, test_loader


def _build_model(device: torch.device) -> torch.nn.Module:
    if is_unet_plus_cnn_backbone():
        return UNetPlus().to(device)
    if is_transunet_plus_backbone():
        return TransUNetPlus().to(device)
    return TransUNet().to(device)


def _build_optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    params = model.parameters()
    lr = float(config.LEARNING_RATE)
    wd = float(config.WEIGHT_DECAY)
    name = config.TRAIN_OPTIMIZER
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    raise RuntimeError(f"未知 TRAIN_OPTIMIZER: {name!r}（应为 adam 或 adamw）")


def _count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _eval_test_loader_metrics(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    data_range: float,
) -> tuple[float, float, float]:
    """返回 (mean_psnr, mean_ssim, mean_mse)，在样本数上加权平均。"""
    if len(test_loader) == 0:
        return float("nan"), float("nan"), float("nan")
    model.eval()
    psnr_sum = 0.0
    ssim_sum = 0.0
    mse_sum = 0.0
    n = 0
    dr = float(data_range)
    with torch.no_grad():
        for om, sem in test_loader:
            om = om.to(device)
            sem = sem.to(device)
            pred = model(om)
            bs = sem.size(0)
            psnr_sum += metric_psnr_batch(pred, sem, dr) * bs
            ssim_sum += metric_ssim_batch(pred, sem, dr) * bs
            mse_sum += metric_mse_batch(pred, sem) * bs
            n += bs
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    return psnr_sum / n, ssim_sum / n, mse_sum / n


def _vis_single_row(om: torch.Tensor, pred: torch.Tensor, sem: torch.Tensor) -> torch.Tensor:
    """单样本 CHW，横向 OM | Pred | SEM（SEM 单通道则复制为 3 通道便于可视化）。"""
    p, g = pred, sem
    if p.size(0) == 1:
        p = p.repeat(3, 1, 1)
    if g.size(0) == 1:
        g = g.repeat(3, 1, 1)
    return torch.cat([om, p, g], dim=2)


def _save_vis(om: torch.Tensor, pred: torch.Tensor, sem: torch.Tensor, path: Path) -> None:
    b = min(om.size(0), 4)
    rows = []
    for i in range(b):
        rows.append(_vis_single_row(om[i], pred[i], sem[i]))
    grid = torch.cat(rows, dim=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, str(path))


def _save_test_set_vis(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    vis_root: Path,
    ep: int,
) -> None:
    out_dir = vis_root / f"test_epoch_{ep:04d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    n = 0
    with torch.no_grad():
        for om, sem in test_loader:
            om = om.to(device)
            sem = sem.to(device)
            pred = model(om)
            for i in range(om.size(0)):
                row = _vis_single_row(om[i].cpu(), pred[i].cpu(), sem[i].cpu())
                save_image(row, str(out_dir / f"sample_{n:05d}.png"))
                n += 1
    logging.info("测试集全量可视化: %d 张 -> %s", n, out_dir)


def train_main(
    epochs: int | None = None,
    resume_run_id: str | None = None,
    config_path: str | None = None,
) -> None:
    if config_path:
        config.load_config(config_path)

    resume = resume_run_id is not None
    if resume:
        config.attach_run(resume_run_id)
        append_log = True
    else:
        config.init_new_run(Path(config_path) if config_path else None)
        append_log = False

    if config.RUN_LOG_DIR is None or config.CHECKPOINT_PATH is None:
        raise RuntimeError("运行目录未初始化")

    _setup_logging(config.TRAIN_LOG_FILE, append=append_log)

    if resume:
        logging.info("续训 RUN_ID=%s", resume_run_id)
    else:
        logging.info(
            "新实验 RUN_ID=%s | 日志: %s | 权重: %s",
            config.RUN_ID,
            config.RUN_LOG_DIR,
            config.RUN_WEIGHTS_DIR,
        )
        if config.COPY_CONFIG_TO_RUN:
            cfg_used = Path(config_path).expanduser().resolve() if config_path else config.CONFIG_PATH.resolve()
            logging.info(
                "实验配置已保存: %s 与 %s（路径见 config_source_path.txt）",
                config.RUN_LOG_DIR / cfg_used.name,
                config.RUN_LOG_DIR / "config_snapshot.json",
            )

    config.set_seed(config.SEED)
    epochs = epochs if epochs is not None else config.NUM_EPOCHS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(
        "device=%s | backbone=%s | USE_TRANSFORMER=%s | optimizer=%s wd=%s | warmup=%s ep lr→%s",
        device,
        config.BACKBONE_NAME,
        config.USE_TRANSFORMER,
        config.TRAIN_OPTIMIZER,
        config.WEIGHT_DECAY,
        config.WARMUP_EPOCHS,
        config.LR_MIN,
    )
    if is_unet_plus_cnn_backbone():
        logging.info(
            "模型=UNetPlus（纯 CNN，无 Transformer）| features=%s | bilinear=%s",
            config.ENCODER_CHANNELS,
            config.PLUS_BILINEAR,
        )
    elif is_transunet_plus_backbone():
        logging.info(
            "模型=TransUNetPlus | features=%s | T: d_model=%s depth=%s heads=%s d_ff=%s dropout=%s bilinear=%s",
            config.ENCODER_CHANNELS,
            config.TRANSFORMER_EMBED_DIM,
            config.TRANSFORMER_DEPTH,
            config.TRANSFORMER_NUM_HEADS,
            config.TRANSFORMER_DIM_FEEDFORWARD,
            config.TRANSFORMER_DROPOUT,
            config.PLUS_BILINEAR,
        )

    train_loader, val_loader, test_loader = _make_loaders()
    if len(train_loader) == 0:
        raise RuntimeError("训练集为空，请检查 data 与 split.json")

    model = _build_model(device)
    opt = _build_optimizer(model)
    criterion = TrainingLoss(
        physics_weight=config.PHYSICS_LOSS_WEIGHT,
        lambda_l1=config.LOSS_LAMBDA_L1,
        lambda_ssim=config.LOSS_LAMBDA_SSIM,
        lambda_perceptual=config.LOSS_LAMBDA_PERCEPTUAL,
        lambda_gradient=config.LOSS_LAMBDA_GRADIENT,
        lambda_fft=config.LOSS_LAMBDA_FFT,
        data_range=config.LOSS_DATA_RANGE,
        physics_enabled=config.USE_PHYSICS_LOSS,
    ).to(device)

    logging.info(
        "损失项（λ=0 则不计算）| l1=%s ssim=%s perc=%s grad=%s fft=%s | data_range=%s | physics=%s w=%s",
        config.LOSS_LAMBDA_L1,
        config.LOSS_LAMBDA_SSIM,
        config.LOSS_LAMBDA_PERCEPTUAL,
        config.LOSS_LAMBDA_GRADIENT,
        config.LOSS_LAMBDA_FFT,
        config.LOSS_DATA_RANGE,
        config.USE_PHYSICS_LOSS,
        config.PHYSICS_LOSS_WEIGHT,
    )

    start_epoch = 0
    global_step = 0
    if resume and config.CHECKPOINT_PATH.is_file():
        state = torch.load(config.CHECKPOINT_PATH, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_epoch = int(state.get("epoch", 0))
        global_step = int(state.get("global_step", 0))
        logging.info("已从 checkpoint 恢复: epoch=%s step=%s", start_epoch, global_step)
    elif resume and not config.CHECKPOINT_PATH.is_file():
        logging.warning("指定了 --resume-run 但未找到 checkpoint: %s", config.CHECKPOINT_PATH)

    n_total, n_train = _count_parameters(model)
    logging.info(
        "模型参数量 | total=%d trainable=%d (约 %.2fM / %.2fM)",
        n_total,
        n_train,
        n_total / 1e6,
        n_train / 1e6,
    )

    config.VIS_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, epochs):
        lr_ep = _compute_lr(epoch, total_epochs=epochs)
        for pg in opt.param_groups:
            pg["lr"] = lr_ep

        t0 = time.time()
        model.train()
        running = 0.0
        n_batches = 0
        for om, sem in train_loader:
            om = om.to(device)
            sem = sem.to(device)

            opt.zero_grad(set_to_none=True)
            pred = model(om)
            loss = criterion(pred, sem, None)
            loss.backward()
            opt.step()

            running += float(loss.item())
            n_batches += 1
            global_step += 1

            if global_step % config.LOG_EVERY_STEPS == 0:
                logging.info(
                    "epoch %d step %d loss %.6f",
                    epoch + 1,
                    global_step,
                    loss.item(),
                )

            if global_step % config.VIS_EVERY_STEPS == 0:
                _save_vis(
                    om.detach().cpu(),
                    pred.detach().cpu(),
                    sem.detach().cpu(),
                    config.VIS_DIR / f"step_{global_step:06d}.png",
                )

        train_loss = running / max(n_batches, 1)

        model.eval()
        dr = config.LOSS_DATA_RANGE
        vloss = 0.0
        vn = 0
        v_psnr_sum = 0.0
        v_ssim_sum = 0.0
        v_n = 0
        with torch.no_grad():
            for om, sem in val_loader:
                om = om.to(device)
                sem = sem.to(device)
                pred = model(om)
                vloss += float(criterion(pred, sem, None).item())
                vn += 1
                bs = sem.size(0)
                v_psnr_sum += metric_psnr_batch(pred, sem, dr) * bs
                v_ssim_sum += metric_ssim_batch(pred, sem, dr) * bs
                v_n += bs
        val_loss = (vloss / vn) if vn else float("nan")
        val_psnr = (v_psnr_sum / v_n) if v_n else float("nan")
        val_ssim = (v_ssim_sum / v_n) if v_n else float("nan")

        tloss = 0.0
        tn = 0
        t_psnr_sum = 0.0
        t_ssim_sum = 0.0
        t_n = 0
        if len(test_loader) > 0:
            with torch.no_grad():
                for om, sem in test_loader:
                    om = om.to(device)
                    sem = sem.to(device)
                    pred = model(om)
                    tloss += float(criterion(pred, sem, None).item())
                    tn += 1
                    bs = sem.size(0)
                    t_psnr_sum += metric_psnr_batch(pred, sem, dr) * bs
                    t_ssim_sum += metric_ssim_batch(pred, sem, dr) * bs
                    t_n += bs
        test_loss = (tloss / tn) if tn else float("nan")
        test_psnr = (t_psnr_sum / t_n) if t_n else float("nan")
        test_ssim = (t_ssim_sum / t_n) if t_n else float("nan")

        dt = time.time() - t0
        logging.info(
            "epoch %d/%d | lr=%.2e | train_loss=%.6f val_loss=%.6f test_loss=%.6f | "
            "val_psnr=%.3f val_ssim=%.4f | test_psnr=%.3f test_ssim=%.4f | %.1fs",
            epoch + 1,
            epochs,
            lr_ep,
            train_loss,
            val_loss,
            test_loss,
            val_psnr,
            val_ssim,
            test_psnr,
            test_ssim,
            dt,
        )

        ep = epoch + 1
        if len(test_loader) > 0 and (
            ep % max(config.VIS_TEST_EVERY_EPOCHS, 1) == 0 or ep == epochs
        ):
            _save_test_set_vis(model, test_loader, device, config.VIS_DIR, ep)

        save_ckpt = ep % max(config.SAVE_CHECKPOINT_EVERY_EPOCHS, 1) == 0 or ep == epochs
        if save_ckpt:
            config.RUN_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            payload = {
                "run_id": config.RUN_ID,
                "epoch": ep,
                "global_step": global_step,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "config_json": config._RAW,
            }
            torch.save(payload, config.CHECKPOINT_PATH)
            logging.info("已保存 checkpoint: %s", config.CHECKPOINT_PATH)

    fin_psnr, fin_ssim, fin_mse = _eval_test_loader_metrics(
        model, test_loader, device, config.LOSS_DATA_RANGE
    )
    if len(test_loader) > 0:
        logging.info(
            "训练结束 | 测试集最终指标 | PSNR=%.4f SSIM=%.6f MSE=%.8f (data_range=%s)",
            fin_psnr,
            fin_ssim,
            fin_mse,
            config.LOSS_DATA_RANGE,
        )
    else:
        logging.info("训练结束 | 测试集为空，未计算最终 PSNR/SSIM/MSE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PI-TransUNet 训练")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="JSON 配置路径。默认 config.json（官方 TransUNet）；Plus 例：config.transunet_plus.json",
    )
    parser.add_argument("--epochs", type=int, default=None, help="覆盖 config 中的 num_epochs")
    parser.add_argument(
        "--resume-run",
        type=str,
        default=None,
        metavar="RUN_ID",
        help="续训：此前训练生成的目录名，如 TransUNet_20260325_163045",
    )
    args = parser.parse_args()
    train_main(epochs=args.epochs, resume_run_id=args.resume_run, config_path=args.config)
