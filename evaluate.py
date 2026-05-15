"""
测试集整体评估：PSNR / SSIM / MSE / LPIPS / FID，以及 OpenCV 自适应阈值 + 形态学开运算的析出物 IoU。
每张测试样本在 `evaluation/per_sample/` 保存 **单张** Matplotlib 图：
  纯 3×3 子图（`subplot(3,3,1..9)` 顺序），`figsize=(20,18)` + `tight_layout`；
  同目录下为每个样本另存 `sample_XXXXX_stats.txt`（生成 vs SEM 真值 析出物统计，μm）。

长宽统计在显示掩模基础上再经一次椭圆 3×3 开运算（仅统计，不改变掩模显示）；
视场默认 34.5×34.5 μm，与图像宽高像素线性对应。

用法:
  python evaluate.py --config config.transunet_plus.json \\
      --checkpoint weights/runs/<RUN_ID>/latest.pt \\
      --log-dir logs/runs/<RUN_ID> [--envelope-percentile 95] [--field-micrometers 34.5]
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import Inception_V3_Weights, inception_v3

import config
import dataset as ds_mod
from losses import metric_mse_batch, metric_psnr_batch, metric_ssim_batch
from model import TransUNet
from model_plus import TransUNetPlus, UNetPlus, is_transunet_plus_backbone, is_unet_plus_cnn_backbone


def _precipitate_mask_cv(gray_01: torch.Tensor) -> torch.Tensor:
    """
    灰度 [0,1]，(1,H,W) 或 (H,W) → (H,W) bool。
    与训练侧析出物标注一致：adaptiveThreshold(GAUSSIAN, block=25) + 椭圆 3×3 开运算 1 次；
    True 表示 adaptiveThreshold 输出中的前景（二值图中非零像素）。
    """
    dev = gray_01.device
    if gray_01.ndim == 3:
        gray_01 = gray_01[0]
    g = gray_01.detach().clamp(0.0, 1.0).cpu().numpy()
    gray = (np.clip(g, 0.0, 1.0) * 255.0).astype(np.uint8)
    if gray.size == 0:
        return torch.zeros(gray_01.shape[-2:], dtype=torch.bool, device=dev)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        25,
        0,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_np = binary > 0
    return torch.from_numpy(mask_np).to(device=dev, dtype=torch.bool)


def _binary_iou(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> float:
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"IoU 形状不一致: {pred_mask.shape} vs {gt_mask.shape}")
    p = pred_mask.bool().reshape(-1)
    g = gt_mask.bool().reshape(-1)
    inter = (p & g).sum().item()
    union = (p | g).sum().item()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter) / float(union)


def _iou_overlay_rgb(
    pred_mask: torch.Tensor,
    gt_mask: torch.Tensor,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """仅 GT=红，仅 Pred=绿，交集=黄。"""
    dev = device or pred_mask.device
    pm = pred_mask.bool().to(dev)
    gm = gt_mask.bool().to(dev)
    h, w = pm.shape[-2], pm.shape[-1]
    vis = torch.zeros(3, h, w, device=dev, dtype=torch.float32)
    inter = pm & gm
    only_p = pm & (~gm)
    only_g = gm & (~pm)
    vis[0, only_g] = 1.0
    vis[1, only_p] = 1.0
    vis[0, inter] = 1.0
    vis[1, inter] = 1.0
    return vis


def _build_model(device: torch.device) -> torch.nn.Module:
    if is_unet_plus_cnn_backbone():
        return UNetPlus().to(device)
    if is_transunet_plus_backbone():
        return TransUNetPlus().to(device)
    return TransUNet().to(device)


def _sem_gray01(sem: torch.Tensor) -> torch.Tensor:
    """(C,H,W) -> (1,H,W) [0,1]"""
    if sem.size(0) >= 1:
        return sem[0:1].clamp(0.0, 1.0)
    return sem.clamp(0.0, 1.0)


def _to_lpips_input(x01: torch.Tensor) -> torch.Tensor:
    """(1,H,W) or (3,H,W) in [0,1] -> (1,3,H,W) in [-1,1]"""
    if x01.dim() == 3 and x01.size(0) == 1:
        x01 = x01.repeat(3, 1, 1)
    return (x01.unsqueeze(0) * 2.0 - 1.0).clamp(-1.0, 1.0)


class Inception2048(nn.Module):
    """Inception v3 池化后 2048 维特征，用于 FID。"""

    def __init__(self) -> None:
        super().__init__()
        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
        net.aux_logits = False
        net.dropout = nn.Identity()
        net.fc = nn.Identity()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: N,3,299,299 ImageNet 归一化
        return self.net(x)


def _inception_preprocess(batch_01: torch.Tensor, device: torch.device) -> torch.Tensor:
    """N,1,H,W 或 N,3,H,W [0,1] -> N,3,299,299 ImageNet norm"""
    if batch_01.size(1) == 1:
        batch_01 = batch_01.repeat(1, 3, 1, 1)
    x = F.interpolate(batch_01, size=(299, 299), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def _frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    from scipy.linalg import sqrtm

    diff = mu1 - mu2
    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        eye = np.eye(sigma1.shape[0]) * eps
        covmean = sqrtm((sigma1 + eye).dot(sigma2 + eye))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    tr = np.trace(covmean)
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr)


def _collect_fid_features(
    extractor: Inception2048,
    imgs_n1hw: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    extractor.eval()
    feats: list[np.ndarray] = []
    n = imgs_n1hw.size(0)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            chunk = imgs_n1hw[i : i + batch_size].to(device)
            x = _inception_preprocess(chunk, device)
            f = extractor(x)
            feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def _mask_to_bw_rgb(mask_hw: torch.Tensor, device: torch.device) -> torch.Tensor:
    """bool (H,W) -> (3,H,W) 白=析出物，黑=背景"""
    m = mask_hw.float().to(device).clamp(0.0, 1.0)
    return m.unsqueeze(0).expand(3, -1, -1)


def _stats_binary255_from_display_mask(mask_hw: torch.Tensor) -> np.ndarray:
    """显示用二值掩模再经椭圆 3×3 开运算一次，仅用于轮廓统计 / 外接矩形 / 包络图。"""
    bin255 = (mask_hw.detach().cpu().numpy().astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(bin255, cv2.MORPH_OPEN, kernel, iterations=1)


def _df_from_binary_uint8_um(
    binary255: np.ndarray,
    field_um: float,
    img_w: int,
    img_h: int,
) -> pd.DataFrame:
    """uint8 二值图 → 每个外轮廓一行；视场 field_um×field_um μm 映射到 img_w×img_h 像素。"""
    sx = float(field_um) / float(img_w)
    sy = float(field_um) / float(img_h)
    s_len = math.sqrt(sx * sy)
    contours, _ = cv2.findContours(binary255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows: list[dict[str, float]] = []
    for cnt in contours:
        area_px = float(cv2.contourArea(cnt))
        if area_px <= 0:
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            cx = cy = 0.0
        else:
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
        diameter_px = float(math.sqrt(4.0 * area_px / math.pi))
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), angle = rect
        rw, rh = float(rw), float(rh)
        if angle < 45:
            feat_len_x, feat_wid_y = rw, rh
        else:
            feat_len_x, feat_wid_y = rh, rw
        rows.append(
            {
                "x": cx * sx,
                "y": cy * sy,
                "area": area_px * sx * sy,
                "diameter": diameter_px * s_len,
                "max_length": feat_len_x * s_len,
                "max_width": feat_wid_y * s_len,
            }
        )
    return pd.DataFrame(rows)


def _max_size_extent(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    return float(
        max(df["diameter"].max(), df["max_length"].max(), df["max_width"].max()) * 1.1
    )


def _nice_ticks(unified_max_size: float, num_ticks: int = 6) -> np.ndarray:
    if unified_max_size <= 1e-6:
        return np.array([0.0, 1.0], dtype=np.float64)
    tick_interval = unified_max_size / num_ticks
    magnitude = 10.0 ** math.floor(math.log10(tick_interval + 1e-12))
    normalized = tick_interval / magnitude
    if normalized <= 1:
        tick_interval = magnitude
    elif normalized <= 2:
        tick_interval = 2 * magnitude
    elif normalized <= 5:
        tick_interval = 5 * magnitude
    else:
        tick_interval = 10 * magnitude
    return np.arange(0.0, unified_max_size + tick_interval, tick_interval)


def _unified_axis(df_p: pd.DataFrame, df_s: pd.DataFrame) -> tuple[float, np.ndarray]:
    u = max(_max_size_extent(df_p), _max_size_extent(df_s), 1.0)
    return u, _nice_ticks(u)


def _rect_vis_hwc01(pred_1hw: torch.Tensor, stats_bin255: np.ndarray) -> np.ndarray:
    """生成图灰度底 + 绿色 minAreaRect，(H,W,3) float [0,1]。"""
    g = pred_1hw.squeeze(0).detach().cpu().numpy()
    u8 = (np.clip(g, 0.0, 1.0) * 255.0).astype(np.uint8)
    bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(stats_bin255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        if cv2.contourArea(cnt) <= 0:
            continue
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        cv2.drawContours(bgr, [box], 0, (0, 255, 0), 1)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb


def _tensor_hwc_rgb01(t: torch.Tensor) -> np.ndarray:
    """(C,H,W) 或 (H,W) → imshow 用数组；单通道复制为 RGB。"""
    x = t.detach().cpu().clamp(0, 1)
    if x.dim() == 2:
        return x.numpy()
    if x.shape[0] == 1:
        g = x[0].numpy()
        return np.stack([g, g, g], axis=-1)
    return x.permute(1, 2, 0).numpy()


def _imshow_tensor(ax, t: torch.Tensor, title: str, *, title_fs: int = 16) -> None:
    arr = _tensor_hwc_rgb01(t)
    if arr.ndim == 2:
        ax.imshow(arr, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    else:
        ax.imshow(arr, vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=title_fs)
    ax.axis("off")


def _configure_eval_matplotlib() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.titlesize"] = 16
    plt.rcParams["axes.titlepad"] = 10


def _ray_to_first_quadrant_square_edge(theta: float, umax: float) -> tuple[float, float]:
    """从原点沿极角 theta（弧度，第一象限）与方盒 [0, umax]×[0, umax] 边界的交点。"""
    c = math.cos(theta)
    s = math.sin(theta)
    if c <= 1e-15:
        return 0.0, umax
    if s <= 1e-15:
        return umax, 0.0
    t = umax / c if math.tan(theta) <= 1.0 else umax / s
    return t * c, t * s


def _draw_envelope_on_ax(
    ax,
    df: pd.DataFrame,
    unified_max: float,
    ticks: np.ndarray,
    scatter_color: str,
    percentile: float,
) -> None:
    if df.empty:
        ax.text(0.5, 0.5, "无颗粒", ha="center", va="center", transform=ax.transAxes, fontsize=10)
    else:
        dfc = df.copy()
        ax.scatter(
            dfc["max_length"],
            dfc["max_width"],
            alpha=0.72,
            c=scatter_color,
            edgecolors="white",
            s=38,
            linewidths=0.4,
            zorder=3,
        )
        dfc["distance"] = np.sqrt(dfc["max_length"] ** 2 + dfc["max_width"] ** 2)
        dfc["angle"] = np.arctan2(dfc["max_width"], dfc["max_length"]) * (180.0 / np.pi)
        cutoff = float(np.percentile(dfc["distance"], percentile))
        sub = dfc[dfc["distance"] <= cutoff]
        if len(sub) >= 1:
            rad_min = float(sub["angle"].min() * (np.pi / 180.0))
            rad_max = float(sub["angle"].max() * (np.pi / 180.0))
            xm, ym = _ray_to_first_quadrant_square_edge(rad_min, unified_max)
            xM, yM = _ray_to_first_quadrant_square_edge(rad_max, unified_max)
            ax.plot(
                [0, xm],
                [0, ym],
                color="#d62728",
                linewidth=2.2,
                alpha=0.95,
                zorder=2,
            )
            ax.plot(
                [0, xM],
                [0, yM],
                color="#d62728",
                linewidth=2.2,
                alpha=0.95,
                zorder=2,
            )
            arc_t = np.linspace(rad_min, rad_max, max(48, int((rad_max - rad_min) * 72)))
            ax.plot(
                cutoff * np.cos(arc_t),
                cutoff * np.sin(arc_t),
                color="#1f77b4",
                linewidth=3.0,
                solid_capstyle="round",
                zorder=4,
                label=f"P{percentile:.0f}% 包络",
            )
    ax.plot([0, unified_max], [0, unified_max], color="0.45", linestyle="--", linewidth=1.0, alpha=0.55, zorder=1)
    ax.set_xlim(0, unified_max)
    ax.set_ylim(0, unified_max)
    ax.set_aspect("equal", adjustable="box")
    if ticks.size > 0:
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
    ax.set_xlabel("Length (μm)", fontsize=10)
    ax.set_ylabel("Width (μm)", fontsize=10)
    ax.tick_params(axis="both", labelsize=9)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=8, loc="upper right", framealpha=0.92)
    ax.grid(True, linestyle=":", alpha=0.5)


def _fmt_stat_um(df: pd.DataFrame, col: str, fmt: str = "{:.4f}") -> str:
    if df.empty or col not in df.columns:
        return "—"
    return fmt.format(float(df[col].mean()))


def _fmt_stat_um_median(df: pd.DataFrame, col: str) -> str:
    if df.empty or col not in df.columns:
        return "—"
    return f"{float(df[col].median()):.4f}"


def _fmt_stat_um_max(df: pd.DataFrame, col: str) -> str:
    if df.empty or col not in df.columns:
        return "—"
    return f"{float(df[col].max()):.4f}"


def _precipitate_pair_stats_text(
    df_p: pd.DataFrame,
    df_s: pd.DataFrame,
    *,
    sample_index: int,
    field_micrometers: float,
    envelope_percentile: float,
    precipitate_iou: float,
) -> str:
    """生成「生成图 vs SEM 真值」析出物统计报告（UTF-8 文本）。"""
    lines: list[str] = [
        f"样本索引: {sample_index}（与 sample_{sample_index:05d}.png 对应）",
        f"视场: {field_micrometers} × {field_micrometers} μm",
        f"长–宽包络分位数: P{envelope_percentile:g}%",
        "说明: 下列统计基于统计用二值掩模（与可视化掩模相同阈值，再经一次椭圆 3×3 开运算）；单位 μm / μm²。",
        "",
        "【生成 SEM 析出物】",
        f"  颗粒数: {len(df_p)}",
        f"  平均直径 (μm): {_fmt_stat_um(df_p, 'diameter')}",
        f"  直径中位数 (μm): {_fmt_stat_um_median(df_p, 'diameter')}",
        f"  最大直径 (μm): {_fmt_stat_um_max(df_p, 'diameter')}",
        f"  平均面积 (μm²): {_fmt_stat_um(df_p, 'area')}",
        f"  平均长度 L (μm): {_fmt_stat_um(df_p, 'max_length')}",
        f"  平均宽度 W (μm): {_fmt_stat_um(df_p, 'max_width')}",
        "",
        "【SEM 真值 析出物】",
        f"  颗粒数: {len(df_s)}",
        f"  平均直径 (μm): {_fmt_stat_um(df_s, 'diameter')}",
        f"  直径中位数 (μm): {_fmt_stat_um_median(df_s, 'diameter')}",
        f"  最大直径 (μm): {_fmt_stat_um_max(df_s, 'diameter')}",
        f"  平均面积 (μm²): {_fmt_stat_um(df_s, 'area')}",
        f"  平均长度 L (μm): {_fmt_stat_um(df_s, 'max_length')}",
        f"  平均宽度 W (μm): {_fmt_stat_um(df_s, 'max_width')}",
        "",
        "【掩模对比】",
        f"  析出物 IoU（OpenCV adaptiveThreshold + 开运算，与拼图 IoU 图一致）: {precipitate_iou:.6f}",
        "",
    ]
    return "\n".join(lines)


def _save_eval_sample_figure(
    om: torch.Tensor,
    pred: torch.Tensor,
    sem: torch.Tensor,
    pred_mask: torch.Tensor,
    sem_mask: torch.Tensor,
    iou_rgb: torch.Tensor,
    out_path: Path,
    *,
    envelope_percentile: float,
    field_micrometers: float,
    sample_index: int,
    precipitate_iou: float,
    stats_txt_path: Path | None = None,
) -> None:
    """单张 PNG：3×3 与 `subplot(3,3,1..9)` 顺序一致，`tight_layout` 后保存。"""
    _configure_eval_matplotlib()
    import matplotlib.pyplot as plt

    _, H, W = om.shape
    pred3 = pred.repeat(3, 1, 1) if pred.size(0) == 1 else pred
    sem3 = sem.repeat(3, 1, 1) if sem.size(0) == 1 else sem

    pred_stats = _stats_binary255_from_display_mask(pred_mask)
    sem_stats = _stats_binary255_from_display_mask(sem_mask)
    df_p = _df_from_binary_uint8_um(pred_stats, field_micrometers, W, H)
    df_s = _df_from_binary_uint8_um(sem_stats, field_micrometers, W, H)
    unified_max, ticks = _unified_axis(df_p, df_s)

    pred_bw = _mask_to_bw_rgb(pred_mask, torch.device("cpu"))
    sem_bw = _mask_to_bw_rgb(sem_mask, torch.device("cpu"))
    rect_rgb = _rect_vis_hwc01(pred, pred_stats)

    fig, axes = plt.subplots(3, 3, figsize=(20, 18), dpi=100, facecolor="white")
    ax00, ax01, ax02 = axes[0, 0], axes[0, 1], axes[0, 2]
    ax10, ax11, ax12 = axes[1, 0], axes[1, 1], axes[1, 2]
    ax20, ax21, ax22 = axes[2, 0], axes[2, 1], axes[2, 2]

    _imshow_tensor(ax00, om, "0. OM 输入")
    _imshow_tensor(ax01, pred3, "1. 生成 SEM")
    _imshow_tensor(ax02, sem3, "2. SEM 真值")
    _imshow_tensor(ax10, iou_rgb, "3. IoU（红:仅真值 绿:仅预测 黄:重叠）")
    _imshow_tensor(ax11, pred_bw, "4. 生成图 析出物掩模")
    _imshow_tensor(ax12, sem_bw, "5. SEM 析出物掩模")
    ax20.imshow(rect_rgb, vmin=0, vmax=1, interpolation="nearest")
    ax20.set_title("6. 生成图 外接矩形")
    ax20.axis("off")

    _draw_envelope_on_ax(ax21, df_p, unified_max, ticks, "#2ca02c", envelope_percentile)
    ax21.set_title("7. 生成长×宽包络 (μm)")
    _draw_envelope_on_ax(ax22, df_s, unified_max, ticks, "#1f77b4", envelope_percentile)
    ax22.set_title("8. SEM 长×宽包络 (μm)")

    fig.tight_layout(pad=1.0, h_pad=0.9, w_pad=0.8, rect=(0.02, 0.02, 0.98, 0.98))
    fig.savefig(out_path, format="png", facecolor="white", dpi=120)
    plt.close(fig)

    if stats_txt_path is not None:
        stats_txt_path.parent.mkdir(parents=True, exist_ok=True)
        stats_txt_path.write_text(
            _precipitate_pair_stats_text(
                df_p,
                df_s,
                sample_index=sample_index,
                field_micrometers=field_micrometers,
                envelope_percentile=envelope_percentile,
                precipitate_iou=precipitate_iou,
            ),
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="测试集评估（PSNR/SSIM/MSE/LPIPS/FID/IoU + 逐样本可视化）")
    parser.add_argument("--config", type=str, required=True, help="JSON 配置路径（与训练一致）")
    parser.add_argument("--checkpoint", type=str, required=True, help="权重路径，如 weights/runs/<RUN_ID>/latest.pt")
    parser.add_argument(
        "--log-dir",
        type=str,
        required=True,
        dest="log_dir",
        help="对应训练 run 的日志目录，如 logs/runs/<RUN_ID>；结果写入其下 evaluation/",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="指标累计用 batch（逐张图仍单独存）")
    parser.add_argument(
        "--envelope-percentile",
        type=float,
        default=95.0,
        help="长–宽包络图使用的距离分位数 P%%（与显微分析工具一致，默认 95）",
    )
    parser.add_argument(
        "--field-micrometers",
        type=float,
        default=34.5,
        help="图像视场边长（μm），默认 34.5；与像素宽/高线性对应用于微米标尺",
    )
    args = parser.parse_args()

    config.load_config(args.config)

    log_dir = Path(args.log_dir).expanduser().resolve()
    eval_root = log_dir / "evaluation"
    per_sample_dir = eval_root / "per_sample"
    eval_root.mkdir(parents=True, exist_ok=True)
    per_sample_dir.mkdir(parents=True, exist_ok=True)

    log_file = eval_root / f"evaluate_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )

    try:
        import lpips  # type: ignore
    except ImportError as e:
        logging.error("需要安装 lpips: pip install lpips")
        raise SystemExit(1) from e

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"未找到权重: {ckpt_path}")

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = _build_model(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()

    test_set = ds_mod.OMSEMDataset("test")
    if len(test_set) == 0:
        raise RuntimeError("测试集为空，请检查 split.json")

    loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
    )
    dr = float(config.LOSS_DATA_RANGE)

    lpips_fn = lpips.LPIPS(net="alex").to(device)
    lpips_fn.eval()

    inception = Inception2048().to(device)
    inception.eval()

    psnr_sum = ssim_sum = mse_sum = lpips_sum = iou_sum = 0.0
    n_samples = 0

    preds_for_fid: list[torch.Tensor] = []
    reals_for_fid: list[torch.Tensor] = []

    global_idx = 0
    config.set_seed(config.SEED)

    with torch.no_grad():
        for om_b, sem_b in loader:
            om_b = om_b.to(device)
            sem_b = sem_b.to(device)
            pred_b = model(om_b)
            bs = om_b.size(0)

            psnr_sum += metric_psnr_batch(pred_b, sem_b, dr) * bs
            ssim_sum += metric_ssim_batch(pred_b, sem_b, dr) * bs
            mse_sum += metric_mse_batch(pred_b, sem_b) * bs

            for i in range(bs):
                om = om_b[i].cpu()
                pred = pred_b[i].cpu()
                sem = sem_b[i].cpu()
                pred_g = pred
                sem_g = _sem_gray01(sem)

                pm = _precipitate_mask_cv(pred_g)
                sm = _precipitate_mask_cv(sem_g)
                iou = _binary_iou(pm, sm)
                iou_sum += iou

                lp = lpips_fn(
                    _to_lpips_input(pred_g).to(device),
                    _to_lpips_input(sem_g).to(device),
                ).item()
                lpips_sum += lp

                iou_vis = _iou_overlay_rgb(pm, sm, device=torch.device("cpu"))

                _save_eval_sample_figure(
                    om,
                    pred,
                    sem,
                    pm,
                    sm,
                    iou_vis,
                    per_sample_dir / f"sample_{global_idx:05d}.png",
                    envelope_percentile=float(args.envelope_percentile),
                    field_micrometers=float(args.field_micrometers),
                    sample_index=global_idx,
                    precipitate_iou=iou,
                    stats_txt_path=per_sample_dir / f"sample_{global_idx:05d}_stats.txt",
                )

                preds_for_fid.append(pred_g.detach().cpu())
                reals_for_fid.append(sem_g.detach().cpu())
                global_idx += 1

            n_samples += bs

    mean_psnr = psnr_sum / n_samples
    mean_ssim = ssim_sum / n_samples
    mean_mse = mse_sum / n_samples
    mean_lpips = lpips_sum / n_samples
    mean_iou = iou_sum / n_samples

    # 每张是 (1,H,W)，沿 batch 拼接会变成 (N,H,W)，缺通道维；FID 需要 (N,1,H,W)
    pred_stack = torch.cat(preds_for_fid, dim=0).unsqueeze(1)
    real_stack = torch.cat(reals_for_fid, dim=0).unsqueeze(1)
    fid_val = float("nan")
    if n_samples >= 2:
        f_pred = _collect_fid_features(inception, pred_stack, device)
        f_real = _collect_fid_features(inception, real_stack, device)
        mu1 = f_pred.mean(axis=0)
        mu2 = f_real.mean(axis=0)
        sigma1 = np.cov(f_pred, rowvar=False)
        sigma2 = np.cov(f_real, rowvar=False)
        d = sigma1.shape[0]
        ridge = max(1e-6, 1e-3 * (d / max(n_samples, 1)))
        rid = np.eye(d) * ridge
        try:
            fid_val = _frechet_distance(mu1, sigma1 + rid, mu2, sigma2 + rid)
        except Exception as ex:
            logging.warning("FID 计算失败（小样本时协方差常病态）: %s", ex)
            fid_val = float("nan")
        if n_samples < 100:
            logging.warning("FID 在样本数=%d 时仅作参考（通常建议 ≥100 张）", n_samples)
    else:
        logging.warning("测试样本少于 2，跳过 FID")

    summary = {
        "n_test": n_samples,
        "mean_psnr": mean_psnr,
        "mean_ssim": mean_ssim,
        "mean_mse": mean_mse,
        "mean_lpips": mean_lpips,
        "fid": None if (isinstance(fid_val, float) and math.isnan(fid_val)) else fid_val,
        "mean_iou_precipitate_cv_adaptive": mean_iou,
        "checkpoint": str(ckpt_path),
        "config": str(Path(args.config).resolve()),
        "log_dir": str(log_dir),
        "data_range": dr,
        "envelope_percentile": float(args.envelope_percentile),
        "field_micrometers": float(args.field_micrometers),
    }
    summary_path = eval_root / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logging.info("测试集样本数: %d", n_samples)
    logging.info("mean PSNR: %.6f | mean SSIM: %.6f | mean MSE: %.8f", mean_psnr, mean_ssim, mean_mse)
    logging.info(
        "mean LPIPS: %.6f | FID: %.6f | mean IoU (cv2 adaptiveThreshold+open 析出物): %.6f",
        mean_lpips,
        fid_val,
        mean_iou,
    )
    logging.info("已写 metrics: %s", summary_path)
    logging.info("逐样本图与统计: %s（*.png + *_stats.txt）", per_sample_dir)


if __name__ == "__main__":
    main()
