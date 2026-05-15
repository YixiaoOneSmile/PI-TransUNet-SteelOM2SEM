#!/usr/bin/env python3
"""
根据 `logs/runs/<文件夹>/evaluation/metrics_summary.json` 汇总，一次运行输出三类结果：

  1. Markdown 表（默认 evaluation_summary.md）
  2. 指标条形对比 PNG（默认 evaluation_summary.png，需 matplotlib）
  3. 测试可视化大图（默认 evaluation_summary_montage.png）：各 run 下
     `visuals/test_epoch_XXXX/sample_*.png` 为横向 OM|生成|SEM，裁开后按行拼接为
     「OM + 各模型生成 + SEM」，前 N 个样本为 N 行（需 matplotlib + opencv）

在下方修改 RUNS、LOG_ROOT、METRIC_COLUMNS、VISUAL_MONTAGE_* 即可。

用法:
  python summarize_eval_metrics.py
  python summarize_eval_metrics.py -o report.md
  python summarize_eval_metrics.py --no-figure --no-visual-montage
  python summarize_eval_metrics.py --visual-montage-epoch 200 --visual-montage-num 10

依赖: matplotlib、opencv-python-headless（见 requirements.txt）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

# ========== 在此配置：结果文件夹名（在 LOG_ROOT 下）与表格中显示名 ==========
RUNS: list[tuple[str, str]] = [
    # ("UNetPlus_20260328_011321（Unet）", "U-Net"),
    ("UNetPlus_20260328_014144（UnetFFT）", "U-Net+"),
    ("TransUNetPlus_20260328_021200（TransUnet）", "TransUNet"),
    ("TransUNetPlus_20260328_024621（TransUnetFFT）", "TransUNet+"),
    ("UNetPlus_20260328_011321（Unet)", "PINNUNet"),
    ("TransUNetPlus_20260327_220450（PINN）", "PI-TransUNet"),
]

# 含 evaluation/metrics_summary.json 的父目录；一般为项目下 logs/runs
LOG_ROOT = Path(__file__).resolve().parent / "logs" / "runs"

# 列顺序：(json 键, 表头显示名)；只输出此处列出的指标
METRIC_COLUMNS: list[tuple[str, str]] = [
    ("mean_psnr", "PSNR↑"),
    ("mean_ssim", "SSIM↑"),
    ("mean_mse", "MSE↓"),
    ("mean_lpips", "LPIPS↓"),
    ("fid", "FID↓"),
    ("mean_iou_precipitate_cv_adaptive", "析出物 IoU↑"),
]

# 大图：各 run 的 visuals/test_epoch_{epoch:04d}/ 下 sample_00000 …
VISUAL_MONTAGE_EPOCH = 200
VISUAL_MONTAGE_NUM_SAMPLES = 3
# ========================================================================


def _fmt_cell(key: str, value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and math.isnan(value):
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if key in ("mean_ssim", "mean_iou_precipitate_cv_adaptive"):
            return f"{value:.4f}"
        if key in ("mean_mse", "mean_lpips"):
            return f"{value:.6f}"
        if key in ("mean_psnr", "fid", "data_range", "envelope_percentile", "field_micrometers"):
            return f"{value:.4f}"
        return f"{value:.6f}"
    return str(value)


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_summary(run_dir: Path) -> dict:
    p = run_dir / "evaluation" / "metrics_summary.json"
    if not p.is_file():
        raise FileNotFoundError(f"未找到: {p}")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_run_rows(runs: list[tuple[str, str]], log_root: Path) -> list[tuple[str, dict]]:
    rows: list[tuple[str, dict]] = []
    for folder_name, display_name in runs:
        run_path = (log_root / folder_name).resolve()
        rows.append((display_name, _load_summary(run_path)))
    return rows


def build_markdown_table(
    rows: list[tuple[str, dict]],
    metric_columns: list[tuple[str, str]],
) -> str:
    header = ["模型"] + [h for _, h in metric_columns]
    body: list[list[str]] = []
    for display_name, data in rows:
        line = [display_name]
        for key, _ in metric_columns:
            line.append(_fmt_cell(key, data.get(key)))
        body.append(line)

    all_rows = [header] + body
    col_widths = [max(len(all_rows[i][j]) for i in range(len(all_rows))) for j in range(len(header))]

    def fmt_row(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(col_widths[i]) for i, c in enumerate(cells)) + " |"

    sep = "| " + " | ".join("-" * col_widths[i] for i in range(len(header))) + " |"
    out = [fmt_row(all_rows[0]), sep] + [fmt_row(r) for r in body]
    return "\n".join(out) + "\n"


def _configure_plot_font() -> None:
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


def save_metrics_figure(
    rows: list[tuple[str, dict]],
    metric_columns: list[tuple[str, str]],
    out_path: Path,
) -> None:
    """每个指标一行：横向条形图，便于对比各模型。"""
    _configure_plot_font()
    import matplotlib.pyplot as plt

    model_names = [r[0] for r in rows]
    n_models = len(model_names)
    n_m = len(metric_columns)
    if n_models == 0 or n_m == 0:
        return

    fig_h = max(6.0, 1.9 * n_m)
    fig, axes = plt.subplots(n_m, 1, figsize=(10, fig_h), dpi=140, sharex=False)
    if n_m == 1:
        axes = [axes]

    y_pos = np.arange(n_models)

    for j, (key, label) in enumerate(metric_columns):
        ax = axes[j]
        vals: list[float | None] = [_to_float(data.get(key)) for _, data in rows]
        arr = np.array([np.nan if v is None else v for v in vals], dtype=np.float64)
        colors = plt.cm.Blues(np.linspace(0.35, 0.85, n_models))
        bars = ax.barh(y_pos, np.ma.masked_invalid(arr), color=colors, edgecolor="0.4", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(model_names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(label, fontsize=11)
        ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        for i, (b, v) in enumerate(zip(bars, vals)):
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            w = b.get_width()
            if math.isnan(w):
                continue
            ax.text(
                w,
                b.get_y() + b.get_height() * 0.5,
                f"{v:.4g}",
                va="center",
                ha="left",
                fontsize=8,
                clip_on=True,
            )

    fig.suptitle("测试集指标对比（metrics_summary.json）", fontsize=13, y=1.01)
    fig.tight_layout()
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), format="png", bbox_inches="tight", facecolor="white", pad_inches=0.2)
    plt.close(fig)


def _split_om_gen_sem_hwc(img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _h, w, _c = img_rgb.shape
    wp = w // 3
    om = img_rgb[:, :wp].copy()
    gen = img_rgb[:, wp : 2 * wp].copy()
    sem = img_rgb[:, 2 * wp :].copy()
    return om, gen, sem


def _resize_montage_panel(panel: np.ndarray, h: int, w: int) -> np.ndarray:
    if panel.shape[0] == h and panel.shape[1] == w:
        return panel
    return cv2.resize(panel, (w, h), interpolation=cv2.INTER_AREA)


def save_visual_montage(
    runs: list[tuple[str, str]],
    log_root: Path,
    out_path: Path,
    *,
    epoch: int,
    num_samples: int,
) -> None:
    """
    各 run 的 visuals/test_epoch_{epoch}/sample_XXXXX.png（OM|生成|SEM 横向拼接）
    → 每行：OM（首 run）+ 各 run 生成段 + SEM（首 run）。
    """
    _configure_plot_font()
    import matplotlib.pyplot as plt

    run_dirs = [(log_root / folder).resolve() for folder, _ in runs]
    for p in run_dirs:
        if not p.is_dir():
            raise FileNotFoundError(f"未找到 run 目录: {p}")

    column_labels = ["OM"] + [disp for _, disp in runs] + ["SEM"]
    vis_name = f"test_epoch_{epoch:04d}"
    n_models = len(run_dirs)
    n_cols = n_models + 2

    grid: list[list[np.ndarray]] = []
    ref_h = ref_w = None

    for s in range(num_samples):
        fname = f"sample_{s:05d}.png"
        row_panels: list[np.ndarray] = []
        p0 = run_dirs[0] / "visuals" / vis_name / fname
        if not p0.is_file():
            raise FileNotFoundError(f"未找到: {p0}")
        base = cv2.imread(str(p0), cv2.IMREAD_COLOR)
        if base is None or base.size == 0:
            raise ValueError(f"无法读取: {p0}")
        base = cv2.cvtColor(base, cv2.COLOR_BGR2RGB)
        om0, _g0, sem0 = _split_om_gen_sem_hwc(base)
        ref_h, ref_w = int(om0.shape[0]), int(om0.shape[1])
        row_panels.append(om0)

        for rd in run_dirs:
            p = rd / "visuals" / vis_name / fname
            if not p.is_file():
                raise FileNotFoundError(f"未找到: {p}")
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is None or im.size == 0:
                raise ValueError(f"无法读取: {p}")
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            _om, gen, _se = _split_om_gen_sem_hwc(im)
            gen = _resize_montage_panel(gen, ref_h, ref_w)
            row_panels.append(gen)

        sem0 = _resize_montage_panel(sem0, ref_h, ref_w)
        row_panels.append(sem0)
        grid.append(row_panels)

    fig_w = max(2.0, 2.15 * n_cols)
    fig_h = max(2.0, 2.35 * num_samples)
    fig, axes = plt.subplots(num_samples, n_cols, figsize=(fig_w, fig_h), dpi=120)
    if num_samples == 1:
        axes = np.asarray(axes).reshape(1, -1)

    for r in range(num_samples):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(grid[r][c])
            ax.axis("off")
            if r == 0:
                ax.set_title(column_labels[c], fontsize=11, pad=5)

    plt.tight_layout(rect=(0.0, 0.02, 1.0, 1.0))
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), format="png", facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="汇总 metrics_summary → Markdown + 指标条形图 + 测试可视化 OM|生成×N|SEM 拼图",
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("evaluation_summary.md"), help="输出 md 路径")
    parser.add_argument(
        "--figure",
        type=Path,
        default=None,
        help="指标条形图 PNG；默认与 -o 同主文件名 .png",
    )
    parser.add_argument("--no-figure", action="store_true", help="不生成指标条形图 PNG")
    parser.add_argument(
        "--visual-montage-out",
        type=Path,
        default=None,
        help="OM+多模型生成+SEM 拼图 PNG；默认 <md主名>_montage.png",
    )
    parser.add_argument("--no-visual-montage", action="store_true", help="不生成测试可视化拼图")
    parser.add_argument("--visual-montage-epoch", type=int, default=None, help=f"默认 {VISUAL_MONTAGE_EPOCH}")
    parser.add_argument("--visual-montage-num", type=int, default=None, help=f"默认 {VISUAL_MONTAGE_NUM_SAMPLES}")
    parser.add_argument(
        "--log-root",
        type=Path,
        default=None,
        help="覆盖脚本内 LOG_ROOT（应指向 logs/runs）",
    )
    args = parser.parse_args()

    log_root = (args.log_root or LOG_ROOT).expanduser().resolve()
    if not log_root.is_dir():
        raise SystemExit(f"LOG_ROOT 不是目录: {log_root}")

    rows = load_run_rows(RUNS, log_root)

    md = build_markdown_table(rows, METRIC_COLUMNS)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")
    print(f"已写入: {args.output.resolve()}")

    if not args.no_figure:
        fig_path = args.figure if args.figure is not None else args.output.with_suffix(".png")
        try:
            save_metrics_figure(rows, METRIC_COLUMNS, fig_path)
            print(f"已写入: {fig_path.resolve()}")
        except ModuleNotFoundError as e:
            if getattr(e, "name", "") == "matplotlib" or "matplotlib" in str(e):
                print(
                    "警告: 未安装 matplotlib，已跳过指标条形图。\n"
                    "  安装: pip install matplotlib",
                    file=sys.stderr,
                )
            else:
                raise

    if not args.no_visual_montage:
        montage_path = (
            args.visual_montage_out
            if args.visual_montage_out is not None
            else args.output.with_name(args.output.stem + "_montage.png")
        )
        ep = args.visual_montage_epoch if args.visual_montage_epoch is not None else VISUAL_MONTAGE_EPOCH
        nvis = args.visual_montage_num if args.visual_montage_num is not None else VISUAL_MONTAGE_NUM_SAMPLES
        try:
            save_visual_montage(RUNS, log_root, montage_path, epoch=ep, num_samples=nvis)
            print(f"已写入: {montage_path.resolve()}")
        except ModuleNotFoundError as e:
            if getattr(e, "name", "") == "matplotlib" or "matplotlib" in str(e):
                print("警告: 未安装 matplotlib，已跳过可视化拼图。", file=sys.stderr)
            else:
                raise
        except (FileNotFoundError, ValueError) as ex:
            print(f"警告: 未生成可视化拼图（{ex}）", file=sys.stderr)


if __name__ == "__main__":
    main()
