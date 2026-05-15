"""
将 data/SteelOM2SEM/256x256 下的 OM_*.png / SEM_* 配对导入到 om/ 与 sem/，统一文件名为 {id}_{patch}.png。

原因：dataset 只认两目录下「同名文件」；原数据为 OM_1_01.png 与 SEM_1_01.png，前缀不同无法自动配对。

SEM 为 16-bit TIFF 时：按固定 /256 转 8-bit 再存 PNG，避免逐图 min-max 改变全局灰度关系。
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

import config

PAIR_RE = re.compile(r"^OM_(\d+_\d+)\.(png|PNG|tif|tiff)$", re.IGNORECASE)


def _sem_uint16_to_u8_png(arr: np.ndarray) -> Image.Image:
    u8 = np.clip(arr.astype(np.float32) / 256.0, 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        return Image.fromarray(u8, mode="L")
    return Image.fromarray(u8[..., :3], mode="RGB")


def _load_sem_path(path: Path) -> Image.Image:
    suf = path.suffix.lower()
    if suf in (".png", ".jpg", ".jpeg"):
        # 注意：部分 SEM 存为 16-bit 灰度 PNG（PIL 模式 I;16），不能用 .convert("L")，
        # 否则会错误地变成全白；必须先按 uint16 做 /256 再转 8-bit。
        im = Image.open(path)
        arr = np.asarray(im)
        if arr.dtype == np.uint16:
            if arr.ndim == 3:
                arr = arr[..., 0]
            return _sem_uint16_to_u8_png(arr)
        if arr.dtype == np.uint8:
            if arr.ndim == 3:
                arr = arr[..., 0]
            return Image.fromarray(arr, mode="L")
        raise ValueError(f"不支持的 SEM 栅格 dtype: {path} {arr.dtype}")
    arr = tifffile.imread(path)
    if arr is None:
        raise FileNotFoundError(path)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == np.uint8:
        return Image.fromarray(arr, mode="L")
    return _sem_uint16_to_u8_png(arr)


def import_pairs(
    src_dir: Path | None = None,
    om_dir: Path | None = None,
    sem_dir: Path | None = None,
    remove_demos: bool = True,
) -> int:
    config.set_seed(config.SEED)
    root = config.DATA_ROOT
    src = src_dir or (root / "256x256")
    om_dir = om_dir or config.OM_DIR
    sem_dir = sem_dir or config.SEM_DIR

    if not src.is_dir():
        raise FileNotFoundError(f"未找到源目录: {src}")

    om_dir.mkdir(parents=True, exist_ok=True)
    sem_dir.mkdir(parents=True, exist_ok=True)

    if remove_demos:
        for d in (om_dir, sem_dir):
            for p in d.glob("demo_*"):
                p.unlink(missing_ok=True)

    n = 0
    for om_path in sorted(src.glob("OM_*")):
        m = PAIR_RE.match(om_path.name)
        if not m:
            continue
        key = m.group(1)
        out_name = f"{key}.png"

        sem_candidates = [
            src / f"SEM_{key}.tif",
            src / f"SEM_{key}.tiff",
            src / f"SEM_{key}.TIF",
            src / f"SEM_{key}.png",
        ]
        sem_path = next((p for p in sem_candidates if p.is_file()), None)
        if sem_path is None:
            print(f"[skip] 无对应 SEM: OM_{key}")
            continue

        shutil.copy2(om_path, om_dir / out_name)

        sem_im = _load_sem_path(sem_path)
        sem_im.save(sem_dir / out_name, format="PNG")
        n += 1

    split_json = config.SPLIT_JSON
    if split_json.is_file():
        split_json.unlink()
        print("已删除旧 split.json，下次运行 dataset 会按新文件列表重新划分。")

    print(f"已导入 {n} 对到 {om_dir} 与 {sem_dir}（两目录同名，例如 1_01.png）。")
    return n


if __name__ == "__main__":
    import_pairs()
