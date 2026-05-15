"""
OM–SEM 配对数据集：16-bit TIFF 全局缩放（禁止逐图 min-max）、split.json 固定划分。
训练集：可选 `train_augment_repeats`（默认见 config），每张图对应若干组**相同几何变换**的 OM+SEM（翻转/旋转），
索引展开为 len(train_files) * repeats；验证/测试不做增强。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Tuple

import numpy as np
import tifffile
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image

import config

SplitName = Literal["train", "val", "test"]


def _paired_geom_augment(om_pil: Image.Image, sem_pil: Image.Image, variant: int) -> tuple[Image.Image, Image.Image]:
    """对 OM（RGB）与 SEM（L）施加相同几何变换。variant 0=原图，1=左右翻，2=上下翻，3=旋转90°，4=旋转180°。"""
    if variant == 0:
        return om_pil, sem_pil
    if variant == 1:
        return om_pil.transpose(Image.FLIP_LEFT_RIGHT), sem_pil.transpose(Image.FLIP_LEFT_RIGHT)
    if variant == 2:
        return om_pil.transpose(Image.FLIP_TOP_BOTTOM), sem_pil.transpose(Image.FLIP_TOP_BOTTOM)
    if variant == 3:
        return om_pil.rotate(90, expand=False), sem_pil.rotate(90, expand=False)
    if variant == 4:
        return om_pil.rotate(180, expand=False), sem_pil.rotate(180, expand=False)
    raise ValueError(f"variant must be 0..4, got {variant}")


def global_uint8_from_uint16(img_u16: np.ndarray) -> np.ndarray:
    """
    16-bit → 8-bit：固定 /256，禁止逐图 min-max（见 PROMPT / PLAN）。
    """
    return np.clip(img_u16.astype(np.float32) / 256.0, 0, 255).astype(np.uint8)


def to_uint8_image(arr: np.ndarray) -> np.ndarray:
    """将读入的数组转为 uint8；已为 uint8 则原样返回。"""
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return global_uint8_from_uint16(arr)
    raise ValueError(f"Unsupported dtype for global scaling: {arr.dtype}")


_RASTER_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})


def _load_om_array(path: Path) -> np.ndarray:
    suf = path.suffix.lower()
    if suf in _RASTER_SUFFIXES:
        im = Image.open(path).convert("RGB")
        return np.asarray(im)
    arr = tifffile.imread(path)
    if arr is None:
        raise FileNotFoundError(path)
    if arr.ndim == 2:
        u8 = to_uint8_image(arr)
        return np.stack([u8, u8, u8], axis=-1)
    if arr.ndim == 3:
        c = arr.shape[-1]
        if c >= 3:
            return to_uint8_image(arr[..., :3])
        if c == 1:
            u8 = to_uint8_image(arr[..., 0])
            return np.stack([u8, u8, u8], axis=-1)
    raise ValueError(f"Unexpected OM array shape: {arr.shape}")


def _load_sem_array(path: Path) -> np.ndarray:
    suf = path.suffix.lower()
    if suf in _RASTER_SUFFIXES:
        im = Image.open(path)
        arr = np.asarray(im)
        # 16-bit 灰度 PNG（I;16）：禁止 PIL 直接 convert("L")，否则会饱和成全白
        if arr.dtype == np.uint16:
            if arr.ndim == 3:
                arr = arr[..., 0]
            return to_uint8_image(arr)
        if arr.dtype == np.uint8:
            if arr.ndim == 3:
                arr = arr[..., 0]
            return arr
        raise ValueError(f"Unsupported SEM raster dtype: {path} {arr.dtype}")
    arr = tifffile.imread(path)
    if arr is None:
        raise FileNotFoundError(path)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Unexpected SEM array shape: {arr.shape}")
    return to_uint8_image(arr)


def discover_pair_filenames(om_dir: Path, sem_dir: Path) -> list[str]:
    """两目录下同名文件（含扩展名）即一对；返回排序后的文件名列表。"""
    if not om_dir.is_dir() or not sem_dir.is_dir():
        return []
    om_names = {p.name for p in om_dir.iterdir() if p.is_file()}
    sem_names = {p.name for p in sem_dir.iterdir() if p.is_file()}
    paired = sorted(om_names & sem_names)
    return paired


def build_or_load_split(
    pair_filenames: list[str],
    split_json: Path,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[str]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must be 1.0")

    if split_json.is_file():
        with open(split_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        splits = data.get("splits", {})
        for k in ("train", "val", "test"):
            if k not in splits:
                raise KeyError(f"split.json missing splits[{k}]")
        # 可选：校验文件名集合与磁盘一致
        disk = set(pair_filenames)
        for k in ("train", "val", "test"):
            for name in splits[k]:
                if name not in disk:
                    raise ValueError(f"{name} in split.json but not in paired files on disk")
        return splits

    n = len(pair_filenames)
    if n == 0:
        return {"train": [], "val": [], "test": []}

    rng = np.random.RandomState(seed)
    order = rng.permutation(n).tolist()
    shuffled = [pair_filenames[i] for i in order]

    # 使用 round 避免小样本时 int() 导致 val 恒为 0（例如 n=8 时 8*0.1=0）
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    n_test = n - n_train - n_val
    if n_test < 0:
        raise RuntimeError("invalid split sizes")

    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]

    payload: dict[str, Any] = {
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "splits": {"train": train, "val": val, "test": test},
    }
    split_json.parent.mkdir(parents=True, exist_ok=True)
    with open(split_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return payload["splits"]


class OMSEMDataset(Dataset):
    """配对 OM（RGB）与 SEM（灰度或重复成多通道由 config.SEM_CHANNELS 决定）。"""

    def __init__(
        self,
        split: SplitName,
        *,
        om_dir: Path | None = None,
        sem_dir: Path | None = None,
        split_json: Path | None = None,
        image_size: Tuple[int, int] | None = None,
        seed: int | None = None,
    ) -> None:
        self.om_dir = om_dir or config.OM_DIR
        self.sem_dir = sem_dir or config.SEM_DIR
        self.split_json = split_json or config.SPLIT_JSON
        h = image_size[0] if image_size else config.IMAGE_HEIGHT
        w = image_size[1] if image_size else config.IMAGE_WIDTH
        self._size = (h, w)

        pairs = discover_pair_filenames(self.om_dir, self.sem_dir)
        sd = seed if seed is not None else config.SEED
        splits = build_or_load_split(
            pairs,
            self.split_json,
            sd,
            config.TRAIN_RATIO,
            config.VAL_RATIO,
            config.TEST_RATIO,
        )
        self._files: list[str] = splits[split]
        self._aug_repeats = config.TRAIN_AUG_REPEATS if split == "train" else 1
        if self._aug_repeats > 5:
            raise ValueError("train_augment_repeats 最大为 5（原图 + 4 种几何变体）")
        if self._aug_repeats < 1:
            raise ValueError("train_augment_repeats 至少为 1")
        self._tfm = transforms.Compose(
            [
                transforms.Resize(self._size, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self._files) * self._aug_repeats

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        n_files = len(self._files)
        if n_files == 0:
            raise IndexError("empty dataset")
        fi = idx // self._aug_repeats
        variant = idx % self._aug_repeats
        name = self._files[fi]
        om_arr = _load_om_array(self.om_dir / name)
        sem_u8 = _load_sem_array(self.sem_dir / name)

        om_pil = Image.fromarray(om_arr, mode="RGB")
        sem_pil = Image.fromarray(sem_u8, mode="L")
        if self._aug_repeats > 1:
            om_pil, sem_pil = _paired_geom_augment(om_pil, sem_pil, variant)

        om_t = self._tfm(om_pil)
        sem_t = self._tfm(sem_pil)

        if config.SEM_CHANNELS == 3:
            sem_t = sem_t.repeat(3, 1, 1)
        elif config.SEM_CHANNELS != 1:
            raise ValueError("config.SEM_CHANNELS must be 1 or 3")

        return om_t, sem_t


def _write_demo_tiffs(om_dir: Path, sem_dir: Path, n: int, seed: int) -> None:
    """生成少量合成 TIFF（SEM 为 16-bit，OM 为 8-bit RGB），仅用于无真实数据时的可运行性验证。"""
    rng = np.random.RandomState(seed)
    om_dir.mkdir(parents=True, exist_ok=True)
    sem_dir.mkdir(parents=True, exist_ok=True)
    h, w = config.IMAGE_HEIGHT, config.IMAGE_WIDTH
    for i in range(n):
        # SEM：16-bit 灰度，模拟较亮背景 + 暗晶界
        base = rng.randint(2000, 8000, size=(h, w), dtype=np.uint16)
        noise = rng.randint(0, 500, size=(h, w), dtype=np.uint16)
        yy, xx = np.ogrid[:h, :w]
        cx, cy = rng.randint(w // 4, 3 * w // 4), rng.randint(h // 4, 3 * h // 4)
        r = rng.randint(min(h, w) // 8, min(h, w) // 4)
        dist = (xx - cx) ** 2 + (yy - cy) ** 2
        grain = np.where(dist < r * r, rng.randint(10000, 20000), 0).astype(np.uint16)
        sem16 = np.clip(base.astype(np.uint32) + noise.astype(np.uint32) + grain, 0, 65535).astype(
            np.uint16
        )
        fname = f"demo_{i:03d}.tif"
        tifffile.imwrite(sem_dir / fname, sem16)

        om_u8 = rng.randint(0, 256, size=(h, w, 3), dtype=np.uint8)
        tifffile.imwrite(om_dir / fname, om_u8)


def _sanity_check_image(om: torch.Tensor, sem: torch.Tensor, out_path: Path) -> None:
    """将若干 OM|SEM 横向拼接并纵向堆叠，保存为一张 PNG。"""
    b = om.size(0)
    rows = []
    for i in range(b):
        s = sem[i]
        if s.size(0) == 1:
            s_vis = s.repeat(3, 1, 1)
        else:
            s_vis = s
        row = torch.cat([om[i], s_vis], dim=2)
        rows.append(row)
    grid = torch.cat(rows, dim=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, str(out_path))


if __name__ == "__main__":
    config.set_seed(config.SEED)

    pairs = discover_pair_filenames(config.OM_DIR, config.SEM_DIR)
    if not pairs:
        print("未找到配对 OM/SEM 文件，正在写入 demo TIFF 到 data/SteelOM2SEM/om 与 sem …")
        _write_demo_tiffs(config.OM_DIR, config.SEM_DIR, n=8, seed=config.SEED)
        pairs = discover_pair_filenames(config.OM_DIR, config.SEM_DIR)

    build_or_load_split(
        pairs,
        config.SPLIT_JSON,
        config.SEED,
        config.TRAIN_RATIO,
        config.VAL_RATIO,
        config.TEST_RATIO,
    )

    ds = OMSEMDataset("train")
    print("Train 样本数:", len(ds))
    if len(ds) == 0:
        raise RuntimeError("数据集为空，请检查 OM/SEM 目录与 split.json")

    loader = DataLoader(
        ds,
        batch_size=min(config.BATCH_SIZE, len(ds)),
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        generator=torch.Generator().manual_seed(config.SEED),
    )
    om_b, sem_b = next(iter(loader))
    print("OM batch:", tuple(om_b.shape), "SEM batch:", tuple(sem_b.shape))

    out = config.PROJECT_ROOT / "dataset_sanity_check.png"
    _sanity_check_image(om_b, sem_b, out)
    print("已保存:", out)
