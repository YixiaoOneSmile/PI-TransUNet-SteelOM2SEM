# PI-TransUNet for OM-to-SEM Metallographic Image Translation

This repository contains the reproducibility package for the SteelOM2SEM experiments described in the paper:

**A Physics-Informed TransUNet for Optical-to-SEM Metallographic Image Translation**

The goal is to translate low-cost optical microscopy (OM) images of spheroidizing-annealed GCr15 bearing steel into SEM-style metallographic images. The repository includes the paired SteelOM2SEM image data, model code, loss functions, data-processing utilities, and configuration files for the comparison models.

## Repository Contents

```text
.
├── config.py                     # JSON config loader
├── configs/                      # Paper experiment configurations
│   ├── unet.json                 # U-Net baseline
│   ├── unet_plus.json            # U-Net + data-loss-enhanced setting
│   ├── transunet.json            # TransUNet baseline
│   ├── transunet_plus.json       # TransUNet + data-loss-enhanced setting
│   ├── pinnunet.json             # U-Net + data losses + physics regularizer
│   └── pi_transunet.json         # Proposed PI-TransUNet
├── data/SteelOM2SEM/
│   ├── 256x256/                  # Original paired files: OM_*.png and SEM_*.png
│   ├── om/                       # Ready-to-train OM images, same names as SEM
│   ├── sem/                      # Ready-to-train SEM targets
│   └── split.json                # Fixed train/val/test split
├── dataset.py                    # Pair loading, split handling, synchronized augmentation
├── import_256x256.py             # Converts OM_*/SEM_* files into om/sem same-name pairs
├── losses.py                     # L1, SSIM, perceptual, gradient, FFT, Allen-Cahn losses
├── model.py                      # Original compact TransUNet implementation
├── model_plus.py                 # U-Net, TransUNet, and PI-TransUNet comparison backbones
├── train.py                      # Training entry point
├── evaluate.py                   # PSNR, SSIM, MSE, LPIPS, FID, precipitate IoU evaluation
├── summarize_eval_metrics.py     # Optional summary utility for completed runs
├── scripts/
│   ├── train_all.sh              # Train all six paper configurations
│   └── evaluate_one.sh           # Evaluate one checkpoint
└── docs/                         # Paper figures for orientation
```

## Dataset

SteelOM2SEM contains 156 spatially registered OM-SEM image pairs cropped to `256 x 256` pixels.

The repository includes two data layouts:

- `data/SteelOM2SEM/256x256/`: original file names, such as `OM_1_01.png` and `SEM_1_01.png`.
- `data/SteelOM2SEM/om/` and `data/SteelOM2SEM/sem/`: ready-to-train paired folders with identical file names, such as `1_01.png`.

The fixed split in `split.json` contains:

| Split | Original pairs | Effective samples |
|---|---:|---:|
| Train | 125 | 625 with synchronized geometric augmentation |
| Validation | 16 | 16 |
| Test | 15 | 15 |

Training augmentation uses the original image plus four synchronized OM/SEM geometric transforms: horizontal flip, vertical flip, 90-degree rotation, and 180-degree rotation.

If you need to regenerate `om/`, `sem/`, and `split.json` from the original `256x256` files, run:

```bash
python import_256x256.py
python - <<'PY'
import dataset
for split in ["train", "val", "test"]:
    ds = dataset.OMSEMDataset(split)
    print(split, len(ds), "samples")
PY
```

## Installation

Python 3.10 or newer is recommended.

```bash
git clone <your-repository-url>
cd PI-TransUNet-SteelOM2SEM

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install the PyTorch build matching your CUDA version from the official PyTorch instructions before installing the remaining requirements.

## Quick Sanity Check

Check that the dataset and model can be loaded:

```bash
python - <<'PY'
import dataset
import config
from model_plus import TransUNetPlus

config.load_config("configs/pi_transunet.json")
for split in ["train", "val", "test"]:
    ds = dataset.OMSEMDataset(split)
    print(split, len(ds))

model = TransUNetPlus()
print("parameters:", sum(p.numel() for p in model.parameters()))
PY
```

Expected dataset lengths are `625`, `16`, and `15`.

## Training

Train the proposed PI-TransUNet:

```bash
python train.py --config configs/pi_transunet.json
```

Outputs are written to:

```text
logs/runs/<RUN_ID>/
weights/runs/<RUN_ID>/latest.pt
```

To run a short smoke test:

```bash
python train.py --config configs/pi_transunet.json --epochs 1
```

To train all comparison models used in the paper:

```bash
bash scripts/train_all.sh
```

The six configurations correspond to:

| Config | Table name | Meaning |
|---|---|---|
| `configs/unet.json` | U-Net | CNN encoder-decoder baseline without FFT or physics loss |
| `configs/unet_plus.json` | U-Net+ | U-Net with the data-loss-enhanced setting, including FFT amplitude matching |
| `configs/transunet.json` | TransUNet | Transformer bottleneck model without FFT or physics loss |
| `configs/transunet_plus.json` | TransUNet+ | TransUNet with the data-loss-enhanced setting, including FFT amplitude matching |
| `configs/pinnunet.json` | PINNUNet | U-Net+ with Allen-Cahn physics-informed regularization |
| `configs/pi_transunet.json` | PI-TransUNet | TransUNet+ with Allen-Cahn physics-informed regularization |

## Evaluation

Evaluate one trained checkpoint:

```bash
python evaluate.py \
  --config configs/pi_transunet.json \
  --checkpoint weights/runs/<RUN_ID>/latest.pt \
  --log-dir logs/runs/<RUN_ID> \
  --batch-size 8
```

or use the helper:

```bash
bash scripts/evaluate_one.sh \
  configs/pi_transunet.json \
  weights/runs/<RUN_ID>/latest.pt \
  logs/runs/<RUN_ID>
```

Evaluation writes:

```text
logs/runs/<RUN_ID>/evaluation/metrics_summary.json
logs/runs/<RUN_ID>/evaluation/per_sample/
```

Metrics include PSNR, SSIM, MSE, LPIPS, FID, and precipitate IoU.

## Losses

The training objective is:

```text
L_total = lambda_1 L1
        + lambda_s (1 - SSIM)
        + lambda_p L_perc
        + lambda_g L_grad
        + lambda_f L_FFT
        + lambda_phys L_phys
```

`L_phys` is an Allen-Cahn-inspired regularizer with a soft interface mask and double-well potential. In the proposed configuration:

```text
lambda_1      = 1.0
lambda_s      = 0.5
lambda_p      = 0.05
lambda_g      = 0.2
lambda_f      = 0.05
lambda_phys   = 0.5
kappa         = 1.0
eta           = 0.03
```

## Reproducibility Notes

- The random seed is fixed to `42` in all configs.
- The split is stored in `data/SteelOM2SEM/split.json`.
- Validation and test sets are not augmented.
- Training logs and weights are intentionally ignored by git.
- The exact metrics may vary slightly across PyTorch, CUDA, and GPU versions.

## Citation

If this code or dataset is useful for your work, please cite the accompanying paper once available.

## License

The code is released under the MIT License. Please ensure that any dataset redistribution requirements from your institution or journal are satisfied before publishing the repository.

