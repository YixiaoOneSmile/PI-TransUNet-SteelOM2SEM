"""
训练损失：由 loss.lambda_* 独立加权并联；某项为 0 则不建子模块、不计算。
项：L1、SSIM(1-msssim)、VGG19 五层感知、空间梯度 L1、FFT 幅度 L1；另可选基于相场动力学的 physics 项。
感知权重：默认从 PyTorch 官方 URL 下载；可设环境变量 PINN_VGG19_WEIGHTS 指向本地 vgg19-dcbb9e9d.pth 以跳过下载。
验证/测试指标：PSNR、SSIM（pytorch_msssim）、MSE（逐样本空间均值再在 batch 上平均）。
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim
from torchvision import models

import config


def metric_psnr_batch(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    mse = torch.clamp(mse, min=1e-10)
    psnr = 10.0 * torch.log10((data_range**2) / mse)
    return float(psnr.mean().item())


def metric_ssim_batch(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    return float(ssim(pred, target, data_range=data_range, size_average=True))


def metric_mse_batch(pred: torch.Tensor, target: torch.Tensor) -> float:
    """每张图先算空间维 MSE，再在 batch 上取平均（与 PSNR 使用的逐图 MSE 一致）。"""
    per = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    return float(per.mean().item())


def gradient_loss_spatial(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    def grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gx = x[:, :, :, 1:] - x[:, :, :, :-1]
        gy = x[:, :, 1:, :] - x[:, :, :-1, :]
        return gx, gy

    gx1, gy1 = grad(pred)
    gx2, gy2 = grad(target)
    return F.l1_loss(gx1, gx2) + F.l1_loss(gy1, gy2)


def fft_magnitude_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pf = torch.fft.fft2(pred, dim=(-2, -1))
    tf = torch.fft.fft2(target, dim=(-2, -1))
    return F.l1_loss(torch.abs(pf), torch.abs(tf))


# ---------------- 物理正则化项 (Phase-Field) ---------------- #
def allen_cahn_regularizer(phi: torch.Tensor, kappa: float = 1.0, eta: float = 0.05, use_softmask: bool = True) -> torch.Tensor:
    """
    基于 Allen-Cahn 相场方程的物理正则化器。
    逼迫生成的图像符合材料学相分离的自然规律。
    """
    # 构造 5-point Laplacian 卷积核 (1, 1, 3, 3) 适用于单通道输出 (SEM)
    laplacian_filter = torch.tensor(
        [[ 0,  1,  0],
         [ 1, -4,  1],
         [ 0,  1,  0]], dtype=torch.float32, device=phi.device
    ).view(1, 1, 3, 3)

    # 1. Allen-Cahn 演化残差: \nabla^2 \phi - f'(\phi)
    # 老版本 torch 的 F.conv2d 无 padding_mode；用 reflect pad + valid 卷积等价边界处理
    phi_pad = F.pad(phi, (1, 1, 1, 1), mode="reflect")
    lap = F.conv2d(phi_pad, laplacian_filter, padding=0)
    f_prime = phi * (1.0 - phi) * (phi - 0.5)
    ac_residual = (kappa * lap - f_prime).abs()

    if use_softmask:
        # 相场界面掩膜: 仅在相界处 (phi ≈ 0.5) 取得最大值 1，体相处为 0
        mask = 4.0 * phi * (1.0 - phi)
        ac_residual = ac_residual * mask

    # 2. 势阱能量 (Double-well Potential): W(\phi) = \eta * \phi^2 * (1-\phi)^2
    # 严厉惩罚灰色涂抹，鼓励生成纯黑或纯白的清晰颗粒
    double_well_energy = eta * (phi ** 2) * ((1.0 - phi) ** 2)

    return ac_residual.mean() + double_well_energy.mean()


class VGG19PerceptualLoss(nn.Module):
    """
    ImageNet VGG19 五段特征（浅→深）加权 L1；权重 [1/32, 1/16, 1/8, 1/4, 1]。
    若环境变量 PINN_VGG19_WEIGHTS 为本地 .pth 路径（与官方 vgg19-dcbb9e9d.pth 一致），则不从网络下载。
    """

    def __init__(self) -> None:
        super().__init__()
        local = os.environ.get("PINN_VGG19_WEIGHTS", "").strip()
        if local and os.path.isfile(local):
            vgg_full = models.vgg19(weights=None)
            try:
                state = torch.load(local, map_location="cpu", weights_only=True)
            except Exception:
                state = torch.load(local, map_location="cpu")
            vgg_full.load_state_dict(state)
            vgg = vgg_full.features.eval()
        else:
            try:
                w = models.VGG19_Weights.IMAGENET1K_V1
            except AttributeError:
                w = models.VGG19_Weights.DEFAULT
            vgg = models.vgg19(weights=w).features.eval()
        for p in vgg.parameters():
            p.requires_grad = False
        ch = list(vgg.children())
        self.stages = nn.ModuleList(
            [
                nn.Sequential(*ch[0:2]),
                nn.Sequential(*ch[2:7]),
                nn.Sequential(*ch[7:12]),
                nn.Sequential(*ch[12:21]),
                nn.Sequential(*ch[21:30]),
            ]
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer(
            "layer_w",
            torch.tensor([1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]),
        )

    def _to_rgb(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) == 1:
            return x.repeat(1, 3, 1, 1)
        if x.size(1) == 3:
            return x
        raise ValueError(f"感知损失需要 1 或 3 通道，当前 {x.size(1)}")

    def _features(self, x_norm: torch.Tensor) -> list[torch.Tensor]:
        feats: list[torch.Tensor] = []
        cur = x_norm
        for stage in self.stages:
            cur = stage(cur)
            feats.append(cur)
        return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor, data_range: float) -> torch.Tensor:
        dr = float(data_range)
        x = self._to_rgb(pred) / dr
        y = self._to_rgb(target) / dr
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        with torch.no_grad():
            t_feats = self._features(y)
        p_feats = self._features(x)
        loss = pred.new_tensor(0.0)
        for i, w in enumerate(self.layer_w.tolist()):
            loss = loss + w * F.l1_loss(p_feats[i], t_feats[i])
        return loss


class TrainingLoss(nn.Module):
    """
    总损失 = Σ (lambda_i * term_i)，lambda_i==0 则该项不算、不加载 VGG。
    内置集成了物理损失 (physics_enabled)，并兼容外部传入的 physics_loss 以防接口断裂。
    """

    def __init__(
        self,
        physics_weight: float = 1.0,
        *,
        lambda_l1: float = 0.0,
        lambda_ssim: float = 0.0,
        lambda_perceptual: float = 0.0,
        lambda_gradient: float = 0.0,
        lambda_fft: float = 0.0,
        data_range: float = 1.0,
        # 物理损失参数
        physics_enabled: bool = False,
        kappa: float = 1.0,
        eta: float = 0.03,
        use_softmask: bool = True,
    ) -> None:
        super().__init__()
        self.physics_weight = float(physics_weight)
        self.lambda_l1 = float(lambda_l1)
        self.lambda_ssim = float(lambda_ssim)
        self.lambda_perceptual = float(lambda_perceptual)
        self.lambda_gradient = float(lambda_gradient)
        self.lambda_fft = float(lambda_fft)
        self.data_range = float(data_range)
        
        # 物理正则化器配置
        self.physics_enabled = bool(physics_enabled)
        self.kappa = float(kappa)
        self.eta = float(eta)
        self.use_softmask = bool(use_softmask)

        active = (
            self.lambda_l1 > 0
            or self.lambda_ssim > 0
            or self.lambda_perceptual > 0
            or self.lambda_gradient > 0
            or self.lambda_fft > 0
        )
        if not active and not self.physics_enabled:
            raise ValueError(
                "loss 中至少一项 lambda_* 须 >0；或请设 physics_enabled=true。"
            )

        self.perceptual = VGG19PerceptualLoss() if self.lambda_perceptual > 0 else None

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        physics_loss: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = pred.new_tensor(0.0)

        if self.lambda_l1 > 0:
            loss = loss + self.lambda_l1 * F.l1_loss(pred, target)

        if self.lambda_ssim > 0:
            s = ssim(pred, target, data_range=self.data_range, size_average=True)
            loss = loss + self.lambda_ssim * (1.0 - s)

        if self.perceptual is not None:
            loss = loss + self.lambda_perceptual * self.perceptual(pred, target, self.data_range)

        if self.lambda_gradient > 0:
            loss = loss + self.lambda_gradient * gradient_loss_spatial(pred, target)

        if self.lambda_fft > 0:
            loss = loss + self.lambda_fft * fft_magnitude_l1(pred, target)

        # 内部计算物理损失
        if self.physics_enabled and self.physics_weight > 0:
            phys_l = allen_cahn_regularizer(
                pred, kappa=self.kappa, eta=self.eta, use_softmask=self.use_softmask
            )
            loss = loss + self.physics_weight * phys_l

        # 兼容旧代码：如果外部依然手动传入了 physics_loss，也加进去
        if physics_loss is not None:
            loss = loss + self.physics_weight * physics_loss
            
        return loss


if __name__ == "__main__":
    config.set_seed(config.SEED)
    p = torch.rand(2, 1, 32, 32)
    t = torch.rand(2, 1, 32, 32)
    crit = TrainingLoss(
        lambda_l1=1.0,
        lambda_ssim=0.5,
        lambda_perceptual=0.0,
        lambda_gradient=0.1,
        lambda_fft=0.05,
        data_range=1.0,
        physics_enabled=True,
        kappa=1.0,
        eta=0.03
    )
    print("multi + physics (no vgg):", float(crit(p, t)))
    dr = 1.0
    print("psnr:", metric_psnr_batch(p, t, dr), "ssim:", metric_ssim_batch(p, t, dr))