"""
PI-TransUNet 原生基线架构 (Hybrid Architecture)
包含: CNN 特征提取 (Hybrid) -> 块嵌入 (Patch Embedding) -> 12层 Transformer -> DecoderCup (带跳跃连接)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.init as init

import config

class Conv2dReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

# ==========================================
# 1. 官方 DecoderCup 与跳跃连接
# ==========================================
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels=0):
        super().__init__()
        self.conv1 = Conv2dReLU(in_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = Conv2dReLU(out_channels, out_channels, kernel_size=3, padding=1)
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            # 确保尺寸对齐
            if x.shape[2:] != skip.shape[2:]:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))

class DecoderCup(nn.Module):
    def __init__(self):
        super().__init__()
        head_channels = config.TRANSFORMER_EMBED_DIM
        self.conv_more = Conv2dReLU(config.TRANSFORMER_EMBED_DIM, head_channels, kernel_size=3, padding=1)
        
        dec_ch = config.DECODER_CHANNELS
        
        # 修复点 1：完美对应 f3(32), f2(64), f1(128), f0(256) 的通道数，不再截断
        skip_channels = config.ENCODER_CHANNELS[::-1] # [512, 256, 128, 64]
        
        in_channels = [head_channels] + dec_ch[:-1]
        out_channels = dec_ch

        self.blocks = nn.ModuleList([
            DecoderBlock(in_ch, out_ch, sk_ch) 
            for in_ch, out_ch, sk_ch in zip(in_channels, out_channels, skip_channels)
        ])

    def forward(self, hidden_states, features):
        B, n_patch, hidden = hidden_states.size()
        h = w = int(math.sqrt(n_patch))
        x = hidden_states.permute(0, 2, 1).contiguous().view(B, hidden, h, w)
        x = self.conv_more(x)
        
        # 将 features 从深到浅排列: [f3(32x32), f2(64x64), f1(128x128), f0(256x256)]
        features = features[::-1] 
        
        for i, decoder_block in enumerate(self.blocks):
            # 修复点 2：严格一对一匹配，不再错位读取 features[i+1]
            skip = features[i]
            x = decoder_block(x, skip=skip)
        return x

# ==========================================
# 2. 官方 Transformer 模块 (含位置编码修复)
# ==========================================
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads = config.TRANSFORMER_NUM_HEADS
        self.hidden_size = config.TRANSFORMER_EMBED_DIM
        self.head_size = self.hidden_size // self.num_heads
        
        self.query = nn.Linear(self.hidden_size, self.hidden_size)
        self.key = nn.Linear(self.hidden_size, self.hidden_size)
        self.value = nn.Linear(self.hidden_size, self.hidden_size)
        self.out = nn.Linear(self.hidden_size, self.hidden_size)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, N, C = x.shape
        q = self.query(x).view(B, N, self.num_heads, self.head_size).transpose(1, 2)
        k = self.key(x).view(B, N, self.num_heads, self.head_size).transpose(1, 2)
        v = self.value(x).view(B, N, self.num_heads, self.head_size).transpose(1, 2)
        
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_size)
        probs = self.softmax(scores)
        
        context = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, N, self.hidden_size)
        return self.out(context)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.TRANSFORMER_EMBED_DIM, eps=1e-6)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(config.TRANSFORMER_EMBED_DIM, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(config.TRANSFORMER_EMBED_DIM, config.TRANSFORMER_EMBED_DIM * config.TRANSFORMER_MLP_RATIO),
            nn.GELU(),
            nn.Linear(config.TRANSFORMER_EMBED_DIM * config.TRANSFORMER_MLP_RATIO, config.TRANSFORMER_EMBED_DIM)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

# ==========================================
# 3. 混合卷积特征提取器 (Hybrid CNN Encoder)
# ==========================================
class CNNEncoder(nn.Module):
    """
    替代官方复杂的 ResNetV2，使用标准的卷积特征金字塔，提取多尺度特征供给 Transformer 和 DecoderCup
    """
    def __init__(self):
        super().__init__()
        enc_ch = config.ENCODER_CHANNELS
        in_ch = config.OM_CHANNELS
        
        self.layer0 = Conv2dReLU(in_ch, enc_ch[0], kernel_size=3, padding=1)
        self.layer1 = nn.Sequential(nn.MaxPool2d(2), Conv2dReLU(enc_ch[0], enc_ch[1], kernel_size=3, padding=1))
        self.layer2 = nn.Sequential(nn.MaxPool2d(2), Conv2dReLU(enc_ch[1], enc_ch[2], kernel_size=3, padding=1))
        self.layer3 = nn.Sequential(nn.MaxPool2d(2), Conv2dReLU(enc_ch[2], enc_ch[3], kernel_size=3, padding=1))

    def forward(self, x):
        f0 = self.layer0(x)
        f1 = self.layer1(f0)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        return [f0, f1, f2, f3] # 用于跳跃连接的多尺度特征

# ==========================================
# 4. 完整的官方风格 TransUNet
# ==========================================
class TransUNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 1. 混合特征提取
        self.cnn_encoder = CNNEncoder()
        
        # 2. Patch Embedding (处理来自 CNN 最深层 enc_ch[3] 的特征)
        enc_out_ch = config.ENCODER_CHANNELS[3]
        patch_size = 2 
        self.patch_embeddings = nn.Conv2d(enc_out_ch, config.TRANSFORMER_EMBED_DIM, kernel_size=patch_size, stride=patch_size)
        
        # 核心修复点：使用截断正态分布初始化绝对位置编码，打破对称性！
        num_patches = (config.IMAGE_HEIGHT // 16) * (config.IMAGE_WIDTH // 16) # 下采样了16倍 (2^4)
        self.position_embeddings = nn.Parameter(torch.zeros(1, num_patches, config.TRANSFORMER_EMBED_DIM))
        init.trunc_normal_(self.position_embeddings, std=0.02)
        
        # 3. Transformer 编码器
        self.transformer_blocks = nn.ModuleList([Block() for _ in range(config.TRANSFORMER_DEPTH)])
        self.encoder_norm = nn.LayerNorm(config.TRANSFORMER_EMBED_DIM, eps=1e-6)
        
        # 4. 解码器
        self.decoder = DecoderCup()
        
        # 5. 输出头 (回归到物理尺度)
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(config.DECODER_CHANNELS[-1], config.SEM_CHANNELS, kernel_size=3, padding=1),
            nn.Sigmoid() # 关键修复点：将输出约束到 [0, 1]，防止在回归任务中对比度彻底发灰
        )

    def forward(self, x):
        # 1. CNN 特征提取
        features = self.cnn_encoder(x)
        cnn_out = features[-1] # 最深层特征
        
        # 2. Patch Embedding 与位置编码
        emb = self.patch_embeddings(cnn_out)
        emb = emb.flatten(2).transpose(-1, -2) # (B, N, C)
        emb = emb + self.position_embeddings
        
        # 3. Transformer 编码
        for block in self.transformer_blocks:
            emb = block(emb)
        emb = self.encoder_norm(emb)
        
        # 4. DecoderCup 上采样与跳跃连接
        out = self.decoder(emb, features)
        
        # 5. 最终预测
        return self.segmentation_head(out)

if __name__ == "__main__":
    # 极简闭环测试
    config.set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 构造假输入，模拟 256x256 的 OM 图像
    dummy_x = torch.randn(2, config.OM_CHANNELS, config.IMAGE_HEIGHT, config.IMAGE_WIDTH, device=device)
    
    model = TransUNet().to(device)
    dummy_y = model(dummy_x)
    
    print(f"✅ 模型构建成功! 官方架构还原完成.")
    print(f"输入形状: {tuple(dummy_x.shape)} (B, C, H, W)")
    print(f"输出形状: {tuple(dummy_y.shape)} (B, C, H, W)")
    print(f"总参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    
    assert dummy_y.shape == (2, config.SEM_CHANNELS, config.IMAGE_HEIGHT, config.IMAGE_WIDTH), "输出尺寸不匹配!"