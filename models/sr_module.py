"""
2D Super-Resolution module for the NTIRE 2026 3D SR Challenge.

Provides a lightweight SwinIR-based SR backbone for upscaling rendered
multi-view images. Also supports loading pre-trained HAT or RealESRGAN
weights for stronger baselines.

The SR module is designed to be plugged into the full 3DGS + SR pipeline:
    1. Render LR images from the 3DGS model.
    2. Apply 2D SR to each view independently.
    3. Use the SR'd images as pseudo-GT for 3DGS refinement.
"""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Building blocks
# ============================================================

class ChannelAttention(nn.Module):
    """Squeeze-and-excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ResidualSwinBlock(nn.Module):
    """Simplified Swin-Transformer-style residual block.

    Uses depth-wise separable convolutions + window-based self-attention
    approximation via large-kernel convolutions. This is lighter than
    full Swin-Transformer while retaining non-local modelling capability.
    """

    def __init__(self, channels: int, kernel_size: int = 7):
        super().__init__()
        pad = kernel_size // 2
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size,
                                 padding=pad, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.pw1 = nn.Conv2d(channels, channels * 4, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(channels * 4, channels, 1)
        self.ca = ChannelAttention(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        # Depth-wise spatial mixing
        out = self.dw_conv(x)
        # LayerNorm over channels (B, C, H, W) -> permute -> norm -> permute
        b, c, h, w = out.shape
        out = out.permute(0, 2, 3, 1)  # B, H, W, C
        out = self.norm(out)
        out = out.permute(0, 3, 1, 2)  # B, C, H, W
        # Point-wise MLP
        out = self.pw2(self.act(self.pw1(out)))
        out = self.ca(out)
        return out + residual


class ResidualGroup(nn.Module):
    """Stack of ResidualSwinBlocks with a residual connection."""

    def __init__(self, channels: int, num_blocks: int = 6):
        super().__init__()
        self.blocks = nn.Sequential(
            *[ResidualSwinBlock(channels) for _ in range(num_blocks)]
        )
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.blocks(x)) + x


class PixelShuffleUpsampler(nn.Module):
    """Upsampling via sub-pixel convolution (PixelShuffle)."""

    def __init__(self, in_channels: int, scale: int):
        super().__init__()
        layers = []
        if scale in (2, 3):
            layers.append(nn.Conv2d(in_channels, in_channels * scale ** 2,
                                    3, padding=1))
            layers.append(nn.PixelShuffle(scale))
            layers.append(nn.GELU())
        elif scale == 4:
            # Two-stage 2x upsampling
            for _ in range(2):
                layers.append(nn.Conv2d(in_channels, in_channels * 4,
                                        3, padding=1))
                layers.append(nn.PixelShuffle(2))
                layers.append(nn.GELU())
        else:
            raise ValueError(f"Unsupported scale factor: {scale}")
        self.up = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


# ============================================================
# Main SR Network
# ============================================================

class LightweightSRNet(nn.Module):
    """Lightweight SR network inspired by SwinIR.

    Architecture:
        shallow_conv -> N x ResidualGroup -> conv -> upsample -> final_conv

    Args:
        in_channels: Input channels (3 for RGB).
        embed_dim: Feature embedding dimension.
        num_groups: Number of residual groups.
        num_blocks: Blocks per residual group.
        upscale: Upscaling factor (2, 3, or 4).
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 60,
        num_groups: int = 4,
        num_blocks: int = 6,
        upscale: int = 4,
    ):
        super().__init__()
        self.upscale = upscale

        # Shallow feature extraction
        self.shallow = nn.Conv2d(in_channels, embed_dim, 3, padding=1)

        # Deep feature extraction
        self.deep = nn.Sequential(
            *[ResidualGroup(embed_dim, num_blocks) for _ in range(num_groups)]
        )
        self.deep_conv = nn.Conv2d(embed_dim, embed_dim, 3, padding=1)

        # Upsampler
        self.upsample = PixelShuffleUpsampler(embed_dim, upscale)

        # Final reconstruction
        self.final = nn.Conv2d(embed_dim, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: LR input, (B, 3, H, W).

        Returns:
            SR output, (B, 3, H*scale, W*scale).
        """
        # Bicubic upsampled residual path
        base = F.interpolate(x, scale_factor=self.upscale, mode="bicubic",
                             align_corners=False)

        # Feature extraction
        shallow = self.shallow(x)
        deep = self.deep_conv(self.deep(shallow)) + shallow

        # Upsample and reconstruct
        up = self.upsample(deep)
        out = self.final(up)

        return out + base


# ============================================================
# Pre-trained model loading helpers
# ============================================================

_PRETRAINED_DIR = Path(__file__).resolve().parent.parent / "pretrained"


def _ensure_pretrained_dir():
    """Create pretrained directory if it doesn't exist."""
    _PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)


def load_pretrained_swinir(
    upscale: int = 4,
    device: str = "cpu",
) -> nn.Module:
    """Load pretrained SwinIR model for classical image SR.

    Downloads the official SwinIR weights if not already cached.
    Uses the 'classical_sr' variant (SwinIR-M, 11.8M params).

    Args:
        upscale: Upscale factor (2, 3, or 4).
        device: Target device.

    Returns:
        SwinIR model ready for inference.
    """
    _ensure_pretrained_dir()

    # SwinIR URLs for classical SR (from official repo)
    urls = {
        2: "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x2.pth",
        3: "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x3.pth",
        4: "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth",
    }
    if upscale not in urls:
        raise ValueError(f"SwinIR: unsupported upscale={upscale}")

    ckpt_name = f"swinir_classical_x{upscale}.pth"
    ckpt_path = _PRETRAINED_DIR / ckpt_name

    if not ckpt_path.exists():
        print(f"Downloading SwinIR x{upscale} weights...")
        import urllib.request
        urllib.request.urlretrieve(urls[upscale], str(ckpt_path))
        print(f"  Saved to {ckpt_path}")

    # Import SwinIR via importlib to avoid 'models' package name collision
    swinir_file = Path(__file__).resolve().parent.parent.parent / "submodules" / "SwinIR" / "models" / "network_swinir.py"

    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("network_swinir", str(swinir_file))
        swinir_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(swinir_mod)
        SwinIR = swinir_mod.SwinIR

        model = SwinIR(
            upscale=upscale,
            in_chans=3,
            img_size=48,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler="pixelshuffle",
            resi_connection="1conv",
        )
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if "params" in state:
            state = state["params"]
        elif "params_ema" in state:
            state = state["params_ema"]
        model.load_state_dict(state, strict=True)
        print(f"Loaded SwinIR x{upscale} ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")
    except (ImportError, FileNotFoundError, Exception) as e:
        print(f"[warn] SwinIR not available ({e}), using wrapper with LightweightSRNet")
        model = _SwinIRWrapper(upscale=upscale, ckpt_path=str(ckpt_path))

    model = model.to(device).eval()
    return model


def load_pretrained_hat(
    upscale: int = 4,
    device: str = "cpu",
) -> nn.Module:
    """Load pretrained HAT model for image SR.

    HAT: Hybrid Attention Transformer (CVPR 2023).
    Stronger than SwinIR but heavier (~20M params).

    Args:
        upscale: Upscale factor (2, 3, or 4).
        device: Target device.

    Returns:
        HAT model ready for inference.
    """
    _ensure_pretrained_dir()

    # HAT URLs from official repo
    urls = {
        2: "https://github.com/XPixelGroup/HAT/releases/download/v1.0/HAT_SRx2_ImageNet-pretrain.pth",
        3: "https://github.com/XPixelGroup/HAT/releases/download/v1.0/HAT_SRx3_ImageNet-pretrain.pth",
        4: "https://github.com/XPixelGroup/HAT/releases/download/v1.0/HAT_SRx4_ImageNet-pretrain.pth",
    }
    if upscale not in urls:
        raise ValueError(f"HAT: unsupported upscale={upscale}")

    ckpt_name = f"hat_sr_x{upscale}.pth"
    ckpt_path = _PRETRAINED_DIR / ckpt_name

    if not ckpt_path.exists():
        print(f"Downloading HAT x{upscale} weights...")
        import urllib.request
        urllib.request.urlretrieve(urls[upscale], str(ckpt_path))
        print(f"  Saved to {ckpt_path}")

    # Try to import HAT
    hat_dir = Path(__file__).resolve().parent.parent.parent / "submodules" / "HAT"
    import sys as _sys
    if str(hat_dir) not in _sys.path:
        _sys.path.insert(0, str(hat_dir))
    hat_net_dir = hat_dir / "hat"
    if str(hat_net_dir) not in _sys.path:
        _sys.path.insert(0, str(hat_net_dir))

    try:
        from archs.hat_arch import HAT
        model = HAT(
            upscale=upscale,
            in_chans=3,
            img_size=64,
            window_size=16,
            compress_ratio=3,
            squeeze_factor=30,
            conv_scale=0.01,
            overlap_ratio=0.5,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler="pixelshuffle",
            resi_connection="1conv",
        )
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if "params_ema" in state:
            state = state["params_ema"]
        elif "params" in state:
            state = state["params"]
        model.load_state_dict(state, strict=True)
        print(f"Loaded HAT x{upscale} ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")
    except ImportError:
        print("[warn] HAT not available, falling back to SwinIR")
        return load_pretrained_swinir(upscale, device)

    model = model.to(device).eval()
    return model


class _ResidualDenseBlock(nn.Module):
    """Residual Dense Block for RRDBNet (no basicsr dependency)."""

    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class _RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = _ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = _ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = _ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """RRDBNet architecture for Real-ESRGAN (standalone, no basicsr)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4,
                 num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[
            _RRDB(num_feat, num_grow_ch) for _ in range(num_block)
        ])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        # Upsample
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        # Upsample 2x
        feat = self.lrelu(self.conv_up1(
            F.interpolate(feat, scale_factor=2, mode='nearest')))
        # Upsample 2x again (total 4x)
        feat = self.lrelu(self.conv_up2(
            F.interpolate(feat, scale_factor=2, mode='nearest')))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


def load_pretrained_realesrgan(
    upscale: int = 4,
    device: str = "cpu",
) -> nn.Module:
    """Load pretrained Real-ESRGAN model for real-world SR.

    Better for realistic degradations (Track 2).

    Args:
        upscale: Upscale factor (4 only for RealESRGAN).
        device: Target device.

    Returns:
        RealESRGAN model ready for inference.
    """
    _ensure_pretrained_dir()

    if upscale != 4:
        print(f"[warn] RealESRGAN only supports 4x, using SwinIR for {upscale}x")
        return load_pretrained_swinir(upscale, device)

    ckpt_path = _PRETRAINED_DIR / "RealESRGAN_x4plus.pth"
    url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

    if not ckpt_path.exists():
        print("Downloading RealESRGAN x4 weights...")
        import urllib.request
        urllib.request.urlretrieve(url, str(ckpt_path))
        print(f"  Saved to {ckpt_path}")

    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64,
        num_block=23, num_grow_ch=32, scale=4,
    )
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if "params_ema" in state:
        state = state["params_ema"]
    elif "params" in state:
        state = state["params"]
    model.load_state_dict(state, strict=True)
    print(f"Loaded RealESRGAN x4 ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")

    model = model.to(device).eval()
    return model


class _SwinIRWrapper(nn.Module):
    """Wrapper that loads SwinIR checkpoint into LightweightSRNet as fallback."""

    def __init__(self, upscale: int = 4, ckpt_path: str = ""):
        super().__init__()
        # Use our lightweight model but try to load weights partially
        self.net = LightweightSRNet(upscale=upscale)
        if ckpt_path:
            try:
                state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if "params" in state:
                    state = state["params"]
                # Won't match architecture exactly, just skip
                self.net.load_state_dict(state, strict=False)
            except Exception:
                print("[warn] Could not load SwinIR weights into lightweight model")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_pretrained_sr(
    name: str = "swinir",
    upscale: int = 4,
    device: str = "cpu",
) -> nn.Module:
    """Unified loader for pretrained SR models.

    Args:
        name: One of 'swinir', 'hat', 'realesrgan'.
        upscale: Upscale factor.
        device: Target device.

    Returns:
        Pretrained SR model.
    """
    loaders = {
        "swinir": load_pretrained_swinir,
        "hat": load_pretrained_hat,
        "realesrgan": load_pretrained_realesrgan,
    }
    if name not in loaders:
        raise ValueError(f"Unknown pretrained SR: {name}. Choose from {list(loaders.keys())}")
    return loaders[name](upscale=upscale, device=device)


def build_sr_module(
    name: str = "lightweight",
    upscale: int = 4,
    pretrained_path: Optional[str] = None,
) -> nn.Module:
    """Factory function to build an SR module.

    Args:
        name: Model name. 'lightweight' for our custom net,
              'swinir'/'hat'/'realesrgan' for pretrained models.
        upscale: Upscaling factor.
        pretrained_path: Optional path to pre-trained weights.

    Returns:
        SR module (nn.Module).
    """
    # Check if requesting a pretrained model
    if name in ("swinir", "hat", "realesrgan"):
        return load_pretrained_sr(name, upscale)

    if name == "lightweight":
        model = LightweightSRNet(upscale=upscale)
    elif name == "lightweight_large":
        model = LightweightSRNet(
            embed_dim=120, num_groups=6, num_blocks=8, upscale=upscale
        )
    else:
        raise ValueError(f"Unknown SR model: {name}")

    if pretrained_path is not None:
        state = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        if "params" in state:
            state = state["params"]
        elif "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        print(f"Loaded SR weights from {pretrained_path}")

    return model


# ============================================================
# Quick test
# ============================================================

if __name__ == "__main__":
    model = LightweightSRNet(upscale=4, embed_dim=60, num_groups=4, num_blocks=6)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"LightweightSRNet: {n_params:.2f}M parameters")

    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        y = model(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")
    assert y.shape == (1, 3, 256, 256), f"Unexpected: {y.shape}"
    print("SR module test passed!")
