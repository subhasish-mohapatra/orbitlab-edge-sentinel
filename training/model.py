"""Compact MobileNet-style and pretrained MobileNetV2 U-Nets for 4-band flood segmentation."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

_PIPELINE_BAND_MEAN = (0.406, 0.456, 0.485, 0.450)
_PIPELINE_BAND_STD = (0.225, 0.224, 0.229, 0.225)


class DepthwiseSeparableConv(nn.Module):
    """Depthwise 3x3 + pointwise 1x1 conv block with BatchNorm and ReLU6."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            groups=in_channels,
            bias=False,
        )
        self.bn_dw = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        self.bn_pw = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply depthwise separable convolution block."""
        out = self.act(self.bn_dw(self.depthwise(x)))
        return self.act(self.bn_pw(self.pointwise(out)))


class InvertedResidualBlock(nn.Module):
    """MobileNetV2-style inverted residual block with optional skip connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int = 1,
        expand_ratio: int = 2,
    ) -> None:
        super().__init__()
        hidden = max(in_channels, in_channels * expand_ratio)
        self.use_residual = stride == 1 and in_channels == out_channels
        layers: list[nn.Module] = []
        if hidden != in_channels:
            layers.extend(
                [
                    nn.Conv2d(in_channels, hidden, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden),
                    nn.ReLU6(inplace=True),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(
                    hidden,
                    hidden,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=hidden,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply inverted residual transformation."""
        out = self.block(x)
        return x + out if self.use_residual else out


class DecoderStage(nn.Module):
    """Bilinear upsample + skip concatenation + compact depthwise separable refinement."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            DepthwiseSeparableConv(in_channels + skip_channels, out_channels),
            InvertedResidualBlock(out_channels, out_channels, stride=1, expand_ratio=2),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample x by 2x, concatenate skip features, and refine."""
        upsampled = F.interpolate(
            x, scale_factor=2.0, mode="bilinear", align_corners=False
        )
        return self.conv(torch.cat([upsampled, skip], dim=1))


class CompactFloodUNet(nn.Module):
    """Lightweight MobileNet-encoder U-Net (<10 MB ONNX) for 4-band flood mapping."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        base_channels: int = 32,
        apply_sigmoid: bool = False,
    ) -> None:
        super().__init__()
        if in_channels != 4:
            raise ValueError(f"Expected 4 MOI-1B channels, got {in_channels}")
        self.apply_sigmoid = apply_sigmoid
        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 6,
            base_channels * 8,
        )
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU6(inplace=True),
            InvertedResidualBlock(c1, c1, stride=1, expand_ratio=2),
        )
        self.enc2 = nn.Sequential(
            InvertedResidualBlock(c1, c2, stride=2, expand_ratio=2),
            InvertedResidualBlock(c2, c2, stride=1, expand_ratio=2),
        )
        self.enc3 = nn.Sequential(
            InvertedResidualBlock(c2, c3, stride=2, expand_ratio=2),
            InvertedResidualBlock(c3, c3, stride=1, expand_ratio=2),
        )
        self.enc4 = nn.Sequential(
            InvertedResidualBlock(c3, c4, stride=2, expand_ratio=2),
            InvertedResidualBlock(c4, c4, stride=1, expand_ratio=2),
        )
        self.bottleneck = nn.Sequential(
            InvertedResidualBlock(c4, c5, stride=2, expand_ratio=2),
            DepthwiseSeparableConv(c5, c5, dilation=2),
            InvertedResidualBlock(c5, c5, stride=1, expand_ratio=2),
        )
        self.dec4 = DecoderStage(c5, c4, c4)
        self.dec3 = DecoderStage(c4, c3, c3)
        self.dec2 = DecoderStage(c3, c2, c2)
        self.dec1 = DecoderStage(c2, c1, c1)
        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward segmentation; returns logits or [0,1] probabilities if apply_sigmoid."""
        s1 = self.stem(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        b = self.bottleneck(s4)

        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        logits = self.head(d1)
        if self.apply_sigmoid:
            return torch.sigmoid(logits)
        return logits


def _adapt_first_conv_to_4band(conv3: nn.Conv2d, pretrained: bool) -> nn.Conv2d:
    """Adapt MobileNetV2 3-channel stem conv to 4 MOI-1B bands (B, G, R, NIR)."""
    conv4 = nn.Conv2d(
        4,
        conv3.out_channels,
        kernel_size=conv3.kernel_size,
        stride=conv3.stride,
        padding=conv3.padding,
        bias=conv3.bias is not None,
    )
    with torch.no_grad():
        if pretrained:
            w = conv3.weight.detach()
            conv4.weight[:, 2] = w[:, 0]
            conv4.weight[:, 1] = w[:, 1]
            conv4.weight[:, 0] = w[:, 2]
            conv4.weight[:, 3] = w.mean(dim=1)
        else:
            nn.init.kaiming_normal_(conv4.weight, mode="fan_out", nonlinearity="relu")
    return conv4


class MobileNetV2FloodUNet(nn.Module):
    """Pretrained MobileNetV2 features[:18] U-Net (<14 MB ONNX) for 4-band flood mapping."""

    def __init__(
        self,
        in_channels: int = 4,
        apply_sigmoid: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if in_channels != 4:
            raise ValueError(f"Expected 4 MOI-1B channels, got {in_channels}")
        self.apply_sigmoid = apply_sigmoid
        mean = torch.tensor(_PIPELINE_BAND_MEAN, dtype=torch.float32).view(1, 4, 1, 1)
        std = torch.tensor(_PIPELINE_BAND_STD, dtype=torch.float32).view(1, 4, 1, 1)
        self.register_buffer("norm_mean", mean)
        self.register_buffer("norm_std", std)

        weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        features = mobilenet_v2(weights=weights).features[:18]
        features[0][0] = _adapt_first_conv_to_4band(features[0][0], pretrained)

        self.enc1 = nn.Sequential(*features[0:2])
        self.enc2 = nn.Sequential(*features[2:4])
        self.enc3 = nn.Sequential(*features[4:7])
        self.enc4 = nn.Sequential(*features[7:14])
        self.enc5 = nn.Sequential(*features[14:18])

        self.dec4 = DecoderStage(320, 96, 128)
        self.dec3 = DecoderStage(128, 32, 64)
        self.dec2 = DecoderStage(64, 24, 32)
        self.dec1 = DecoderStage(32, 16, 24)
        self.dec0 = nn.Sequential(
            DepthwiseSeparableConv(24, 16),
            InvertedResidualBlock(16, 16, stride=1, expand_ratio=2),
        )
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def encoder_parameters(self) -> Iterator[nn.Parameter]:
        """Yield pretrained MobileNetV2 encoder parameters for differential LR."""
        for stage in (self.enc1, self.enc2, self.enc3, self.enc4, self.enc5):
            yield from stage.parameters()

    def decoder_parameters(self) -> Iterator[nn.Parameter]:
        """Yield randomly initialized decoder and segmentation head parameters."""
        for stage in (self.dec4, self.dec3, self.dec2, self.dec1, self.dec0, self.head):
            yield from stage.parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standardize [0,1] 4-band input and decode multi-scale flood logits/probs."""
        x_norm = (x - self.norm_mean) / self.norm_std
        s1 = self.enc1(x_norm)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        s5 = self.enc5(s4)

        d4 = self.dec4(s5, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(
            F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False)
        )
        logits = self.head(d0)
        if self.apply_sigmoid:
            return torch.sigmoid(logits)
        return logits


def build_model(
    arch: str,
    in_channels: int = 4,
    apply_sigmoid: bool = False,
    pretrained: bool = True,
) -> nn.Module:
    """Instantiate segmentation U-Net by architecture key ('compact' or 'mobilenetv2')."""
    arch_key = arch.strip().lower()
    if arch_key == "compact":
        return CompactFloodUNet(
            in_channels=in_channels,
            out_channels=1,
            base_channels=32,
            apply_sigmoid=apply_sigmoid,
        )
    if arch_key == "mobilenetv2":
        return MobileNetV2FloodUNet(
            in_channels=in_channels,
            apply_sigmoid=apply_sigmoid,
            pretrained=pretrained,
        )
    raise ValueError(
        f"Unknown model arch '{arch}'; expected 'compact' or 'mobilenetv2'"
    )


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
