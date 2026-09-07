"""
MobileNetV2 (depthwise) backbone + anchor-free center-point detection head.

Architecture decisions this mirrors (see RV1103_Pipeline/PIPELINE.md for the
full on-device-side reasoning):
  - depthwise-separable convolutions throughout (MobileNetV2-style) to stay
    cheap enough for RV1103's 0.5 TOPS NPU
  - anchor-free, center-point head (heatmap + offset + size), not an
    anchor-box detector - single class (human), no need for anchor tuning
  - output stride 16 (not 8) - keeps the on-device decode grid small
    (16x12=192 cells vs 768), a deliberate compute/precision tradeoff
  - single 256x192x1 grayscale input, matching TC001's native output
    (RESEARCH/MEMORY/MEMORY_BUDGET.md - 48KB frame = 1 byte/pixel)

NOTE: input orientation (256x192 vs 192x256) has an open, unresolved
conflict with the existing labeled dataset - see rv1103_project_context.md.
INPUT_WIDTH/INPUT_HEIGHT below may need swapping once that's settled.
"""

import torch
import torch.nn as nn

INPUT_WIDTH = 256
INPUT_HEIGHT = 192
INPUT_CHANNELS = 1
OUTPUT_STRIDE = 16
GRID_W = INPUT_WIDTH // OUTPUT_STRIDE   # 16
GRID_H = INPUT_HEIGHT // OUTPUT_STRIDE  # 12


def depthwise_separable_conv(in_ch, out_ch, stride=1):
    """Depthwise conv (per-channel) + pointwise conv (1x1, channel mixing) -
    the MobileNet building block, far cheaper than a full 3x3 conv."""
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
        nn.BatchNorm2d(in_ch),
        nn.ReLU6(inplace=True),
        nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU6(inplace=True),
    )


class MobileNetV2Backbone(nn.Module):
    """Depthwise backbone, downsamples by exactly OUTPUT_STRIDE (16) total.
    Not the full ImageNet MobileNetV2 (no inverted residuals / expansion
    ratio here) - a slimmed-down version sized for this project's single
    class and small input, not a pretrained-weights-compatible copy."""

    def __init__(self, in_channels=INPUT_CHANNELS):
        super().__init__()
        # stem: stride 2 (256x192 -> 128x96)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
        )
        # 4 more stride-2 stages -> total downsample 2*2*2*2*2 = 32... too much.
        # We need total stride 16 = 2^4, stem already used one factor of 2,
        # so 3 more stride-2 stages + 1 stride-1 stage.
        self.stage1 = depthwise_separable_conv(16, 32, stride=2)   # 128x96 -> 64x48
        self.stage2 = depthwise_separable_conv(32, 64, stride=2)   # 64x48  -> 32x24
        self.stage3 = depthwise_separable_conv(64, 96, stride=2)   # 32x24  -> 16x12  (stride 16 reached)
        self.stage4 = depthwise_separable_conv(96, 96, stride=1)   # 16x12  -> 16x12  (feature refinement, no further downsample)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x  # (N, 96, GRID_H, GRID_W)


class CenterPointHead(nn.Module):
    """Per grid cell: 1 heatmap channel (person-center confidence),
    2 offset channels (sub-cell x/y refinement), 2 size channels (w/h).
    5 output channels total, one shared feature trunk, per-head 1x1 conv."""

    def __init__(self, in_channels=96, head_channels=64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, head_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU6(inplace=True),
        )
        self.heatmap = nn.Conv2d(head_channels, 1, kernel_size=1)
        self.offset = nn.Conv2d(head_channels, 2, kernel_size=1)
        self.size = nn.Conv2d(head_channels, 2, kernel_size=1)

    def forward(self, x):
        x = self.trunk(x)
        heatmap = torch.sigmoid(self.heatmap(x))  # 0..1, matches on-device PIPELINE_HEATMAP_THRESHOLD comparison
        offset = self.offset(x)
        size = self.size(x)
        return heatmap, offset, size


class RV1103DetectionModel(nn.Module):
    """Full model: backbone + head. forward() returns (heatmap, offset, size)
    as three separate tensors - matches pipeline.c's n_output being queried
    at runtime rather than assumed (see PIPELINE.md, "output tensor
    count/layout not yet decided")."""

    def __init__(self):
        super().__init__()
        self.backbone = MobileNetV2Backbone()
        self.head = CenterPointHead()

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)


if __name__ == "__main__":
    model = RV1103DetectionModel()
    dummy_input = torch.randn(1, INPUT_CHANNELS, INPUT_HEIGHT, INPUT_WIDTH)  # NCHW for PyTorch
    heatmap, offset, size = model(dummy_input)
    print(f"input:   {tuple(dummy_input.shape)}")
    print(f"heatmap: {tuple(heatmap.shape)}  (expected 1,1,{GRID_H},{GRID_W})")
    print(f"offset:  {tuple(offset.shape)}   (expected 1,2,{GRID_H},{GRID_W})")
    print(f"size:    {tuple(size.shape)}     (expected 1,2,{GRID_H},{GRID_W})")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"total parameters: {n_params:,}")
