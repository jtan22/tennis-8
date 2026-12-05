"""TrackNet encoder-decoder used by the pretrained ball and court weights.

Layer names must match the published checkpoints (yastrebksv/TrackNet and
yastrebksv/TennisCourtDetector), so this mirrors their architecture exactly.
"""

from pathlib import Path

import torch
from torch import nn


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True),
            nn.ReLU(),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TrackNet(nn.Module):
    """Returns raw logits shaped (B, out_channels, H, W) for a (B, in_channels, H, W) input."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        c = _ConvBlock
        self.conv1, self.conv2 = c(in_channels, 64), c(64, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv3, self.conv4 = c(64, 128), c(128, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv5, self.conv6, self.conv7 = c(128, 256), c(256, 256), c(256, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.conv8, self.conv9, self.conv10 = c(256, 512), c(512, 512), c(512, 512)
        self.ups1 = nn.Upsample(scale_factor=2)
        self.conv11, self.conv12, self.conv13 = c(512, 256), c(256, 256), c(256, 256)
        self.ups2 = nn.Upsample(scale_factor=2)
        self.conv14, self.conv15 = c(256, 128), c(128, 128)
        self.ups3 = nn.Upsample(scale_factor=2)
        self.conv16, self.conv17, self.conv18 = c(128, 64), c(64, 64), c(64, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.conv2(self.conv1(x)))
        x = self.pool2(self.conv4(self.conv3(x)))
        x = self.pool3(self.conv7(self.conv6(self.conv5(x))))
        x = self.conv10(self.conv9(self.conv8(x)))
        x = self.conv13(self.conv12(self.conv11(self.ups1(x))))
        x = self.conv15(self.conv14(self.ups2(x)))
        return self.conv18(self.conv17(self.conv16(self.ups3(x))))


def best_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_tracknet(path: Path, in_channels: int, out_channels: int, device: torch.device) -> TrackNet:
    model = TrackNet(in_channels, out_channels)
    # weights_only: the checkpoints come from an untrusted download, so never unpickle arbitrary objects.
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()
