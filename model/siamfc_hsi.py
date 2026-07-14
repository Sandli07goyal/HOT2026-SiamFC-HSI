"""
SiamFC adapted for hyperspectral input (variable band count).

Reference: Bertinetto et al., "Fully-Convolutional Siamese Networks for
Object Tracking", ECCV Workshops 2016.

Changes vs the original RGB SiamFC:
  1. Input is an (N_bands, H, W) cube instead of (3, H, W).
  2. A `SpectralSqueeze` 1x1 conv (one instance per possible band count:
     15 / 16 / 25) maps N_bands -> C_FIXED before the shared AlexNet trunk.
  3. Everything after the squeeze is identical to vanilla SiamFC (stride 8,
     5 conv layers, cross-correlation response map with learnable scale+bias).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

C_FIXED = 16          # channels fed into the shared backbone after spectral squeeze
SUPPORTED_BANDS = (15, 16, 25)   # band counts seen in the HOTC dataset


class SpectralSqueeze(nn.Module):
    """1x1 conv that maps an arbitrary hyperspectral band count to C_FIXED
    channels. One squeeze layer per band count, rest of network is shared."""

    def __init__(self, supported_bands=SUPPORTED_BANDS, out_channels=C_FIXED):
        super().__init__()
        self.out_channels = out_channels
        self.squeezes = nn.ModuleDict({
            str(n): nn.Sequential(
                nn.Conv2d(n, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            for n in supported_bands
        })

    def forward(self, x):
        n_bands = x.shape[1]
        key = str(n_bands)
        if key not in self.squeezes:
            raise ValueError(
                f"Unsupported band count {n_bands}. "
                f"Add it to SUPPORTED_BANDS or resample to a supported count."
            )
        return self.squeezes[key](x)


class AlexNetEmbedding(nn.Module):
    """Standard SiamFC backbone (total stride = 8), input channels = C_FIXED."""

    def __init__(self, in_channels=C_FIXED):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 96, kernel_size=11, stride=2),
            nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(96, 256, kernel_size=5, groups=2),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(256, 384, kernel_size=3),
            nn.BatchNorm2d(384), nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(384, 384, kernel_size=3, groups=2),
            nn.BatchNorm2d(384), nn.ReLU(inplace=True),
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(384, 256, kernel_size=3, groups=2),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        return x  # (B, 256, h, w)


class SiamFCHSI(nn.Module):
    def __init__(self, supported_bands=SUPPORTED_BANDS):
        super().__init__()
        self.squeeze = SpectralSqueeze(supported_bands, out_channels=C_FIXED)
        self.embedding = AlexNetEmbedding(in_channels=C_FIXED)
        # learnable scale/bias on the correlation response, as in the paper
        self.response_scale = nn.Parameter(torch.tensor(1e-3))
        self.response_bias = nn.Parameter(torch.tensor(0.0))

    def extract_feat(self, cube):
        """cube: (B, N_bands, H, W) -> (B, 256, h, w) embedding."""
        x = self.squeeze(cube)
        return self.embedding(x)

    def xcorr(self, z_feat, x_feat):
        """Depthwise cross-correlation of exemplar features against a batch
        of search features (used at inference with multiple scales)."""
        b, c, hz, wz = z_feat.shape
        _, _, hx, wx = x_feat.shape
        # group conv trick: treat exemplar as the conv kernel for each item
        out = F.conv2d(
            x_feat.reshape(1, b * c, hx, wx),
            z_feat.reshape(b * c, 1, hz, wz),
            groups=b * c,
        )
        out = out.reshape(b, c, out.shape[-2], out.shape[-1]).sum(dim=1, keepdim=True)
        return out * self.response_scale + self.response_bias  # (B, 1, h, w)

    def forward(self, z_cube, x_cube):
        """Training forward: z_cube = exemplar batch, x_cube = search batch,
        both same band count within a batch."""
        z_feat = self.extract_feat(z_cube)
        x_feat = self.extract_feat(x_cube)
        return self.xcorr(z_feat, x_feat)