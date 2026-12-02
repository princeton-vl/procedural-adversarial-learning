"""The three architectures: a U-Net, a ViT with the same dense output, and the U-Net
encoder under a global head for pose.

All normalisation is GroupNorm or LayerNorm, so outputs do not depend on batch
composition.
"""

from __future__ import annotations

import torch
from torch import nn

MAX_GROUPS = 32


def _norm(c: int) -> nn.GroupNorm:
    """GroupNorm over `c` channels; groups = largest power of two <= `MAX_GROUPS` dividing `c`."""
    g = MAX_GROUPS
    while c % g != 0:
        g //= 2
    return nn.GroupNorm(g, c)


class DoubleConv(nn.Module):
    """Conv-GN-ReLU twice."""

    def __init__(self, i: int, o: int):
        super().__init__()
        layers = []
        for a, b in ((i, o), (o, o)):
            layers += [nn.Conv2d(a, b, 3, padding=1, padding_mode="reflect"),
                       _norm(b), nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """Frames -> `out_ch` channels per pixel. `levels` is the number of pooling stages.

    `normalize` divides the output by its channel norm (a unit-vector field); turn it off
    for a logit head.
    """

    def __init__(self, in_ch: int = 3, base: int = 64, levels: int = 2,
                 out_ch: int = 3, normalize: bool = True):
        super().__init__()
        if levels not in (2, 3, 4):
            raise ValueError(f"levels must be 2, 3 or 4 (got {levels})")
        self.levels = levels
        self.normalize = bool(normalize)
        self.d1 = DoubleConv(in_ch, base)
        self.d2 = DoubleConv(base, base * 2)
        self.d3 = DoubleConv(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.u2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.u1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)
        if levels >= 3:
            self.d4 = DoubleConv(base * 4, base * 8)
            self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
            self.u3 = DoubleConv(base * 8, base * 4)
        if levels >= 4:
            self.d5 = DoubleConv(base * 8, base * 16)
            self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
            self.u4 = DoubleConv(base * 16, base * 8)

    def forward(self, x):
        c1 = self.d1(x)
        c2 = self.d2(self.pool(c1))
        c3 = self.d3(self.pool(c2))
        if self.levels >= 3:
            c4 = self.d4(self.pool(c3))
            if self.levels >= 4:
                c5 = self.d5(self.pool(c4))
                c4 = self.u4(torch.cat([self.up4(c5), c4], dim=1))
            c3 = self.u3(torch.cat([self.up3(c4), c3], dim=1))
        u2 = self.u2(torch.cat([self.up2(c3), c2], dim=1))
        u1 = self.u1(torch.cat([self.up1(u2), c1], dim=1))
        n = self.out(u1)
        if not self.normalize:
            return n
        return n / n.norm(dim=1, keepdim=True).clamp_min(1e-6)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, mlp_ratio: int = 4):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(),
                                 nn.Linear(mlp_ratio * d, d))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    """Patchify, N transformer blocks, one linear head per token back to its patch.

    Drop-in for `UNet`: same forward signature, same `normalize` contract.
    """

    def __init__(self, in_ch: int = 3, img: int = 64, patch: int = 4, d: int = 192,
                 depth: int = 4, heads: int = 6, mlp_ratio: int = 4,
                 out_ch: int = 3, normalize: bool = True):
        super().__init__()
        if img % patch != 0:
            raise ValueError(f"image size {img} must be a multiple of patch {patch}")
        self.patch, self.g, self.oc = patch, img // patch, out_ch
        self.normalize = bool(normalize)
        self.embed = nn.Conv2d(in_ch, d, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, self.g * self.g, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, patch * patch * out_ch)

    def forward(self, x):
        B = x.shape[0]
        t = self.embed(x).flatten(2).transpose(1, 2)
        t = t + self.pos
        for blk in self.blocks:
            t = blk(t)
        o = self.head(self.norm(t))
        g, p, oc = self.g, self.patch, self.oc
        o = o.view(B, g, g, p, p, oc).permute(0, 5, 1, 3, 2, 4).reshape(B, oc, g * p, g * p)
        if not self.normalize:
            return o
        return o / o.norm(dim=1, keepdim=True).clamp_min(1e-6)


class UNetGlobal(nn.Module):
    """Frames -> `out_ch` numbers for the whole image: the U-Net encoder, no decoder.

    The encoder layers share names and widths with `UNet`. The output is unnormalised
    (for pose: camera-frame metres and visibility logits).
    """

    def __init__(self, in_ch: int = 3, base: int = 32, levels: int = 4,
                 out_ch: int = 68):
        super().__init__()
        if levels not in (2, 3, 4):
            raise ValueError(f"levels must be 2, 3 or 4 (got {levels})")
        self.levels = levels
        self.d1 = DoubleConv(in_ch, base)
        self.d2 = DoubleConv(base, base * 2)
        self.d3 = DoubleConv(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        if levels >= 3:
            self.d4 = DoubleConv(base * 4, base * 8)
        if levels >= 4:
            self.d5 = DoubleConv(base * 8, base * 16)
        c = base * 2 ** levels
        self.width, self.out_ch = c, int(out_ch)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(c, c), nn.GroupNorm(1, c), nn.ReLU(inplace=True),
            nn.Linear(c, self.out_ch),
        )

    def encode(self, x):
        """The bottleneck feature map, before pooling."""
        x = self.d1(x)
        x = self.d2(self.pool(x))
        x = self.d3(self.pool(x))
        if self.levels >= 3:
            x = self.d4(self.pool(x))
        if self.levels >= 4:
            x = self.d5(self.pool(x))
        return x

    def forward(self, x):
        return self.head(self.encode(x))
