"""Parameter space P and the deterministic renderer g: P -> U (d = 25).

p in [0,1]^d decodes to a sinusoidal heightfield, a directional light and a
checkerboard texture; `render` ray-casts it to an RGB image, a world-space normal map
and a foreground mask.  There is no internal RNG.

Layout of the normalized vector (K = MAX_WAVES = 3, so d = 25):
  [0]              n_waves selector -> {1..K}
  [1 .. 1+4K)      per wave: amp, kx, ky, phase   (K each, in that order)
  [1+4K]           light azimuth (deg)
  [1+4K+1]         light elevation (deg)
  [1+4K+2]         texture scale (checker squares across)
  [1+4K+3]         texture rotation
  [1+4K+4 .. +2)   texture offset (u, v)
  [.. +3)          checker colour0 (rgb, light square)
  [.. +3)          checker colour1 (rgb, dark square)

Permuting this layout invalidates stored parameter vectors.
"""

from __future__ import annotations

import math

import torch

from ..base import Environment
from .render import render

# The decoder's ranges.
MAX_WAVES = 3                      # K: fixed wave slots; n_waves in {1..K}
AMP_LO, AMP_HI = 0.3, 0.8
K_MAX = 3.0                        # spatial frequency box [-K_MAX, K_MAX]
EL_LO, EL_HI = 20.0, 60.0          # light elevation (degrees)
TEX_SCALE_LO, TEX_SCALE_HI = 5.0, 13.0
C_LIGHT_LO, C_LIGHT_HI = 0.6, 0.95     # light checker squares (guarantees contrast)
C_DARK_LO, C_DARK_HI = 0.05, 0.30      # dark checker squares
DIM = 1 + 4 * MAX_WAVES + 2 + 4 + 6    # = 25

#: Default resolution and supersampling.
DEFAULT_RES = 64
DEFAULT_SS = 2                     # supersample factor (anti-aliasing)

#: Keys of the target dict returned by `NormalEnvironment.generate`.
NORMAL_KEY = "normal"
MASK_KEY = "mask"


def _lin(u: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Affine map of a normalized coordinate in [0,1] onto [lo, hi]."""
    return lo + (hi - lo) * u


def decode(p: torch.Tensor) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
]:
    """Normalized (N,25) -> wave params (N,K each), light dir (N,3), texture dict."""
    K = MAX_WAVES
    device = p.device
    n_waves = torch.floor(1 + p[:, 0] * K).clamp(1, K)
    i = 1
    amp = _lin(p[:, i:i + K], AMP_LO, AMP_HI)
    kx = _lin(p[:, i + K:i + 2 * K], -K_MAX, K_MAX)
    ky = _lin(p[:, i + 2 * K:i + 3 * K], -K_MAX, K_MAX)
    phase = _lin(p[:, i + 3 * K:i + 4 * K], 0.0, 2 * math.pi)
    i += 4 * K
    active = (torch.arange(K, device=device)[None, :] < n_waves[:, None]).float()
    amp = amp * active                                     # gate inactive waves

    az = torch.deg2rad(_lin(p[:, i], 0.0, 360.0))
    el = torch.deg2rad(_lin(p[:, i + 1], EL_LO, EL_HI))
    i += 2
    s2l = torch.stack([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()], dim=-1)
    light = -s2l                                           # propagation dir

    tex = dict(
        scale=_lin(p[:, i], TEX_SCALE_LO, TEX_SCALE_HI),
        theta=_lin(p[:, i + 1], 0.0, math.pi),
        offset=p[:, i + 2:i + 4],
        c0=_lin(p[:, i + 4:i + 7], C_LIGHT_LO, C_LIGHT_HI),
        c1=_lin(p[:, i + 7:i + 10], C_DARK_LO, C_DARK_HI),
    )
    return amp, kx, ky, phase, light, tex


class NormalEnvironment(Environment):
    """Normal estimation over a checkerboard-textured sinusoidal heightfield, p in [0,1]^25.

    `generate` moves its input to `device` and renders there.
    """

    C = DIM

    def __init__(
        self,
        res: int = DEFAULT_RES,
        ss: int = DEFAULT_SS,
        device: torch.device | str = "cpu",
    ) -> None:
        if res <= 0:
            raise ValueError(f"res must be positive, got {res}")
        if ss <= 0:
            raise ValueError(f"ss must be positive, got {ss}")
        self.res = res
        self.ss = ss
        self.device = torch.device(device)

    def generate(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """g(p): (N,25) in [0,1] -> sRGB image (N,3,H,W) and targets.

        Returns:
            (img, {"normal": (N,3,H,W) world-space normals, "mask": (N,H,W) bool
            foreground mask}). Normals are zero outside the mask.
        """
        p = x.to(self.device)
        amp, kx, ky, phase, light, tex = decode(p)
        img, nrm, mask = render(
            amp, kx, ky, phase, tex, light=light, W=self.res, H=self.res, ss=self.ss
        )
        return img, {NORMAL_KEY: nrm, MASK_KEY: mask}
