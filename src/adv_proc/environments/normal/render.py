"""Fixed-camera perspective renderer for the normal-estimation task (batched, no gradients).

A sinusoidal heightfield is ray-marched to its first hit and shaded as a checkerboard
with a Lambertian direct term, cast shadow and ambient.  Outputs the sRGB image, the
world-space normal map and a foreground mask.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

EXTENT = math.pi                      # surface domain is [-pi, pi]^2 (matches env.py)
Z_LO, Z_HI = -3.0, 3.0                # height slab bound (|sum amp| <= 2.4)
CAM = dict(origin=(0.0, -3.4, 5.6), target=(0.0, 0.0, 0.1), up=(0.0, 0.0, 1.0), fov=45.0)
LIGHT_DIR = (0.4, 0.5, -1.0)          # propagation direction (surface->light is -this)
E_DIRECT = 3.0 / math.pi              # directional irradiance / pi (diffuse)
L_AMBIENT = 0.22                      # constant-emitter radiance
GAMMA = 2.2
MARCH_STEPS = 64                      # primary-ray march steps
SHADOW_STEPS = 32                     # shadow-ray march steps


def _norm(v: torch.Tensor) -> torch.Tensor:
    """Unit-normalize along the last axis, guarding the zero vector."""
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def make_rays(
    W: int, H: int, device: torch.device | str, cam: dict = CAM
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed pinhole rays: origin (3,), per-pixel unit directions (H*W, 3)."""
    o = torch.tensor(cam["origin"], device=device)
    fwd = _norm(torch.tensor(cam["target"], device=device) - o)
    right = _norm(torch.linalg.cross(fwd, torch.tensor(cam["up"], device=device)))
    up = torch.linalg.cross(right, fwd)
    t = math.tan(math.radians(cam["fov"]) / 2)
    px = (torch.arange(W, device=device) + 0.5) / W * 2 - 1          # [-1,1], +x right
    py = 1 - (torch.arange(H, device=device) + 0.5) / H * 2          # [-1,1], +y up
    gy, gx = torch.meshgrid(py, px, indexing="ij")                   # (H,W)
    dirs = _norm(gx[..., None] * right * t + gy[..., None] * up * t + fwd)
    return o, dirs.reshape(-1, 3)


def _height(
    amp: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    phase: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    grad: bool = False,
):
    """Analytic h(x,y) (+ dh/dx, dh/dy if grad). amp..(N,K); x,y (N,M)."""
    arg = x[:, None, :] * kx[:, :, None] + y[:, None, :] * ky[:, :, None] + phase[:, :, None]
    a = amp[:, :, None]
    h = (a * torch.sin(arg)).sum(1)
    if not grad:
        return h
    c = a * torch.cos(arg)
    return h, (c * kx[:, :, None]).sum(1), (c * ky[:, :, None]).sum(1)


def _aabb(o: torch.Tensor, dirs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Entry/exit t of each ray through the surface AABB; valid mask."""
    lo = torch.tensor([-EXTENT, -EXTENT, Z_LO], device=dirs.device)
    hi = torch.tensor([EXTENT, EXTENT, Z_HI], device=dirs.device)
    inv = 1.0 / torch.where(dirs.abs() < 1e-9, torch.full_like(dirs, 1e-9), dirs)
    t0 = (lo - o) * inv
    t1 = (hi - o) * inv
    tmin = torch.minimum(t0, t1).amax(-1)
    tmax = torch.maximum(t0, t1).amin(-1)
    return tmin.clamp_min(0.0), tmax, tmax >= tmin.clamp_min(0.0)


def _raycast(
    amp: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    phase: torch.Tensor,
    o: torch.Tensor,
    dirs: torch.Tensor,
    t_enter: torch.Tensor,
    t_exit: torch.Tensor,
    box_ok: torch.Tensor,
    S: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """March each ray; return t_hit (N,M) and hit mask (N,M)."""
    N, M = amp.shape[0], dirs.shape[0]
    dt = (t_exit - t_enter) / (S - 1)                                # (M,)
    t = t_enter.expand(N, M).clone()
    found = torch.zeros(N, M, dtype=torch.bool, device=amp.device)
    t_hit = torch.zeros(N, M, device=amp.device)
    prev_f = None
    for _ in range(S):
        P = o + t[..., None] * dirs                                  # (N,M,3)
        inbox = (P[..., 0].abs() <= EXTENT) & (P[..., 1].abs() <= EXTENT) & box_ok
        h = _height(amp, kx, ky, phase, P[..., 0], P[..., 1])
        f = torch.where(inbox, P[..., 2] - h, torch.full_like(h, 1e9))
        if prev_f is not None:
            cross = (~found) & (prev_f > 0) & (f <= 0)
            frac = prev_f / (prev_f - f).clamp_min(1e-9)
            t_hit = torch.where(cross, t - dt + frac * dt, t_hit)
            found = found | cross
        prev_f = f
        t = t + dt
    return t_hit, found


def _shadow(
    amp: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    phase: torch.Tensor,
    P0: torch.Tensor,
    Ls: torch.Tensor,
    S: int,
) -> torch.Tensor:
    """Hard cast shadow: 1=lit, 0=occluded, marching P0 -> light. P0 (N,M,3), Ls (N,3)."""
    lo = torch.tensor([-EXTENT, -EXTENT, Z_LO], device=P0.device)
    hi = torch.tensor([EXTENT, EXTENT, Z_HI], device=P0.device)
    d = torch.where(Ls.abs() < 1e-9, torch.full_like(Ls, 1e-9), Ls)[:, None, :]   # (N,1,3)
    t_ex = torch.maximum((lo - P0) / d, (hi - P0) / d).amin(-1).clamp_min(0.0)    # (N,M)
    eps = 2e-2
    dt = (t_ex - eps).clamp_min(0.0) / (S - 1)
    occ = torch.zeros(P0.shape[:-1], dtype=torch.bool, device=P0.device)
    t = torch.full_like(t_ex, eps)
    Ls = Ls[:, None, :]
    for _ in range(S):
        Q = P0 + t[..., None] * Ls
        inbox = (Q[..., 0].abs() <= EXTENT) & (Q[..., 1].abs() <= EXTENT)
        h = _height(amp, kx, ky, phase, Q[..., 0], Q[..., 1])
        occ = occ | (inbox & (h > Q[..., 2] + 1e-3))
        t = t + dt
    return (~occ).float()


def _checker(
    x: torch.Tensor,
    y: torch.Tensor,
    theta: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    """Checker mask (True -> colour0). Squares are 0.5 in UV, so a UV range of
    `scale` gives 2*scale squares; parity = frac(u)>0.5 XOR frac(v)>0.5."""
    u = (x + EXTENT) / (2 * EXTENT) - 0.5                            # (N,M)
    v = (y + EXTENT) / (2 * EXTENT) - 0.5
    c, s = torch.cos(theta)[:, None], torch.sin(theta)[:, None]
    ur = (c * u - s * v) * scale[:, None] + offset[:, :1]
    vr = (s * u + c * v) * scale[:, None] + offset[:, 1:]
    return (ur - torch.floor(ur) > 0.5) ^ (vr - torch.floor(vr) > 0.5)


@torch.compile(dynamic=False)
def _core(
    amp: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    phase: torch.Tensor,
    theta: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    light: torch.Tensor,
    W: int,
    H: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-tensor render core: -> img/nrm (N,3,H,W), mask (N,H,W)."""
    N = amp.shape[0]
    o, dirs = make_rays(W, H, amp.device)
    t_en, t_ex, box_ok = _aabb(o, dirs)
    t_hit, mask = _raycast(amp, kx, ky, phase, o, dirs, t_en, t_ex, box_ok, MARCH_STEPS)

    P = o + t_hit[..., None] * dirs                                  # (N,M,3) hit points
    px, py = P[..., 0], P[..., 1]
    _h, hx, hy = _height(amp, kx, ky, phase, px, py, grad=True)
    n = _norm(torch.stack([-hx, -hy, torch.ones_like(hx)], dim=-1))  # (N,M,3) world normal

    L = _norm(-light)                                                # (N,3) surface -> light
    ndotl = (n * L[:, None, :]).sum(-1).clamp_min(0.0)               # (N,M)
    vis = _shadow(amp, kx, ky, phase, P, L, SHADOW_STEPS)

    mask_c = _checker(px, py, theta, scale, offset)                  # (N,M) True->c0
    albedo = torch.where(mask_c[..., None], c0[:, None, :], c1[:, None, :])
    shade = (E_DIRECT * ndotl * vis + L_AMBIENT)[..., None]          # (N,M,1)
    Lo = torch.where(mask[..., None], albedo * shade, torch.full_like(albedo, L_AMBIENT))
    img = Lo.clamp(0, 1) ** (1 / GAMMA)
    n = torch.where(mask[..., None], n, torch.zeros_like(n))
    img = img.reshape(N, H, W, 3).permute(0, 3, 1, 2).contiguous()
    nrm = n.reshape(N, H, W, 3).permute(0, 3, 1, 2).contiguous()
    return img, nrm, mask.reshape(N, H, W)


@torch.no_grad()
def render(
    amp: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    phase: torch.Tensor,
    tex: dict[str, torch.Tensor],
    light: torch.Tensor | None = None,
    W: int = 64,
    H: int = 64,
    ss: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Render a batch. amp..(N,K); tex: dict theta(N,) scale(N,) offset(N,2) c0(N,3) c1(N,3);
    light: per-scene propagation direction (N,3) (surface->light is -light).

    ss>1 supersamples: renders at ss*W x ss*H and average-pools down (anti-aliasing).
    Returns img (N,3,H,W) sRGB in [0,1], normals (N,3,H,W) world-space, mask (N,H,W).
    """
    device = amp.device
    if light is None:
        light = torch.tensor(LIGHT_DIR, device=device).expand(amp.shape[0], 3)
    Wr, Hr = W * ss, H * ss
    img, nrm, mask = _core(amp, kx, ky, phase, tex["theta"], tex["scale"], tex["offset"],
                           tex["c0"], tex["c1"], light, Wr, Hr)
    if ss > 1:
        img = F.avg_pool2d(img, ss)
        nrm = _norm(F.avg_pool2d(nrm, ss).permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        mask = F.avg_pool2d(mask.float()[:, None], ss)[:, 0] > 0.5
        nrm = torch.where(mask[:, None], nrm, torch.zeros_like(nrm))  # zero outside the mask
    return img, nrm, mask
