# ---------------------------------------------------------------------------
# VENDORED EXTRACT: only the operations this package calls; kept bodies unmodified.
#
# Mirrors the procfunc (PyPI, 0.35) dining-chair operations used by
# Infinigen-2 (github.com/princeton-vl/infinigen, src/infinigen2 @ 3f58bb8).
# ---------------------------------------------------------------------------
"""Torch versions of the procfunc / Blender geometry-node operations used by the
Infinigen-2 dining chair. Conventions follow Blender 4.2:

  * `curve_circle(N, r)`  -> N points at angle 2*pi*i/N starting at (r, 0, 0), CCW
  * `mesh_grid(nx, ny)`   -> verts on [-.5,.5]^2, index = ix*ny + iy (x slowest),
                             quads [i, i+ny, i+ny+1, i+1]
"""

import numpy as np
import torch

DEFAULT_DTYPE = torch.float32


def _t(x, device, dtype=DEFAULT_DTYPE):
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# curve ops
# ---------------------------------------------------------------------------


def circle_profile(resolution: int, radius: float, device, dtype=DEFAULT_DTYPE):
    """`pf.nodes.geo.curve_circle(resolution, radius)` -- CCW from (r, 0, 0)."""
    ang = (
        torch.arange(resolution, device=device, dtype=dtype)
        * (2.0 * np.pi / resolution)
    )
    return torch.stack(
        [radius * torch.cos(ang), radius * torch.sin(ang), torch.zeros_like(ang)], -1
    )


# ---------------------------------------------------------------------------
# mesh ops
# ---------------------------------------------------------------------------


def grid_quads(nx: int, ny: int, device):
    """Quad indices of `pf.nodes.geo.mesh_grid(vertices_x=nx, vertices_y=ny)`."""
    ix = torch.arange(nx - 1, device=device)
    iy = torch.arange(ny - 1, device=device)
    i = (ix[:, None] * ny + iy[None, :]).reshape(-1)
    return torch.stack([i, i + ny, i + ny + 1, i + 1], -1)


def quads_to_tris(q):
    return torch.cat([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 0)


def frames_from_tangent(tan):
    """Minimal-rotation frame taking +Z to each tangent; identity for a vertical tangent,
    as in Blender's `curve_to_mesh`."""
    device, dtype = tan.device, tan.dtype
    z = _t((0.0, 0.0, 1.0), device, dtype).expand_as(tan)
    v = torch.cross(z, tan, dim=-1)
    c = (z * tan).sum(-1, keepdim=True)
    s2 = (v * v).sum(-1, keepdim=True)
    # Rodrigues for the rotation z -> tan; for s2 ~ 0 fall back to identity/flip
    eye = torch.eye(3, device=device, dtype=dtype).expand(tan.shape[0], 3, 3)
    vx = torch.zeros(tan.shape[0], 3, 3, device=device, dtype=dtype)
    vx[:, 0, 1] = -v[:, 2]
    vx[:, 0, 2] = v[:, 1]
    vx[:, 1, 0] = v[:, 2]
    vx[:, 1, 2] = -v[:, 0]
    vx[:, 2, 0] = -v[:, 1]
    vx[:, 2, 1] = v[:, 0]
    k = ((1.0 - c) / s2.clamp(min=1e-12))[:, :, None]
    R = eye + vx + k * (vx @ vx)
    degenerate = (s2[:, 0] < 1e-12)[:, None, None]
    flip = torch.diag_embed(
        torch.stack(
            [
                torch.ones_like(c[:, 0]),
                torch.ones_like(c[:, 0]),
                torch.sign(c[:, 0] + 1e-30),
            ],
            -1,
        )
    )
    R = torch.where(degenerate, flip, R)
    return R[:, :, 0], R[:, :, 1]  # x axis, y axis

