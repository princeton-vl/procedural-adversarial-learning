"""CUDA rasterisation of generated indoor scenes."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..pipeline.camera import Camera

__all__ = [
    "RenderConfig",
    "RenderResult",
    "render_batch",
    "projection_matrix",
    "project_to_pixels",
    "MAX_EXACT_TRIANGLE_ID",
]

MAX_EXACT_TRIANGLE_ID = 1 << 24
LIGHT_DIR = (0.35, -0.55, 0.76)
AMBIENT = 0.35

_CTX_CACHE: dict[str, object] = {}


@dataclass(frozen=True)
class RenderConfig:
    resolution: int | tuple[int, int] = 256
    device: str = "cuda"
    ground: bool = True
    walls: bool = True
    antialias: bool = True
    near: float = 0.05
    far: float = 60.0

    @property
    def hw(self) -> tuple[int, int]:
        r = self.resolution
        h, w = (r, r) if isinstance(r, int) else r
        h, w = int(h), int(w)
        if h < 1 or w < 1:
            raise ValueError(f"resolution must be positive, got {h}x{w}")
        return h, w


@dataclass
class RenderResult:
    """One rendered image set. Row 0 is the top of the frame."""

    rgb: np.ndarray
    instance: np.ndarray
    part: np.ndarray
    depth: np.ndarray
    backend: str = "nvdiffrast"
    scene_index: int = 0
    status: str = "ok"
    instance_meta: dict = field(default_factory=dict)


def projection_matrix(camera: Camera, width: int, height: int, near: float, far: float):
    """Return the OpenGL projection consistent with :meth:`Camera.project`."""
    f = 1.0 / np.tan(0.5 * camera.fov_y)
    aspect = width / height
    return np.array(
        [
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, -(far + near) / (far - near), -2.0 * far * near / (far - near)],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )


def project_to_pixels(camera: Camera, pts_world: np.ndarray, height: int, width: int):
    """Project world points into a top-left-origin render raster."""
    uv, z = camera.project(pts_world)
    scale = height / camera.height
    pixels = np.stack(
        [width * 0.5 + uv[:, 0] * scale, height * 0.5 + uv[:, 1] * scale], 1
    )
    return pixels, z


def _context(device: str):
    import nvdiffrast.torch as dr

    key = str(device)
    if key not in _CTX_CACHE:
        _CTX_CACHE[key] = dr.RasterizeCudaContext(device=torch.device(device))
    return _CTX_CACHE[key]


def render_batch(batch, config: RenderConfig | None = None, **kwargs) -> list[RenderResult]:
    """Render a batch in grouped nvdiffrast range mode."""
    from .render_batched import render_batch_grouped

    return render_batch_grouped(batch, config, **kwargs)
