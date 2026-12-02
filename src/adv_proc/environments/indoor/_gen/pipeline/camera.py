"""The scene's deterministic pinhole camera, fixed before placement.

World frame is ``+X`` right, ``+Y`` depth, ``+Z`` up, floor at ``z = 0``.

The camera sits on a ray of fixed *pitch* leaving the look-at point::

    d   = (sin(az) cos(p), -cos(az) cos(p), sin(p))    unit, p = pitch
    eye = target + r * d

With ``f = 0.5 * H / tan(fov_y / 2)`` a world offset of ``s`` metres across the view
direction at the target's depth projects to ``f * s / r`` pixels, so requiring the frame
to be exactly ``extent`` metres across **at the look-at plane** inverts to

    r = 0.5 * extent / tan(fov_y / 2)

``extent`` sets the on-screen scale at the subject's depth; ``fov_y`` sets perspective.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "Camera",
    "make_camera",
    "IMAGE_WIDTH",
    "IMAGE_HEIGHT",
]

IMAGE_WIDTH = 512
IMAGE_HEIGHT = 512

_UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class Camera:
    position: np.ndarray  # (3,)
    target: np.ndarray  # (3,)
    view: np.ndarray  # (4, 4) world -> camera
    fov_y: float
    width: int
    height: int

    @property
    def focal_px(self) -> float:
        return 0.5 * self.height / np.tan(0.5 * self.fov_y)

    def project(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project ``(N, 3)`` world points.

        Returns ``(uv, z_cam)`` where ``uv`` is ``(N, 2)`` pixel coordinates
        (origin at the image centre, ``+u`` right, ``+v`` down) and ``z_cam`` is the
        positive distance in front of the camera.  Points at or behind the camera
        plane get ``z_cam <= 0`` and their ``uv`` must not be trusted.
        """
        p = np.asarray(pts_world, dtype=np.float64)
        pc = p @ self.view[:3, :3].T + self.view[:3, 3]
        z = -pc[:, 2]  # camera looks down -Z
        safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
        f = self.focal_px
        u = f * pc[:, 0] / safe
        v = -f * pc[:, 1] / safe
        return np.stack([u, v], axis=1), z

    def contains_rect(self, rect: np.ndarray) -> np.ndarray:
        """Are ``(..., 4)`` screen AABBs ``[u0, v0, u1, v1]`` wholly inside the frame?

        ``rect`` is in the centred pixel coordinates of :meth:`project`.
        """
        r = np.asarray(rect, dtype=np.float64)
        hw, hh = 0.5 * self.width, 0.5 * self.height
        return (
            (r[..., 0] >= -hw)
            & (r[..., 1] >= -hh)
            & (r[..., 2] <= hw)
            & (r[..., 3] <= hh)
        )


def make_camera(
    target,
    azimuth: float,
    *,
    pitch: float,
    fov_y: float,
    extent: float,
    width: int = IMAGE_WIDTH,
    height: int = IMAGE_HEIGHT,
) -> Camera:
    """The scene camera, looking at the ``(3,)`` world point ``target``.

    It stands off along elevation ``pitch`` and ``azimuth`` (0 = looking along ``+Y``)
    at the distance that makes the frame ``extent`` metres across at the look-at plane.
    It does not depend on where objects land.
    """
    t = np.asarray(target, dtype=np.float64).reshape(-1)
    if t.shape != (3,):
        raise ValueError(f"target must be a (3,) world point, got {np.shape(target)}")
    pitch = float(pitch)
    fov_y = float(fov_y)
    extent = float(extent)
    if not (0.0 < fov_y < np.pi):
        raise ValueError(f"fov_y must lie in (0, pi), got {fov_y}")
    if not (-0.5 * np.pi < pitch < 0.5 * np.pi):
        raise ValueError(f"pitch must lie in (-pi/2, pi/2), got {pitch}")
    if extent <= 0.0:
        raise ValueError(f"extent must be positive, got {extent}")
    if width < 1 or height < 1:
        raise ValueError(f"image size must be positive, got {width}x{height}")

    cp, sp = np.cos(pitch), np.sin(pitch)
    d = np.array([np.sin(azimuth) * cp, -np.cos(azimuth) * cp, sp])
    # Half the frame subtends tan(fov/2) * r metres at the target plane.
    r = 0.5 * extent / np.tan(0.5 * fov_y)
    pos = t + r * d
    return Camera(
        position=pos,
        target=t,
        view=_look_at(pos, t, _UP),
        fov_y=fov_y,
        width=int(width),
        height=int(height),
    )


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    fwd = target - eye
    n = np.linalg.norm(fwd)
    if n < 1e-9:
        raise ValueError("degenerate look-at: eye == target")
    fwd = fwd / n
    right = np.cross(fwd, up)
    rn = np.linalg.norm(right)
    if rn < 1e-9:
        raise ValueError("degenerate look-at: view direction parallel to up")
    right = right / rn
    true_up = np.cross(right, fwd)
    m = np.eye(4)
    m[0, :3] = right
    m[1, :3] = true_up
    m[2, :3] = -fwd
    m[:3, 3] = -m[:3, :3] @ eye
    return m
