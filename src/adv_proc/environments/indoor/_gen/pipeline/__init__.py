"""The layout-agnostic pipeline: ``u`` -> room, camera, placed slots, batched scenes.

Shared by every :class:`~.params.Task`; per-layout decoders live in :mod:`.._gen.tasks`
and geometry in :mod:`.._gen.shapes`.

    params      the discretisation convention, ``SlotParams`` / ``SceneParams``, ``Task``
    camera      the closed-form look-at, built from ``u`` before any object exists
    hilbert     the space-filling cell order placement scans
    occlusion   the projected-bounding-box crowding ledger
    layout      sequential placement against that ledger
    scene       one ``u`` -> one ``Scene``
    batch       many ``u`` -> many ``Scene``, over a process pool
    fastgen     the batched geometry path ``batch`` calls
"""

from .params import SceneParams, SlotParams, Task
from .camera import Camera, make_camera
from .layout import LayoutConfig
from .scene import Scene, generate_scene
from .batch import DEFAULT_WORKERS, generate_batch

__all__ = [
    "Camera",
    "DEFAULT_WORKERS",
    "LayoutConfig",
    "Scene",
    "SceneParams",
    "SlotParams",
    "Task",
    "generate_batch",
    "generate_scene",
    "make_camera",
]
