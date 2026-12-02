"""3-D human pose over the indoor scene generator: P = [0,1]^49 -> one posed person.

    input                (N, 3, H, W)  float32 in [0, 1]   the RGB render
    tgt["keypoints"]     (N, 17, 3)    float32 metres      COCO-17, CAMERA frame
    tgt["visible"]       (N, 17)       float32 in {0, 1}   per-keypoint visibility

Keypoints are in the camera frame (+X right, +Y up, looking down -Z) and are not
root-relative; the loss and metric subtract the pelvis. `visible` means in-frame and
unoccluded. A scene with no placed person gets all-zero keypoints and visibility.
"""

from __future__ import annotations

import numpy as np
import torch

from ..base import Environment

#: 3 global + 3 human slot + 3 x 8 furniture slots + 14 human identity/pose + 4 camera
#: + 1 room appearance. Checked against the generator at construction.
DIM = 49

#: Exactly one person per scene, in slot 0 so it is placed first.
N_HUMANS = 1
HUMAN_SLOT = 0
N_KEYPOINTS = 17

#: The 17 COCO points, in order; checked against `_gen.human.labels.COCO17`.
COCO17 = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

KEYPOINTS_KEY = "keypoints"
VISIBLE_KEY = "visible"

DEFAULT_RES = 256
DEFAULT_TAU = 0.4                  # occlusion-ledger threshold (not part of u)
from ..indoor._gen.pipeline.batch import DEFAULT_WORKERS  # scene-axis CPU processes


class HumanPoseEnvironment(Environment):
    """P = [0,1]^49 -> (RGB image, camera-frame COCO-17 keypoints, visibility).

    Scene generation runs on the CPU; the body model and rasterisation run on the GPU.
    """

    C = DIM

    def __init__(
        self,
        res: int = DEFAULT_RES,
        tau: float = DEFAULT_TAU,
        workers: int = DEFAULT_WORKERS,
        device: torch.device | str = "cpu",
    ) -> None:
        if res <= 0:
            raise ValueError(f"res must be positive, got {res}")
        if tau <= 0:
            raise ValueError(f"tau must be positive, got {tau}")
        if workers <= 0:
            raise ValueError(f"workers must be positive, got {workers}")
        self.res = res
        self.tau = tau
        self.workers = workers
        self.device = torch.device(device)
        self._require_contract()
        #: 255 as a 0-dim tensor; see the division in `generate`.
        self._u8_scale = torch.tensor(255.0, dtype=torch.float32, device=self.device)
        self._kp_index: list[int] | None = None
        #: Cumulative count of scenes with no person.
        self.n_person_free = 0
        self.n_generated = 0

    def _require_contract(self) -> None:
        """Check the generator semantics this wrapper assumes but does not decode."""
        from ..indoor._gen.human import labels as hl
        from ..indoor._gen.tasks import pose as hp

        if int(hp.PARAM_DIM) != DIM:
            raise RuntimeError(
                f"the generator's PARAM_DIM is {int(hp.PARAM_DIM)}, not the contracted "
                f"{DIM}; a `u` of either dimension would be accepted and mean something "
                f"different")
        if (int(hp.MAX_HUMANS), int(hp.MIN_HUMANS)) != (N_HUMANS, N_HUMANS):
            raise RuntimeError(
                f"the generator puts {int(hp.MIN_HUMANS)}..{int(hp.MAX_HUMANS)} people "
                f"in a scene, not exactly {N_HUMANS}; single-person direct coordinate "
                f"regression is not well posed for more than one, and this wrapper "
                f"would silently keep only the first")
        classes = [s.class_name for s in hp.decode(np.full(DIM, 0.5)).slots]
        if classes[HUMAN_SLOT] != "human" or classes.count("human") != N_HUMANS:
            raise RuntimeError(
                f"the generator's slot classes are {classes}: the human is not pinned to "
                f"slot {HUMAN_SLOT}, so it no longer gets first pick of the placement "
                f"cells and person-free scenes come back")
        if tuple(hl.COCO17) != COCO17:
            raise RuntimeError(
                f"the generator's COCO-17 set/order is {tuple(hl.COCO17)}, not the "
                f"contracted {COCO17}; every target would be permuted, and the hip "
                f"indices a root-relative reduction is built from would name other "
                f"joints")
        if float(hp.TASK.tau) != DEFAULT_TAU:
            raise RuntimeError(f"the generator's default tau is "
                               f"{float(hp.TASK.tau)}, not the contracted "
                               f"{DEFAULT_TAU}")

    @property
    def _human_device(self) -> str:
        return "cuda"

    @property
    def _render_config(self):
        """The generator's CUDA render configuration."""
        from ..indoor._gen.render.render import RenderConfig

        return RenderConfig(resolution=self.res, device="cuda")

    def _labels(self) -> list[str]:
        """anny's full regressed-joint label list, which `scene_person_labels` names."""
        from ..indoor._gen.human import bank as human_bank

        return human_bank.bank(device=self._human_device).keypoint_labels

    def keypoint_index(self) -> list[int]:
        """Indices of the 17 COCO points inside anny's regressed joints (resolved lazily)."""
        if self._kp_index is None:
            labels = self._labels()
            missing = [n for n in COCO17 if n not in labels]
            if missing:
                raise RuntimeError(f"the installed body model regresses {len(labels)} "
                                   f"joints and none of them are {missing}")
            self._kp_index = [labels.index(n) for n in COCO17]
        return self._kp_index

    def generate(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """g(u): (N,49) in [0,1] -> image (N,3,H,W), keypoints (N,17,3), visible (N,17).

        Out-of-cube values are clamped.
        """
        from ..indoor._gen.human.labels import scene_person_labels
        from ..indoor._gen.pipeline.batch import generate_batch
        from ..indoor._gen.render.render import render_batch
        from ..indoor._gen.tasks.pose import TASK

        if x.ndim != 2 or x.shape[1] != self.C:
            raise ValueError(f"expected (N, {self.C}) params, got {tuple(x.shape)}")
        u = x.detach().to("cpu", torch.float64).clamp_(0.0, 1.0).numpy()
        idx = self.keypoint_index()
        # With workers=1 the generator's `torch.set_num_threads(1)` runs in this process;
        # restore the host setting.
        threads = torch.get_num_threads()
        try:
            batch = generate_batch(u, TASK, tau=self.tau, workers=self.workers,
                                   human_device=self._human_device)
            results = render_batch(batch, self._render_config)
        finally:
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)

        if len(results) != len(u) or any(r is None for r in results):
            missing = [i for i, r in enumerate(results) if r is None]
            raise RuntimeError(
                f"generator returned {len(results)} images for {len(u)} params with "
                f"{len(missing)} empty (rows {missing[:8]}); every u must render")

        n = len(results)
        labels = self._labels()
        rgb = np.stack([r.rgb for r in results])              # (N,H,W,3) uint8
        kp = np.zeros((n, N_KEYPOINTS, 3), dtype=np.float32)
        vis = np.zeros((n, N_KEYPOINTS), dtype=np.float32)
        for i, render in enumerate(results):
            people = scene_person_labels(batch.scenes[i], render, labels, i)
            if not people:
                # No person placed.
                self.n_person_free += 1
                continue
            if len(people) != N_HUMANS:
                raise RuntimeError(
                    f"scene {i} placed {len(people)} people; the contract check proved "
                    f"the generator makes exactly {N_HUMANS} per scene, so this is a "
                    f"drift the target shape cannot express")
            pl = people[0]
            kp[i] = pl.keypoints_cam[idx].astype(np.float32)
            vis[i] = pl.visible[idx].astype(np.float32)
        self.n_generated += n

        # The divisor must be a device tensor: CUDA `div_` by a Python float is a
        # reciprocal multiply and is not correctly rounded.
        images = (torch.from_numpy(rgb).to(self.device)
                  .permute(0, 3, 1, 2).to(torch.float32).div_(self._u8_scale))
        return images, {KEYPOINTS_KEY: torch.from_numpy(kp).to(self.device),
                        VISIBLE_KEY: torch.from_numpy(vis).to(self.device)}
