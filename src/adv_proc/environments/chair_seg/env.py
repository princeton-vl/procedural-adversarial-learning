"""Chair segmentation over the indoor scene generator, at 69-D and at 13-D.

Both return an RGB render (N, 3, H, W) in [0, 1] and tgt["chair"] (N, 1, H, W) in {0, 1},
the visible chair pixels read off the z-buffered part buffer (part ids 2, 3, 4).

69-D layout (3 global + 8 typed slots x 8 + camera pitch + room appearance):

    u[0], u[1]        room width, depth
    u[2]              camera azimuth
    u[3 + 8*i + 0]    class      (4 equal bins: chair / table / desk / cube)
    u[3 + 8*i + 1]    placement  (Hilbert floor coordinate, snapped to a valid cell)
    u[3 + 8*i + 2]    yaw
    u[3 + 8*i + 3]    style      (discrete form, at Infinigen's probabilities)
    u[3 + 8*i + 4]    shape 1    (chair / table / desk: tied measurements; cube: size)
    u[3 + 8*i + 5]    shape 2    (chair / table / desk: tied measurements; cube: form)
    u[3 + 8*i + 6]    appearance (renderer-only colour, light to dark)
    u[3 + 8*i + 7]    tilt       ([0, 20] deg lean about the object's local +X)
    u[67]             camera pitch ([6, 26] deg)
    u[68]             room appearance (floor light to dark; walls loop 3x)

13-D layout: u[0..2] as above, u[3..10] one slot in the order above, u[11] camera pitch,
u[12] room appearance. The room spans (2.2, 2.9) m, the class bins give chair 1/2 and the
others 1/6 each, and a cell is refused unless 60% of the object's screen rectangle is in
frame. Scenes without a chair have an all-negative target; slots that fail to place are
dropped. Neither layout may be permuted without invalidating stored parameter vectors.
"""

from __future__ import annotations

import numpy as np
import torch

from ..base import Environment

#: Global part ids of seat / back / base in `indoor._gen.shapes.ids.GLOBAL_PARTS`.
CHAIR_PART_IDS = (2, 3, 4)

CHAIR_KEY = "chair"

DIM = 69
DIM_SINGLE = 13

DEFAULT_RES = 256
DEFAULT_TAU = 0.6                  # the external occlusion-ledger threshold, NOT in u
from ..indoor._gen.pipeline.batch import DEFAULT_WORKERS  # shared: scene-axis CPU processes


class _ChairBase(Environment):
    """Shared knobs, render config and part-buffer target; subclasses set the layout."""

    C: int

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

    def _require_contract(self) -> None:
        """Check the generator semantics this wrapper assumes but never decodes."""
        from ..indoor._gen.pipeline import params as hp
        from ..indoor._gen.shapes.ids import GLOBAL_PARTS

        for pid in CHAIR_PART_IDS:
            if GLOBAL_PARTS[pid][0] != "chair":
                raise RuntimeError(
                    f"generator part id {pid} is {GLOBAL_PARTS[pid]}, not a chair part; "
                    f"the global part table was renumbered and CHAIR_PART_IDS is wrong")
        if int(hp.N_PER_SLOT) != 7:
            raise RuntimeError(f"the generator's per-slot stride is {int(hp.N_PER_SLOT)},"
                               f" not the contracted 7")
        if float(hp.TILT_MAX_DEG) != 20.0 or float(hp.TILT_RANGE[0]) != 0.0:
            raise RuntimeError(
                f"the generator bounds tilt at [{float(hp.TILT_RANGE[0])}, "
                f"{float(hp.TILT_MAX_DEG)} deg], not the contracted [0.0, 20.0]; zero "
                f"tilt must be exactly the pre-tilt pose")

    @property
    def _render_config(self):
        """The generator's CUDA render configuration."""
        from ..indoor._gen.render.render import RenderConfig

        return RenderConfig(resolution=self.res, device="cuda")

    def _generate_batch(self, u: np.ndarray):
        """Decode `u` into scenes; the subclass supplies its own `Task`."""
        raise NotImplementedError

    def generate(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """g(u): (N, C) in [0,1] -> sRGB image (N,3,H,W) and {"chair": (N,1,H,W)}.

        Out-of-cube values are clamped.
        """
        from ..indoor._gen.render.render import render_batch

        if x.ndim != 2 or x.shape[1] != self.C:
            raise ValueError(f"expected (N, {self.C}) params, got {tuple(x.shape)}")
        u = x.detach().to("cpu", torch.float64).clamp_(0.0, 1.0).numpy()
        # With workers=1 the generator's `torch.set_num_threads(1)` runs in this
        # process; restore the host setting.
        threads = torch.get_num_threads()
        try:
            batch = self._generate_batch(u)
            results = render_batch(batch, self._render_config)
        finally:
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)

        if len(results) != len(u) or any(r is None for r in results):
            missing = [i for i, r in enumerate(results) if r is None]
            raise RuntimeError(
                f"generator returned {len(results)} images for {len(u)} params with "
                f"{len(missing)} empty (rows {missing[:8]}); every u must render")

        rgb = np.stack([r.rgb for r in results])              # (N,H,W,3) uint8
        part = np.stack([r.part for r in results])            # (N,H,W) int32
        # The divisor must be a device tensor: `div_` by a Python float is a
        # reciprocal-multiply on CUDA, off by 1 ULP.
        images = (torch.from_numpy(rgb).to(self.device)
                  .permute(0, 3, 1, 2).to(torch.float32).div_(self._u8_scale))
        chair = torch.from_numpy(np.isin(part, CHAIR_PART_IDS))
        target = chair.unsqueeze(1).to(torch.float32).to(self.device)
        return images, {CHAIR_KEY: target}


class ChairSegEnvironment(_ChairBase):
    """P = [0,1]^69 -> (RGB image, binary visible-chair mask). Eight typed slots."""

    C = DIM

    def _require_contract(self) -> None:
        from ..indoor._gen.tasks import chair as tc

        expected = {"PARAM_DIM": DIM, "N_GLOBAL": 3, "N_SLOTS": 8, "N_PER_TYPED_SLOT": 8}
        actual = {k: int(getattr(tc, k)) for k in expected}
        if actual != expected:
            raise RuntimeError(
                f"the generator's parameter layout is {actual}, not the finalized "
                f"{expected} this environment consumes; a `u` of either dimension would "
                f"be accepted and mean something different")
        super()._require_contract()

    def _generate_batch(self, u: np.ndarray):
        from ..indoor._gen.pipeline.batch import generate_batch
        from ..indoor._gen.tasks.chair import TASK

        return generate_batch(u, TASK, tau=self.tau, workers=self.workers)


class ChairSegSingleEnvironment(_ChairBase):
    """P = [0,1]^13 -> (RGB image, binary visible-chair mask). Exactly one object."""

    C = DIM_SINGLE

    #: The classes `u[3]` selects, in generator order, and their interior bin edges.
    CLASS_NAMES = ("chair", "table", "desk", "cube")
    CLASS_EDGES = (1.0 / 2.0, 2.0 / 3.0, 5.0 / 6.0)

    def _require_contract(self) -> None:
        from ..indoor._gen.tasks import chair as tc

        expected = {"PARAM_DIM_SINGLE": DIM_SINGLE, "N_GLOBAL_SINGLE": 3,
                    "N_SLOTS_SINGLE": 1}
        actual = {k: int(getattr(tc, k)) for k in expected}
        if actual != expected:
            raise RuntimeError(
                f"the generator's single-object layout is {actual}, not the finalized "
                f"{expected} this environment consumes")
        if tuple(tc.CLASS_NAMES) != self.CLASS_NAMES:
            raise RuntimeError(
                f"the generator's class order is {tuple(tc.CLASS_NAMES)}, not the "
                f"contracted {self.CLASS_NAMES}; u[3] would select a different class")
        if tuple(tc.CLASS_EDGES_SINGLE) != self.CLASS_EDGES:
            raise RuntimeError(
                f"the generator's class edges are {tuple(tc.CLASS_EDGES_SINGLE)}, not the "
                f"contracted {self.CLASS_EDGES}")
        super()._require_contract()

    def _generate_batch(self, u: np.ndarray):
        from ..indoor._gen.pipeline.batch import generate_batch
        from ..indoor._gen.tasks.chair import TASK_SINGLE

        return generate_batch(u, TASK_SINGLE, tau=self.tau, workers=self.workers)
