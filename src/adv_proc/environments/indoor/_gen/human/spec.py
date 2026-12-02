"""Map a ``u`` block to human phenotype and per-bone pose parameters."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .pose_prior import load_prior

# -------------------------------------------------------------------- parameterization
#: anny's six phenotype coordinates, in anny's order.  ``height`` comes from the slot's
#: ``alpha``; the other five from the human block.
PHENOTYPE_LABELS: tuple[str, ...] = (
    "gender", "age", "muscle", "weight", "height", "proportions",
)

#: Local shape modifiers represented in the human coordinate block.
CURATED_MODIFIERS: tuple[str, ...] = ()

#: Adult-proportion interval on anny's age axis, calibrated at the adult plateau.
AGE_RANGE = (0.55, 1.0)

#: Height-phenotype interval driven by ``alpha``, calibrated for adult statures.
HEIGHT_RANGE = (0.22, 0.57)


#: ``u`` coordinates the pose costs, read from the prior file.
N_POSE_COORDS = load_prior().n_coords


#: ``u`` coordinates per human beyond the slot's own (:data:`_gen.tasks.pose.N_PER_HUMAN_SLOT`):
#: five identity coordinates, then :data:`CURATED_MODIFIERS`, then :data:`N_POSE_COORDS`.
N_IDENTITY = 5
HUMAN_BLOCK_DIM = N_IDENTITY + len(CURATED_MODIFIERS) + N_POSE_COORDS


@dataclass(frozen=True)
class HumanSpec:
    """Every decision for one body; ``latent`` holds the pose prior's coordinates."""

    stance: str
    #: aligned with :data:`PHENOTYPE_LABELS`
    phenotype: tuple[float, ...]
    #: aligned with :data:`CURATED_MODIFIERS`, each in ``[-1, 1]``
    modifiers: tuple[float, ...]
    #: ``(J, 3)`` per-bone rotation vectors, aligned with
    #: :data:`_gen.human.pose_prior.DRIVEN_BONES`; the pose.
    rotvecs: tuple[tuple[float, float, float], ...]
    #: unit-cube latent, ``(k,)``
    latent: tuple[float, ...]
    source: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple:
        """Hashable identity: equal keys give equal meshes."""
        return (self.stance, self.phenotype, self.modifiers, self.rotvecs)


def _lerp(t: float, lo: float, hi: float) -> float:
    return lo + (hi - lo) * float(t)


def decode_human(alpha: float, block) -> HumanSpec:
    """``(alpha, human block) -> HumanSpec``; identity coordinates map affinely into fixed boxes."""
    b = np.asarray(block, dtype=np.float64)
    if b.shape != (HUMAN_BLOCK_DIM,):
        raise ValueError(f"human block must be ({HUMAN_BLOCK_DIM},), got {b.shape}")
    if not np.all(np.isfinite(b)) or b.min() < 0.0 or b.max() > 1.0:
        raise ValueError("human block must lie in [0,1] and be finite")

    phenotype = (
        float(b[0]),                       # gender
        _lerp(b[1], *AGE_RANGE),           # age
        float(b[2]),                       # muscle
        float(b[3]),                       # weight
        _lerp(alpha, *HEIGHT_RANGE),       # height, from the slot's alpha
        float(b[4]),                       # proportions
    )
    mods = tuple(float(b[N_IDENTITY + i]) * 2.0 - 1.0 for i in range(len(CURATED_MODIFIERS)))
    off = N_IDENTITY + len(CURATED_MODIFIERS)
    tail = b[off:]
    prior = load_prior()
    rot = prior.decode(tail)[0]
    return HumanSpec(
        stance=prior.stance,
        phenotype=phenotype,
        modifiers=mods,
        rotvecs=tuple(tuple(float(x) for x in v) for v in rot),
        latent=tuple(float(x) for x in tail),
        source={
            "alpha": float(alpha),
            "map": "human/linear-box",
        },
    )
