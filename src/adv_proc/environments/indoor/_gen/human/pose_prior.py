"""Pose prior: a global archetypal model of per-bone rotation vectors.

A pose is ``J`` per-bone rotations, one per bone in :data:`DRIVEN_BONES`, each a
rotation vector: axis-angle at the rest pose, or ``log`` of the rotation matrix.

The prior is ``k = 10`` archetype poses ``A_k``: the file's twelve, fitted by archetypal
analysis to CMU mocap over all frames with no stance families (``S = 1``), less the two
inverted ones (:data:`DROPPED_ARCHETYPES`). The ``k - 1 = 9`` unit-cube coordinates decode
as::

    a     = cube_to_simplex(u)                 # stick-breaking, uniform u -> Dirichlet(1)
    a_i  <- a_i ** gamma / sum_j a_j ** gamma  # concentrate, gamma = 4 (from the file)
    theta = sum_k a_k * A_k                    # (J, 3) rotation vectors
    R_b   = exp(theta_b)                       # per bone

The file is pinned by :data:`PRIOR_MD5`; the two archetypes are dropped at load.  The
file's ``meta["decode"]`` names sorted uniform spacings; this module uses stick-breaking
(same Dirichlet(1) law, different per-``u`` map).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

__all__ = [
    "DRIVEN_BONES",
    "N_DRIVEN_BONES",
    "PosePrior",
    "cube_to_simplex",
    "concentrate",
    "load_prior",
    "PRIOR_PATH",
    "PRIOR_MD5",
    "DROPPED_ARCHETYPES",
]

#: The bones the prior drives, in order: the ``J`` axis of every array in the file, which
#: :func:`load_prior` checks against the file's ``bones``.  ``root`` comes first; its
#: rotation is whole-body pitch and roll, which placement (yaw and translate) cannot supply.
DRIVEN_BONES: tuple[str, ...] = (
    "root",
    "spine04",
    "spine02",
    "spine01",
    "neck01",
    "neck03",
    "head",
    "clavicle.L",
    "upperarm01.L",
    "lowerarm01.L",
    "wrist.L",
    "clavicle.R",
    "upperarm01.R",
    "lowerarm01.R",
    "wrist.R",
    "upperleg01.L",
    "lowerleg01.L",
    "foot.L",
    "upperleg01.R",
    "lowerleg01.R",
    "foot.R",
)
N_DRIVEN_BONES = len(DRIVEN_BONES)

#: The prior the generator loads: the global k=12, gamma=4 archetypal CMU fit.
PRIOR_PATH = Path(__file__).with_name("assets") / "cmu_pose_prior_aa_global.npz"
PRIOR_MD5 = "900b430dca072958798183e3dc34ad16"

#: Archetype rows that are dropped.  Both are upside down (roots 161 and 165 deg from
#: rest), so blends with them read as falling bodies.  The other ten keep the file's order.
DROPPED_ARCHETYPES: tuple[int, ...] = (10, 11)

#: Keys the file must carry.
SCHEMA: dict[str, str] = {
    "kind": "str   'archetypal'",
    "bones": "(J,) unicode   anny bone labels, in order (the pinned 21, root first)",
    "archetypes": "(1, k, J, 3) float32   archetype poses, rotation vectors",
    "meta": "json string: corpus, class_order ['all'], k_per_class [k], gamma",
}


# --------------------------------------------------------------------------- latent
def cube_to_simplex(u: np.ndarray) -> np.ndarray:
    """``u`` in ``[0,1]^(k-1)`` -> a point on the ``k``-simplex, by stick-breaking.

    Maps the uniform cube to ``Dirichlet(1, ..., 1)``; boundary points land on a face.
    """
    u = np.atleast_2d(np.asarray(u, dtype=np.float64))
    n, km1 = u.shape
    a = np.empty((n, km1 + 1), dtype=np.float64)
    rem = np.ones(n)
    for i in range(km1):
        frac = 1.0 - np.power(1.0 - u[:, i], 1.0 / (km1 - i))
        a[:, i] = rem * frac
        rem = rem - a[:, i]
    a[:, km1] = rem
    return np.clip(a, 0.0, 1.0)


def concentrate(a: np.ndarray, gamma: float) -> np.ndarray:
    """Sharpen simplex weights toward the vertices: ``a_i ∝ a_i ** gamma``."""
    w = np.power(np.clip(a, 0.0, None), float(gamma))
    return w / w.sum(axis=-1, keepdims=True)


# ----------------------------------------------------------------------------- prior
@dataclass(frozen=True)
class PosePrior:
    """The loaded prior; :attr:`n_coords` is the number of ``u`` coordinates per pose."""

    bones: tuple[str, ...]
    #: the single class name, ``"all"``
    stance: str
    meta: dict
    archetypes: np.ndarray  # (k, J, 3) float32, the kept rows only
    gamma: float

    @property
    def k(self) -> int:
        return int(self.archetypes.shape[0])

    @property
    def n_coords(self) -> int:
        """``u`` coordinates one pose costs: ``k - 1`` simplex coordinates."""
        return self.k - 1

    def decode(self, u_latent: np.ndarray) -> np.ndarray:
        """``(N, n_coords)`` unit-cube coords -> ``(N, J, 3)`` rotation vectors."""
        z = np.atleast_2d(np.asarray(u_latent, dtype=np.float64))
        if z.shape[1] != self.n_coords:
            raise ValueError(f"latent must be (N, {self.n_coords}), got {z.shape}")
        a = concentrate(cube_to_simplex(z), self.gamma)
        return np.einsum("nk,kjd->njd", a, self.archetypes)


@lru_cache(maxsize=1)
def load_prior() -> PosePrior:
    """Load and validate :data:`PRIOR_PATH`, less :data:`DROPPED_ARCHETYPES`.  Cached."""
    p = PRIOR_PATH
    raw = p.read_bytes()
    if hashlib.md5(raw).hexdigest() != PRIOR_MD5:
        raise ValueError(f"{p} md5 is not {PRIOR_MD5}; the pose prior is pinned")
    z = np.load(p, allow_pickle=False)
    missing = [k for k in SCHEMA if k not in z.files]
    if missing:
        raise ValueError(f"{p} is missing {missing}; needs {SCHEMA}")
    if str(z["kind"]) != "archetypal":
        raise ValueError(f"{p}: kind={str(z['kind'])!r}, expected 'archetypal'")
    meta = json.loads(str(z["meta"]))
    bones = tuple(str(b) for b in z["bones"])
    if bones != DRIVEN_BONES:
        raise ValueError(
            f"{p} drives bones {bones}, this build drives {DRIVEN_BONES}; a prior fitted "
            "against a different bone set cannot be loaded silently"
        )
    arch = z["archetypes"]
    classes = tuple(meta.get("class_order") or ())
    if arch.ndim != 4 or arch.shape[0] != 1 or len(classes) != 1:
        raise ValueError(f"{p}: archetypes {arch.shape}, classes {classes}; expected S = 1")
    if arch.shape[2:] != (len(bones), 3):
        raise ValueError(f"{p}: archetypes {arch.shape}, expected (1, k, {len(bones)}, 3)")
    gamma = float(meta["gamma"])
    if gamma <= 0:
        raise ValueError(f"{p}: gamma={gamma} must be positive")
    kept = [i for i in range(arch.shape[1]) if i not in DROPPED_ARCHETYPES]
    return PosePrior(
        bones=bones,
        stance=str(classes[0]),
        meta=meta,
        archetypes=np.ascontiguousarray(arch[0, kept], dtype=np.float32),
        gamma=gamma,
    )
