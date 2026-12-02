"""The human: a poseable parametric body, and the fifth object class.

MakeHuman/MPFB2 CC0 asset data driven by the Apache-2.0 ``anny`` package. Identity and
pose are deterministic functions of ``u``; an implausible body is emitted with a label
saying so, never rejected.

    taxonomy    pinned constants, part / material tables, the committed face asset
    spec        ``u`` block -> ``HumanSpec`` (phenotypes, pose channels)
    build       welding a posed body and its clothes into one drawable mesh
    garment     the fitted CC0 garments and the outfit key
    pose_prior  the global archetypal pose prior loaded from ``assets/``
    bank        the batched anny forward, in the parent process, on CUDA
    bodies      batch level: decode every body, call the bank once, hand back a lookup
    labels      pose labels -- 2-D / 3-D keypoints, three visibility flags, the camera
    assets/     the taxonomy asset, the priors and the garments

Anny is imported lazily from ``bank`` so tasks without a human never load it.
"""

__all__ = [
    "bank",
    "bodies",
    "build",
    "garment",
    "labels",
    "pose_prior",
    "spec",
    "taxonomy",
]
