"""Shared threshold for the vectorized occlusion ledger in :mod:`layout`."""

__all__ = ["MIN_RECT_AREA_PX2"]

#: Rectangles smaller than this many px^2 are treated as degenerate: they cannot be
#: normalised by, so we report them and refuse the placement rather than dividing by ~0.
MIN_RECT_AREA_PX2 = 1e-6
