"""Chair segmentation over the indoor scene generator: g: [0,1]^61 -> U and [0,1]^12 -> U."""

from .env import (
    CHAIR_KEY,
    CHAIR_PART_IDS,
    DIM,
    DIM_SINGLE,
    ChairSegEnvironment,
    ChairSegSingleEnvironment,
)

__all__ = ["CHAIR_KEY", "CHAIR_PART_IDS", "DIM", "DIM_SINGLE",
           "ChairSegEnvironment", "ChairSegSingleEnvironment"]
