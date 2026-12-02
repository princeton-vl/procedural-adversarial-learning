"""The 49-D 3-D human-pose environment: g: [0,1]^49 -> one posed person in a room."""

from .env import (
    COCO17,
    DIM,
    KEYPOINTS_KEY,
    N_KEYPOINTS,
    VISIBLE_KEY,
    HumanPoseEnvironment,
)

__all__ = ["COCO17", "DIM", "KEYPOINTS_KEY", "N_KEYPOINTS", "VISIBLE_KEY",
           "HumanPoseEnvironment"]
