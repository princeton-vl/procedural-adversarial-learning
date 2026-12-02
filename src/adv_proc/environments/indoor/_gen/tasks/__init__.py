"""The per-layout decoders: the only modules that know a ``PARAM_DIM``.

Each layout is a :class:`~..pipeline.params.Task`:

    chair.TASK          u in [0,1]^69, eight typed slots, tau 0.6
    chair.TASK_SINGLE   u in [0,1]^13, one object, tau 0.6
    pose.TASK           u in [0,1]^49, four slots one of which is a human, tau 0.4

A ``Task`` pickles by qualified module path across the worker pool.
"""

from . import chair, pose

__all__ = ["chair", "pose"]
