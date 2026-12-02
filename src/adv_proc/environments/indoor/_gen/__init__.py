"""Deterministic indoor scene generator with three task layouts.

A :class:`~.pipeline.params.Task` fixes the parameter dimension, slot count, decoders
and occlusion threshold ``tau``:

    tasks.chair.TASK          u in [0,1]^61, eight typed slots, tau 0.6
    tasks.chair.TASK_SINGLE   u in [0,1]^12, one object, tau 0.6
    tasks.pose.TASK           u in [0,1]^48, four slots one of which is a human, tau 0.4

Internal imports use concrete submodules because ``shapes`` and ``human`` import each
other.
"""

__version__ = "0.1.0"
