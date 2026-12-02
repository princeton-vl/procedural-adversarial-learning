"""The vendored indoor scene generator that `chair_seg` and `human_pose` render through.

`_gen/pipeline` is the layout-agnostic core; the per-layout decoders are in `_gen/tasks`
(`chair.TASK` 69-D, `chair.TASK_SINGLE` 13-D, `pose.TASK` 49-D).  `u -> scene` is a pure
deterministic function: placement is a strict prefix with no retries or fallback.
"""
