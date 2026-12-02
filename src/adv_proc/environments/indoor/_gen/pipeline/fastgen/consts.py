"""The one device and dtype every batched buffer in this package is built on."""

from __future__ import annotations

import torch

from ...vendor import fast_procfunc as fp

_DEV = torch.device("cpu")
_DT = fp.DEFAULT_DTYPE  # torch.float32
