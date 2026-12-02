"""Training a model on scenes chosen by a sampler.

A `Sampler` proposes points in the unit cube and is told how hard each one turned out
to be. Fitness is maximised: larger means harder.
"""

from .common import Sampler, TrainConfig
from .models import UNet, UNetGlobal, ViT
from .reductions import cvar, mean, tilted
from .sampler import PopulationSampler
from .sampler_uniform import UniformSampler
from .train import train

__all__ = ["PopulationSampler", "Sampler", "TrainConfig", "UNet", "UNetGlobal",
           "UniformSampler", "ViT", "cvar",
           "mean", "tilted", "train"]
