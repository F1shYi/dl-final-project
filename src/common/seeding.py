"""Seeding of every random number generator the inference path draws from."""
import random

import numpy as np
import torch


def seed_all(seed: int) -> None:
    """python `random` (demucs' random shift), numpy, and torch on CPU and every GPU (token sampling)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
