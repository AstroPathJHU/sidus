"""
clustering utilities
"""

import random

import numpy as np
from torch import manual_seed as torch_manual_seed


def _set_rand_seeds(seed=100):
    """
    Helper method to set appropriate rand seeds for spaGCN
    """
    r_seed = t_seed = seed
    random.seed(r_seed)
    torch_manual_seed(t_seed)
    np.random.seed(seed)
