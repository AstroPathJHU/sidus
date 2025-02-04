"""
Classes to read different types of data.

"""

from .astropath import load_astropath
from .visium import load_visium

__all__ = (
    "load_astropath",
    "load_visium",
)
