"""
Classes to read different types of data.

"""

from .astropath import load_astropath
from .visium import load_visium
from .xenium import load_xenium

__all__ = (
    "load_astropath",
    "load_visium",
    "load_xenium",
)
