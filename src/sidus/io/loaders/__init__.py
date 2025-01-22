"""
Classes to read different types of data.

"""

from .astropath import load_astropath
from .astropath import add_astro_image
from .astropath import add_astro_shape
from .astropath import add_table_from_dataframe
from .visium import load_visium

__all__ = (
    "load_astropath",
    "add_astro_image",
    "add_astro_shape",
    "add_table_from_dataframe",
    "load_visium",
)
