"""
Utilities for data input and output
"""

from dataclasses import dataclass
from typing import Union
from pathlib import Path

from numpy import nan
from packaging.version import parse
from pandas import read_csv


def _readtsv(path):
    """
    Uses pandas to read a tsv file and return a pandas df
    """
    return read_csv(path, sep="\t")


def _writetsv(data, path):
    """read a tsv file and return a pandas df"""
    data.to_csv(path, sep="\t", index=False)


@dataclass
class PathUtils:
    """
    Base class for utility methods when working with paths classes.

    This is a metaclass that has some utilities for editing and testing paths,
    wrapping the input into a :class:`~pathlib.Path` call so that the methods
    can be standardized.

    Using it as a base of all paths classes also allows setting up the
    argument documentation inheritance schema starting with this class, which
    is its more useful function.
    """

    @staticmethod
    def _path_join(
        value1: Union[Path, str],
        value2: Union[Path, str, list[Union[Path, str]]],
    ) -> Path:
        """
        :meth:`~pathlib.PurePath.joinpath` wrapper for reduced imports.

        Args:
            value1: left side of path join
            value2: right side of path join
        """
        if isinstance(value2, (tuple, list)):
            p = value1
            for v in value2:
                p = Path.joinpath(p, v)
            return p
        return Path.joinpath(value1, value2)

    @staticmethod
    def _path_filename(path: Union[Path, str]) -> Path:
        """
        wrapper for getting the file name from an input path

        Args:
            path: the path to extract a filename from
        """
        return Path(path).stem

    @staticmethod
    def _path_name(path: Union[Path, str]) -> Path:
        """
        wrapper for getting the path name from an input path

        Args:
            path: the path to extract a path name from
        """
        return Path(path).parent

    @staticmethod
    def _path_exists(path: Union[Path, str]) -> Path:
        """
        wrapper for checking if a file exists

        Args:
            path: file to check
        """
        return Path(path).is_dir()

    @staticmethod
    def _parse_version(version_number):
        """
        parse a version number using version.parse to compare two versions
        as numbers

        Args:
            version_number: the version number to parse into numeric that can
                be compared.
        """
        return parse(version_number)

    @staticmethod
    def _replace_nan(data, mval=0):
        """
        replace nans with a value, default it 0

        Args:
            data: the data to replace
            mval: the value to replace nan with
        """
        return data.replace(nan, mval)

    def _compare_versions(self, version_1, version_2, is_greater=True):
        """
        compare two version numbers using ``packaging.version.parse``.
        Will return true if ``version_1`` > ``version_2`` and ``is_greater``
        is ``True``.

        Args:
            version_1: the left side of the comparison
            version_2: the right side of the comparison
            is_greater: check if ``version_1`` is greater than
                ``version_2`` (default: ``True``) else check the
                opposite
        """
        if is_greater:
            return self._parse_version(version_1) > self._parse_version(
                version_2
            )
        return self._parse_version(version_1) < self._parse_version(version_2)
