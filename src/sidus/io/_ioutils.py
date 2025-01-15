"""
Utilities for data input and output
"""

from typing import Union
import pathlib

import numpy
import packaging
import pandas


def _readtsv(path):
    """read a tsv file and return a pandas df"""
    return pandas.read_csv(path, sep="\t")


def _writetsv(data, path):
    """read a tsv file and return a pandas df"""
    data.to_csv(path, sep="\t", index=False)


class PathUtils:  # pylint: disable=too-few-public-methods
    """base class for utility methods"""

    @staticmethod
    def _path_join(
        value1: Union[pathlib.Path, str],
        value2: Union[pathlib.Path, str, list[Union[pathlib.Path, str]]],
    ) -> pathlib.Path:
        """
        :meth:`~pathlib.PurePath.joinpath` wrapper for reduced imports.

        Args:
            value1: left side of path join
            value2: right side of path join
        """
        if isinstance(value2, list):
            p = value1
            for v in value2:
                p = pathlib.Path.joinpath(p, v)
            return p
        return pathlib.Path.joinpath(value1, value2)

    @staticmethod
    def _path_filename(path: Union[pathlib.Path, str]) -> pathlib.Path:
        """
        wrapper for getting the file name from an input path

        Args:
            path: the path to extract a filename from
        """
        return pathlib.Path(path).stem

    @staticmethod
    def _path_name(path: Union[pathlib.Path, str]) -> pathlib.Path:
        """
        wrapper for getting the path name from an input path

        Args:
            path: the path to extract a path name from
        """
        return pathlib.Path(path).parent

    @staticmethod
    def _path_exists(path: Union[pathlib.Path, str]) -> pathlib.Path:
        """
        wrapper for checking if a file exists

        Args:
            path: file to check
        """
        return pathlib.Path(path).is_dir()

    @staticmethod
    def _parse_version(version_number):
        """
        parse a version number using version.parse to compare two versions
        as numbers

        Args:
            version_number: the version number to parse into numeric
        """
        return packaging.version.parse(version_number)

    @staticmethod
    def _replace_nan(data, mval=0):
        """
        replace nans with a value, default it 0

        Args:
            data: the data to replace
            mval: the value to replace nan with
        """
        return data.replace(numpy.nan, mval)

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
