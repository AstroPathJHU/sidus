"""Tests for :mod:`sidus.logging.warnings`."""

import pytest

from sidus.logging.exceptions import DeprecatedAndReplacementArgumentError
from sidus.logging.warnings import deprecated_arg_name


class TestDeprecatedArgNameConverter:
    """An alias given with a converter passes its converted value to the replacement."""

    @pytest.fixture
    def echo(self):
        """A function returning ``new`` as received, with ``old`` as its reversing alias."""

        @deprecated_arg_name({"old": ("new", lambda value: value[::-1])})
        def echo(new: tuple | None = None) -> tuple | None:
            return new

        return echo

    def test_converts_and_warns_once_when_alias_passed(self, caplog, echo):
        """The alias reaches the replacement converted and logs its deprecation once."""
        with caplog.at_level("WARNING", logger="sidus"):
            assert echo(old=(1, 2, 3)) == (3, 2, 1)
        assert caplog.text.count("'old' is deprecated use 'new' instead.") == 1
        #
        caplog.clear()
        with caplog.at_level("WARNING", logger="sidus"):
            assert echo(new=(1, 2, 3)) == (1, 2, 3)
        assert "deprecated" not in caplog.text

    def test_raises_when_alias_and_replacement_passed(self, echo):
        """Passing the alias beside its replacement raises."""
        with pytest.raises(DeprecatedAndReplacementArgumentError, match="both deprecated"):
            echo(old=(1, 2), new=(3, 4))
