"""Tests for data filters and queries for the sidus library.

Note that these tests sometimes check the invariant that makes a second backen
(notably SQL) possible: the expression IR must stay free of storage dependencies,
and every node must be reachable through the compiler interface.
"""
