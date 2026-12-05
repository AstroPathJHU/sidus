"""Fixtures for the element tests."""

import pytest

from sidus.tools.elements._request_parsers import _AnnotationParser, _ElementParser
from sidus.tools.elements._request_set import ElementCandidate


@pytest.fixture
def resolve():
    """Resolve a request to its element carrying the annotation query."""

    def _resolve(data, request, element_type="shapes"):
        candidate = ElementCandidate(request=request, sample=request)
        element = _ElementParser(data, element_type=element_type).parse_candidate(candidate)[0]
        return _AnnotationParser(sdata=data).parse_annotations(element, candidate)

    return _resolve
