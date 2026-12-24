"""The headers sent to ishares.com carry a cookie only when the environment gives one."""

import pytest
import requests

from wealth import ishares_src
from wealth.ishares_src import DFLT_HEADERS, curl_headers_string_to_dict

COOKIE_ENVVAR = 'WEALTH_ISHARES_COOKIE'  # the name users set: spelled out, so that a rename shows here


@pytest.fixture
def sent(monkeypatch):
    """The headers of each request made (nothing goes out)."""
    requests_made = []
    monkeypatch.setattr(requests, 'get', lambda url, headers: requests_made.append(headers))
    return requests_made


def test_no_cookie_is_sent_unless_the_environment_gives_one(sent, monkeypatch):
    monkeypatch.delenv(COOKIE_ENVVAR, raising=False)
    ishares_src.response_for_date()
    monkeypatch.setenv(COOKIE_ENVVAR, '')
    ishares_src.response_for_date()
    assert sent == [DFLT_HEADERS, DFLT_HEADERS]
    assert 'cookie' not in {name.lower() for name in DFLT_HEADERS}


def test_the_cookie_of_the_environment_is_read_at_each_request(sent, monkeypatch):
    for value in ('a=1', ' a=2; b=3\n'):
        monkeypatch.setenv(COOKIE_ENVVAR, value)
        ishares_src.response_for_date()
    assert [h.pop('Cookie') for h in sent] == ['a=1', 'a=2; b=3']
    assert sent == [DFLT_HEADERS, DFLT_HEADERS]


def test_headers_given_by_the_caller_are_sent_as_they_are(sent, monkeypatch):
    monkeypatch.setenv(COOKIE_ENVVAR, 'a=1')
    ishares_src.response_for_date(headers={'Accept': '*/*'})
    assert sent == [{'Accept': '*/*'}]


def test_the_example_header_string_holds_the_same_headers():
    assert curl_headers_string_to_dict() == DFLT_HEADERS
