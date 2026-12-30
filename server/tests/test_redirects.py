import pytest


@pytest.mark.parametrize("url", ["/administration", "/a?b=c#d", "notify?guid=x"])
def test_local_redirects_are_safe(url):
    from common import is_safe_redirect_url

    assert is_safe_redirect_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "",
        None,
        "https://evil.com",
        "//evil.com",
        "///evil.com",
        "/\\evil.com",
        "\\\\evil.com",
        "/\t/evil.com",
        " //evil.com",
        "javascript:alert(1)",
        "http:///evil.com",
        "http://[evil",
    ],
)
def test_external_redirects_are_not_safe(url):
    from common import is_safe_redirect_url

    assert not is_safe_redirect_url(url)
