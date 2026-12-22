import pytest

from adeval.links import landing_page, site


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.shop.example.co.uk/a?x=1", "example.co.uk"),
        ("http://fb.me/", None),
        ("https://api.whatsapp.com/send", None),
        ("not a url", None),
        ("", None),
        (None, None),
    ],
)
def test_site(url: str | None, expected: str | None) -> None:
    assert site(url) == expected


def test_tracking_encoding_and_case_do_not_matter() -> None:
    a = landing_page("https://www.example.bg/%D0%BA%D1%83%D1%85%D0%BD%D1%8F/?utm_source=fb&id=5")
    b = landing_page("http://example.bg/Кухня?id=5&fbclid=abc")
    assert a == b == "example.bg/кухня?id=5"


def test_product_id_in_query_matters() -> None:
    assert landing_page("https://shop.bg/shop?id=1") != landing_page("https://shop.bg/shop?id=2")


@pytest.mark.parametrize(
    "url",
    ["https://shop.bg/", "https://shop.bg/?utm_id=1", "http://fb.me/x", "https://[broken", None],
)
def test_no_specific_page(url: str | None) -> None:
    assert landing_page(url) is None
