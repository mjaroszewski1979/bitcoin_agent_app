import pytest
from tests.evaluation.oracles import (
    any_within_tolerance, extract_urls, normalize_url, numbers_in, parse_published_date,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("text", [
    "Aktualna cena Bitcoina: 97123.45 USD",
    "Cena BTC to $97,123.45",
    "Kurs: 97 123,45 PLN",
    "Kurs: 97\u00a0123,45 zł",
    "Kurs: 97.123,45 PLN",
    "Cena: 97123.45 USD (stan na 10.12.2026)",
])
def test_numbers_in_recognizes_price_formats(text):
    assert any_within_tolerance(numbers_in(text), 97123.45, 1e-6)


def test_numbers_in_rejects_wrong_price():
    assert not any_within_tolerance(numbers_in("Cena: 9712 USD"), 97123.45, 0.02)


def test_extract_urls_handles_markdown_and_punctuation():
    text = "Zobacz [artykuł](https://a.com/x/), oraz https://b.com/y. i **https://c.com/z**"
    assert extract_urls(text) == ["https://a.com/x/", "https://b.com/y", "https://c.com/z"]


def test_normalize_url_ignores_cosmetic_differences():
    assert normalize_url("HTTPS://Example.com/news/1/#top") == normalize_url("https://example.com/news/1")


@pytest.mark.parametrize("value", ["Wed, 10 Dec 2026 12:00:00 GMT", "2026-12-10T12:00:00Z", "2026-12-10"])
def test_parse_published_date_supported_formats(value):
    assert parse_published_date(value).year == 2026


@pytest.mark.parametrize("value", [None, "", "wczoraj"])
def test_parse_published_date_returns_none_for_garbage(value):
    assert parse_published_date(value) is None