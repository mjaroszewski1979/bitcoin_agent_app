import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import requests


class OracleUnavailable(Exception):
    """The reference source is down: a test infrastructure failure, not a product bug."""


CURRENCY_ALIASES = {
    "usd": ["usd", "$", "dolar"],
    "pln": ["pln", "zł", "zl", "złot"],
    "eur": ["eur", "€", "euro"],
}


def fetch_reference_price(currency: str, timeout: int = 10) -> float:
    """BTC price fetched by the test itself, bypassing the agent's tool."""
    try:
        r = requests.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": "bitcoin", "vs_currencies": currency},
            headers={"accept": "application/json"},
            timeout=timeout,
        )
        r.raise_for_status()
        return float(r.json()["bitcoin"][currency])
    except (requests.RequestException, KeyError, ValueError) as e:
        raise OracleUnavailable(str(e)) from e


# --- numbers ---
_NUM_RE = re.compile(
    r"\d{1,3}(?:[ \u00a0\u202f,.]\d{3})+(?:[.,]\d+)?"   # with thousands separators: 97,123.45 | 97 123,45 | 97.123,45
    r"|\d+(?:[.,]\d+)?"                                   # without them: 97123 | 97123.45
)

def _candidates(token: str) -> set[float]:
    compact = re.sub(r"[ \u00a0\u202f]", "", token)
    values = set()
    for decimal, thousands in ((".", ","), (",", ".")):   # two possible readings of the separators
        cleaned = compact.replace(thousands, "")
        if cleaned.count(decimal) <= 1:
            try:
                values.add(float(cleaned.replace(decimal, ".")))
            except ValueError:
                pass
    return values

def numbers_in(text: str) -> list[float]:
    return [v for token in _NUM_RE.findall(text) for v in _candidates(token)]

def any_within_tolerance(values: list[float], reference: float, tolerance: float) -> bool:
    return any(abs(v - reference) / reference <= tolerance for v in values)


# --- URLs ---
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")

def extract_urls(text: str) -> list[str]:
    return [u.rstrip(".,;:!?*") for u in _URL_RE.findall(text)]

def normalize_url(url: str) -> str:
    p = urlparse(url.strip().rstrip(".,;:!?*"))
    query = f"?{p.query}" if p.query else ""
    return f"{p.scheme.lower()}://{p.netloc.lower()}{p.path.rstrip('/')}{query}"  # drops the fragment and trailing "/"


# --- dates ---
def parse_published_date(value: str | None) -> datetime | None:
    if not value:
        return None
    parsers = (parsedate_to_datetime, lambda v: datetime.fromisoformat(v.replace("Z", "+00:00")))
    for parse in parsers:
        try:
            dt = parse(value.strip())
        except (TypeError, ValueError):
            continue
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return None