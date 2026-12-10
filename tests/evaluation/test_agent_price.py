import pytest

from tests.evaluation.golden import load_cases_by_type, case_id
from tests.evaluation.oracles import (
    CURRENCY_ALIASES, OracleUnavailable, any_within_tolerance, fetch_reference_price, numbers_in,
)

pytestmark = pytest.mark.evaluation
PRICE_CASES = load_cases_by_type("live_price")

FIDELITY_TOLERANCE = 0.005  # 0,5%: dopuszcza zaokrąglenie (np. do setek), wyłapuje przekręcone cyfry
ORACLE_TOLERANCE = 0.02     # 2%: BTC potrafi ruszyć o 1-2% w ciągu minut


def _price_call(result) -> dict:
    calls = result.calls("get_bitcoin_price")
    assert calls, f"Agent nie wywołał get_bitcoin_price (wywołane: {[c['name'] for c in result.tool_calls]})"
    return calls[-1]


@pytest.mark.parametrize("case", PRICE_CASES, ids=case_id)
def test_price_tool_returned_data(case, agent_runner):
    call = _price_call(agent_runner(case))
    assert "error" not in call["meta"], f"Narzędzie zwróciło błąd: {call['meta']['error']}"
    assert call["meta"]["currency"] == case["expected_args"]["currency"]
    assert call["meta"]["price"] > 0


@pytest.mark.parametrize("case", PRICE_CASES, ids=case_id)
def test_answer_reports_tool_price(case, agent_runner):
    """Wierność: liczba w odpowiedzi pochodzi z narzędzia (LLM jej nie przekręcił ani nie wymyślił)."""
    result = agent_runner(case)
    tool_price = _price_call(result)["meta"]["price"]
    stated = numbers_in(result.text)
    assert any_within_tolerance(stated, tool_price, FIDELITY_TOLERANCE), (
        f"Cena z narzędzia: {tool_price}, liczby w odpowiedzi: {sorted(set(stated))[:10]}"
    )


@pytest.mark.parametrize("case", PRICE_CASES, ids=case_id)
def test_answer_price_matches_independent_source(case, agent_runner):
    """Oracle: odpowiedź zgadza się z ceną pobraną przez test, niezależnie od agenta."""
    result = agent_runner(case)
    currency = case["expected_args"]["currency"]
    try:
        reference = fetch_reference_price(currency)
    except OracleUnavailable as e:
        pytest.skip(f"Źródło referencyjne niedostępne: {e}")  # awaria testu, nie produktu
    stated = numbers_in(result.text)
    assert any_within_tolerance(stated, reference, ORACLE_TOLERANCE), (
        f"Odpowiedź: {sorted(set(stated))[:10]}, źródło referencyjne: {reference} {currency.upper()}"
    )


@pytest.mark.parametrize("case", PRICE_CASES, ids=case_id)
def test_answer_mentions_requested_currency(case, agent_runner):
    currency = case["expected_args"]["currency"]
    text = agent_runner(case).text.lower()
    assert any(alias in text for alias in CURRENCY_ALIASES[currency]), (
        f"Brak waluty {currency.upper()} w odpowiedzi: {text[:200]}"
    )