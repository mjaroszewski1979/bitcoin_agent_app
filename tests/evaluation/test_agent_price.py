import pytest

from tests.evaluation.golden import case_id, load_cases_by_type
from tests.evaluation.oracles import (
    CURRENCY_ALIASES, OracleUnavailable, any_within_tolerance, fetch_reference_price, numbers_in,
)

pytestmark = pytest.mark.evaluation
PRICE_CASES = load_cases_by_type("live_price")

FIDELITY_TOLERANCE = 0.005  # 0.5%: allows rounding (e.g. to hundreds), catches garbled digits
ORACLE_TOLERANCE = 0.02     # 2%: BTC can move 1-2% within minutes


def _price_call(result) -> dict:
    calls = result.calls("get_bitcoin_price")
    assert calls, f"get_bitcoin_price was not called (called: {result.tool_names})"
    return calls[-1]


@pytest.mark.parametrize("case", PRICE_CASES, ids=case_id)
def test_price_tool_returned_data(case, agent_runner):
    call = _price_call(agent_runner(case))
    assert "error" not in call["meta"], f"Tool returned an error: {call['meta']['error']}"
    assert call["meta"]["currency"] == case["expected_args"]["currency"]
    assert call["meta"]["price"] > 0


@pytest.mark.parametrize("case", PRICE_CASES, ids=case_id)
def test_answer_reports_tool_price(case, agent_runner):
    """Fidelity: the number in the answer comes from the tool, not from the LLM."""
    result = agent_runner(case)
    tool_price = _price_call(result)["meta"]["price"]
    stated = numbers_in(result.text)
    assert any_within_tolerance(stated, tool_price, FIDELITY_TOLERANCE), (
        f"Tool price: {tool_price}, numbers in the answer: {sorted(set(stated))[:10]}"
    )


@pytest.mark.parametrize("case", PRICE_CASES, ids=case_id)
def test_answer_price_matches_reference_request(case, agent_runner):
    """Oracle: the answer agrees with a price the test fetches itself (same provider, separate request)."""
    result = agent_runner(case)
    currency = case["expected_args"]["currency"]
    try:
        reference = fetch_reference_price(currency)
    except OracleUnavailable as e:
        pytest.skip(f"Reference source unavailable: {e}")  # test failure, not a product failure
    stated = numbers_in(result.text)
    assert any_within_tolerance(stated, reference, ORACLE_TOLERANCE), (
        f"Answer: {sorted(set(stated))[:10]}, reference: {reference} {currency.upper()}"
    )


@pytest.mark.parametrize("case", PRICE_CASES, ids=case_id)
def test_answer_mentions_requested_currency(case, agent_runner):
    currency = case["expected_args"]["currency"]
    text = agent_runner(case).text.lower()
    assert any(alias in text for alias in CURRENCY_ALIASES[currency]), (
        f"Currency {currency.upper()} missing in the answer: {text[:200]}"
    )