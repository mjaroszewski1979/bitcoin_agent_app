import pytest

from agent import AVAILABLE_TOOLS
from tests.evaluation.golden import case_id, load_all_cases, load_cases_by_type
from tests.evaluation.oracles import CURRENCY_ALIASES

pytestmark = pytest.mark.unit
CASES = load_all_cases()
KNOWN_TYPES = {"rag_whitepaper", "live_price", "web_search", "intent_edge_case", "multi_tool"}
STATIC_TYPES = {"rag_whitepaper", "intent_edge_case"}


def test_ids_are_unique():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_case_schema(case):
    assert case["input"].strip()
    assert case["type"] in KNOWN_TYPES
    assert "expected_output" in case  # null is fine, a missing field is not
    assert isinstance(case["expected_tools"], list)
    assert set(case["expected_tools"]) <= set(AVAILABLE_TOOLS)
    if case["type"] in STATIC_TYPES:
        assert case["expected_output"], "A static case needs a golden answer"


@pytest.mark.parametrize("case", load_cases_by_type("live_price"), ids=case_id)
def test_price_cases_declare_known_currency(case):
    assert case["expected_args"]["currency"] in CURRENCY_ALIASES