import pytest
from agent import AVAILABLE_TOOLS
from tests.evaluation.golden import load_all_cases, case_id

pytestmark = pytest.mark.unit
CASES = load_all_cases()
KNOWN_TYPES = {"rag_whitepaper", "live_price", "web_search", "intent_edge_case"}
STATIC_TYPES = {"rag_whitepaper", "intent_edge_case"}

def test_ids_are_unique():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))

@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_case_schema(case):
    assert case["input"].strip()
    assert case["type"] in KNOWN_TYPES
    assert "expected_output" in case                      # null jest OK, brak pola nie
    assert isinstance(case["expected_tools"], list)
    assert set(case["expected_tools"]) <= set(AVAILABLE_TOOLS)
    if case["type"] in STATIC_TYPES:
        assert case["expected_output"], "Case statyczny musi mieć odpowiedź wzorcową"