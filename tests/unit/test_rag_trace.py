import pytest
import agent
from agent import AgentResult, capture_tool_calls

pytestmark = pytest.mark.unit


def test_rag_tool_records_whole_chunks(monkeypatch):
    chunks = ["Akapit 1\n\nAkapit 2 tego samego fragmentu", "Drugi fragment"]
    monkeypatch.setattr(agent, "retrieve_whitepaper_chunks", lambda *a, **kw: chunks)

    with capture_tool_calls() as log:
        output = agent.search_bitcoin_whitepaper("dowolne pytanie")

    assert log[0]["meta"]["chunks"] == chunks
    assert output.startswith("[Fragment 1]: Akapit 1")


def test_rag_tool_error_is_not_treated_as_context(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("supabase down")
    monkeypatch.setattr(agent, "retrieve_whitepaper_chunks", boom)

    with capture_tool_calls() as log:
        output = agent.search_bitcoin_whitepaper("x")

    assert output.startswith("Błąd bazy wektorowej")
    assert "supabase down" in log[0]["meta"]["error"]
    assert AgentResult("", "gemini", log).rag_chunks == []


def test_rag_chunks_merge_calls_and_deduplicate():
    calls = [
        {"name": "search_bitcoin_whitepaper", "args": {"query": "a"}, "output": "", "meta": {"chunks": ["A", "B"]}},
        {"name": "get_bitcoin_price", "args": {}, "output": "", "meta": {}},
        {"name": "search_bitcoin_whitepaper", "args": {"query": "b"}, "output": "", "meta": {"chunks": ["B", "C"]}},
    ]
    result = AgentResult("odp", "gemini", calls)
    assert result.rag_chunks == ["A", "B", "C"]
    assert result.rag_queries == ["a", "b"]


def test_rag_tool_works_outside_agent_run(monkeypatch):
    monkeypatch.setattr(agent, "retrieve_whitepaper_chunks", lambda *a, **kw: ["X"])
    assert "[Fragment 1]: X" in agent.search_bitcoin_whitepaper("q")  # bez logu nic się nie wywraca