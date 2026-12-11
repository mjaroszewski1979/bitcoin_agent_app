from unittest.mock import Mock

import pytest

import agent
from agent import AgentResult, capture_tool_calls

pytestmark = pytest.mark.unit


def test_rag_tool_records_whole_chunks(monkeypatch):
    chunks = ["Paragraph 1\n\nParagraph 2 of the same chunk", "Second chunk"]
    monkeypatch.setattr(agent, "retrieve_whitepaper_chunks", Mock(return_value=chunks))

    with capture_tool_calls() as log:
        output = agent.search_bitcoin_whitepaper("any question")

    assert log[0]["meta"]["chunks"] == chunks
    assert output.startswith("[Fragment 1]: Paragraph 1")


def test_rag_tool_error_is_not_treated_as_context(monkeypatch):
    broken = Mock(side_effect=RuntimeError("supabase down"))
    monkeypatch.setattr(agent, "retrieve_whitepaper_chunks", broken)

    with capture_tool_calls() as log:
        output = agent.search_bitcoin_whitepaper("x")

    assert output.startswith("Vector database error")
    assert "supabase down" in log[0]["meta"]["error"]
    assert AgentResult("", "gemini", log).rag_chunks == []


def test_rag_chunks_merge_calls_and_deduplicate():
    calls = [
        {"name": "search_bitcoin_whitepaper", "args": {"query": "a"}, "output": "", "meta": {"chunks": ["A", "B"]}},
        {"name": "get_bitcoin_price", "args": {}, "output": "", "meta": {}},
        {"name": "search_bitcoin_whitepaper", "args": {"query": "b"}, "output": "", "meta": {"chunks": ["B", "C"]}},
    ]
    result = AgentResult("answer", "gemini", calls)
    assert result.rag_chunks == ["A", "B", "C"]
    assert result.rag_queries == ["a", "b"]


def test_rag_tool_works_outside_agent_run(monkeypatch):
    monkeypatch.setattr(agent, "retrieve_whitepaper_chunks", Mock(return_value=["X"]))
    assert "[Fragment 1]: X" in agent.search_bitcoin_whitepaper("q")  # no active log, no crash