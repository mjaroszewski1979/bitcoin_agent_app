from unittest.mock import Mock

import pytest

import agent

pytestmark = pytest.mark.unit
CHUNKS = ["a", "b", "c", "d", "e"]


def _fake_gemini(monkeypatch, text=None, error=None) -> Mock:
    client = Mock()
    client.models.generate_content = Mock(return_value=Mock(text=text), side_effect=error)
    monkeypatch.setattr(agent, "gemini_client", client)
    return client


@pytest.mark.parametrize("reply, expected", [
    ("[4, 2, 5]", ["d", "b", "e"]),
    ("[4, 4, 99, 0]", ["d", "a", "b"]),  # repeats and unknown numbers are dropped, vector order fills the gap
    ("not json", ["a", "b", "c"]),
])
def test_rerank_orders_candidates(monkeypatch, reply, expected):
    _fake_gemini(monkeypatch, text=reply)
    assert agent._rerank("question", CHUNKS, 3) == expected


def test_failed_rerank_keeps_vector_order_and_is_recorded(monkeypatch):
    client = _fake_gemini(monkeypatch, error=TimeoutError("slow"))
    client.models.embed_content.return_value.embeddings = [Mock(values=[0.1])]
    database = Mock()
    database.rpc.return_value.execute.return_value.data = [{"content": c} for c in CHUNKS]
    monkeypatch.setattr(agent, "supabase", database)

    with agent.capture_tool_calls() as log:
        agent.search_bitcoin_whitepaper(query="question")

    assert log[0]["meta"]["chunks"] == ["a", "b", "c"]
    assert "slow" in log[0]["meta"]["rerank_error"]