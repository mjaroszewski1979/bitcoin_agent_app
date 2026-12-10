import pytest
import agent
from agent import AgentSession, create_agent_chat

pytestmark = pytest.mark.unit

@pytest.fixture
def fake_gemini(monkeypatch):
    seen = []  # migawki historii przekazanej do silnika

    def _fake(history):
        seen.append(list(history))
        return f"odp-{len(history)}"

    monkeypatch.setattr(agent, "call_gemini", _fake)
    return seen

def test_sessions_do_not_share_history(fake_gemini):
    a, b = AgentSession(), AgentSession()
    a.ask("pytanie A")
    b.ask("pytanie B")
    assert fake_gemini[-1] == [{"role": "user", "content": "pytanie B"}]
    assert all("pytanie A" not in m["content"] for m in b.history)

def test_create_agent_chat_is_stateless_by_default(fake_gemini):
    create_agent_chat("pierwsze")
    create_agent_chat("drugie")
    assert len(fake_gemini[1]) == 1  # drugie wywołanie nie widzi pierwszego

def test_context_is_kept_within_one_session(fake_gemini):
    s = AgentSession()
    s.ask("q1")
    s.ask("q2")
    assert [m["content"] for m in fake_gemini[1]] == ["q1", "odp-1", "q2"]

def test_failed_turn_is_not_stored(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("down")
    monkeypatch.setattr(agent, "call_gemini", boom)
    monkeypatch.setattr(agent, "call_groq_fallback", boom)
    s = AgentSession()
    assert "Krytyczny błąd" in s.ask("cokolwiek")
    assert s.history == []

def test_history_window_is_trimmed(fake_gemini, monkeypatch):
    monkeypatch.setattr(agent, "MAX_TURNS", 2)
    s = AgentSession()
    for i in range(5):
        s.ask(f"q{i}")
    assert len(s.history) == 4
    assert s.history[0]["role"] == "user"