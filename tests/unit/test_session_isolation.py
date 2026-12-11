import pytest

import agent
from agent import AgentSession, run_agent

pytestmark = pytest.mark.unit


def test_sessions_do_not_share_history(fake_engine):
    seen = fake_engine("gemini")
    a, b = AgentSession(), AgentSession()
    a.run("question A")
    b.run("question B")
    assert seen[-1] == [{"role": "user", "content": "question B"}]
    assert all("question A" not in m["content"] for m in b.history)


def test_run_agent_is_stateless(fake_engine):
    seen = fake_engine("gemini")
    run_agent("first")
    run_agent("second")
    assert len(seen[1]) == 1  # the second call does not see the first


def test_context_is_kept_within_one_session(fake_engine):
    seen = fake_engine("gemini", reply="answer")
    session = AgentSession()
    session.run("q1")
    session.run("q2")
    assert [m["content"] for m in seen[1]] == ["q1", "answer", "q2"]


def test_failed_turn_is_not_stored(fake_engine):
    for name in agent.ENGINES:
        fake_engine(name, error=RuntimeError("down"))
    session = AgentSession()
    assert "Critical error" in session.run("anything").text
    assert session.history == []


def test_history_window_is_trimmed(fake_engine, monkeypatch):
    monkeypatch.setattr(agent, "MAX_TURNS", 2)
    fake_engine("gemini")
    session = AgentSession()
    for i in range(5):
        session.run(f"q{i}")
    assert len(session.history) == 4
    assert session.history[0]["role"] == "user"