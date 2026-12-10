import httpx
import pytest

import agent
from agent import AgentSession, GROQ_MODEL, is_transient_error

pytestmark = pytest.mark.unit


class FakeRateLimit(Exception):
    status_code = 429          # jak groq.RateLimitError

class FakeApiError(Exception):
    code = 503                 # jak google.genai.errors.APIError

class FakeBadRequest(Exception):
    status_code = 400


def _raises(exc):
    def raiser(*args, **kwargs):
        raise exc
    return raiser


def test_auto_mode_fails_over_and_reports_engine(monkeypatch):
    monkeypatch.setattr(agent, "call_gemini", _raises(FakeRateLimit("quota")))
    monkeypatch.setattr(agent, "call_groq_fallback", lambda history: "odpowiedź z Groq")

    session = AgentSession()
    result = session.run("pytanie")

    assert (result.engine, result.model) == ("groq", GROQ_MODEL)
    assert result.text == "odpowiedź z Groq"                     # czysty tekst, bez prefiksu
    assert "quota" in result.failover_reason
    assert result.metadata["failover"] is True
    assert session.history[-1] == {"role": "assistant", "content": "odpowiedź z Groq"}


def test_gemini_only_mode_never_touches_groq(monkeypatch):
    groq_calls = []
    monkeypatch.setattr(agent, "call_gemini", _raises(FakeRateLimit("quota")))
    monkeypatch.setattr(agent, "call_groq_fallback", lambda history: groq_calls.append(1) or "x")

    session = AgentSession()
    result = session.run("pytanie", engine="gemini")

    assert groq_calls == []
    assert result.engine == "error" and result.error_transient is True
    assert session.history == []


def test_groq_only_mode_never_touches_gemini(monkeypatch):
    gemini_calls = []
    monkeypatch.setattr(agent, "call_gemini", lambda history: gemini_calls.append(1) or "x")
    monkeypatch.setattr(agent, "call_groq_fallback", lambda history: "ok")

    result = AgentSession().run("pytanie", engine="groq")

    assert gemini_calls == []
    assert (result.engine, result.model, result.failover_reason) == ("groq", GROQ_MODEL, None)


def test_non_transient_error_is_not_marked_transient(monkeypatch):
    monkeypatch.setattr(agent, "call_gemini", _raises(RuntimeError("bug w kodzie")))
    result = AgentSession().run("pytanie", engine="gemini")
    assert result.engine == "error" and result.error_transient is False


def test_unknown_engine_is_rejected():
    with pytest.raises(ValueError):
        AgentSession().run("pytanie", engine="claude")


@pytest.mark.parametrize("exc, expected", [
    (FakeRateLimit("x"), True),
    (FakeApiError("x"), True),
    (httpx.ReadTimeout("x"), True),
    (TimeoutError("x"), True),
    (FakeBadRequest("x"), False),
    (ValueError("x"), False),
])
def test_is_transient_error(exc, expected):
    assert is_transient_error(exc) is expected