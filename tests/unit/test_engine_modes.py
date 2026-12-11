from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

import agent
from agent import GROQ_MODEL, AgentSession, is_transient_error

pytestmark = pytest.mark.unit


class FakeRateLimit(Exception):
    status_code = 429  # like groq.RateLimitError


class FakeApiError(Exception):
    code = 503  # like google.genai.errors.APIError


class FakeBadRequest(Exception):
    status_code = 400


def test_auto_mode_fails_over_and_reports_engine(fake_engine):
    fake_engine("gemini", error=FakeRateLimit("quota"))
    groq_seen = fake_engine("groq", reply="answer from Groq")

    session = AgentSession()
    result = session.run("question")

    assert groq_seen == [[{"role": "user", "content": "question"}]]
    assert (result.engine, result.model) == ("groq", GROQ_MODEL)
    assert result.text == "answer from Groq"
    assert "quota" in result.failover_reason
    assert result.metadata["failover"] is True
    assert session.history[-1] == {"role": "assistant", "content": "answer from Groq"}


def test_gemini_only_mode_never_touches_groq(fake_engine):
    fake_engine("gemini", error=FakeRateLimit("quota"))
    groq_seen = fake_engine("groq")

    session = AgentSession()
    result = session.run("question", engine="gemini")

    assert groq_seen == []
    assert result.engine == "error" and result.error_transient is True
    assert session.history == []


def test_groq_only_mode_never_touches_gemini(fake_engine):
    gemini_seen = fake_engine("gemini")
    fake_engine("groq")

    result = AgentSession().run("question", engine="groq")

    assert gemini_seen == []
    assert (result.engine, result.model, result.failover_reason) == ("groq", GROQ_MODEL, None)


def test_groq_answers_every_tool_call_at_low_temperature(monkeypatch):
    calls = [SimpleNamespace(id=i, function=SimpleNamespace(name="missing", arguments="{}")) for i in ("1", "2")]
    replies = [SimpleNamespace(tool_calls=calls, content=None), SimpleNamespace(tool_calls=None, content="done")]
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=reply)]) for reply in replies
    ]
    monkeypatch.setattr(agent, "groq_client", client)

    assert agent.ENGINES["groq"].generate([]) == "done"

    first, second = client.chat.completions.create.call_args_list
    assert [m["tool_call_id"] for m in second.kwargs["messages"][-2:]] == ["1", "2"]
    assert first.kwargs["temperature"] == second.kwargs["temperature"] == agent.TEMPERATURE


def test_non_transient_error_is_not_marked_transient(fake_engine):
    fake_engine("gemini", error=RuntimeError("code bug"))
    result = AgentSession().run("question", engine="gemini")
    assert result.engine == "error" and result.error_transient is False


def test_unknown_engine_is_rejected():
    with pytest.raises(ValueError):
        AgentSession().run("question", engine="claude")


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