import os
import pytest

import agent
from agent import run_agent

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.getenv("GROQ_API_KEY"), reason="Brak GROQ_API_KEY"),
]


def test_failover_to_groq_end_to_end(monkeypatch):
    def gemini_down(history):
        raise RuntimeError("simulated 503")
    monkeypatch.setattr(agent, "call_gemini", gemini_down)

    result = run_agent("What is the current live price of Bitcoin in USD?")

    assert result.engine == "groq", result.text
    assert "simulated 503" in result.failover_reason
    assert result.calls("get_bitcoin_price"), "Groq nie wywołał narzędzia ceny"
    assert "Fallback" not in result.text