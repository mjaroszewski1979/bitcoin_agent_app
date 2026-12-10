# tests/unit/test_resilience.py
import pytest
from unittest.mock import patch
from agent import run_agent, create_agent_chat

pytestmark = pytest.mark.unit


def test_agent_switches_to_groq_when_gemini_fails():
    """Verify that Gemini failure triggers Groq fallback, records failover metadata, and returns clean text."""
    raw_groq_reply = "Bitcoin price is 95000 USD."
    user_prompt = "What is the current BTC price?"

    # Simulate Gemini throwing a runtime/quota exception
    with patch("agent.call_gemini", side_effect=Exception("Gemini quota exhausted")), \
         patch("agent.call_groq_fallback", return_value=raw_groq_reply) as mock_groq:

        # 1. Test structured engine execution
        result = run_agent(user_prompt)

        assert mock_groq.call_count == 1
        called_history = mock_groq.call_args[0][0]
        assert called_history[0] == {"role": "user", "content": user_prompt}

        # Verify failover state and metadata
        assert result.engine == "groq"
        assert result.model == "llama-3.3-70b-versatile"
        assert "Gemini quota exhausted" in result.failover_reason
        assert result.text == raw_groq_reply


def test_create_agent_chat_returns_clean_text_on_failover():
    """Verify legacy create_agent_chat string interface returns clean response without legacy prefix."""
    raw_groq_reply = "Bitcoin price is 95000 USD."
    user_prompt = "What is the current BTC price?"

    with patch("agent.call_gemini", side_effect=Exception("Gemini quota exhausted")), \
         patch("agent.call_groq_fallback", return_value=raw_groq_reply):

        response = create_agent_chat(user_prompt)
        assert response == raw_groq_reply