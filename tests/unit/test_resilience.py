# tests/unit/test_resilience.py
import pytest
from unittest.mock import patch
from agent import create_agent_chat, FALLBACK_PREFIX

pytestmark = pytest.mark.unit

def test_agent_switches_to_groq_when_gemini_fails():
    """Verify that Gemini failure triggers Groq fallback with conversation history and attaches prefix."""
    raw_groq_reply = "Bitcoin price is 95000 USD."
    user_prompt = "What is the current BTC price?"

    # Simulate Gemini throwing a runtime/quota exception
    with patch("agent.call_gemini", side_effect=Exception("Gemini quota exhausted")), \
         patch("agent.call_groq_fallback", return_value=raw_groq_reply) as mock_groq:

        response = create_agent_chat(user_prompt)

        # 1. Verify that Groq was called exactly once
        assert mock_groq.call_count == 1

        # 2. Verify that Groq received history containing the user's prompt
        called_history = mock_groq.call_args[0][0]
        assert called_history[0] == {"role": "user", "content": user_prompt}

        # 3. Verify that response contains the architectural fallback prefix and Groq output
        assert FALLBACK_PREFIX in response
        assert raw_groq_reply in response