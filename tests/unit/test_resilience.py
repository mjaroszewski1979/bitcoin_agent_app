# tests/unit/test_resilience.py
from unittest.mock import patch
from agent import create_agent_chat

def test_agent_switches_to_groq_when_gemini_fails():
    """Verify that Gemini failure automatically triggers Groq fallback without crashing."""
    mock_fallback_reply = "[Fallback Engine: Llama-3.3 via Groq]\n\nBitcoin price is 95000 USD."

    # Simulate Gemini throwing a runtime/quota exception
    with patch("agent.call_gemini", side_effect=Exception("Gemini quota exhausted")), \
         patch("agent.call_groq_fallback", return_value=mock_fallback_reply) as mock_groq:

        response = create_agent_chat("What is the current BTC price?")

        mock_groq.assert_called_once_with("What is the current BTC price?")
        assert "[Fallback Engine: Llama-3.3 via Groq]" in response